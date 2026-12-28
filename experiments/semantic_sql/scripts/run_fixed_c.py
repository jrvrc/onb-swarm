#!/usr/bin/env python
"""EXP-011 Phase-1 fix: re-run Arm C (SemanticGuardOracle retries/rollback)
starting from the fixed Arm B results, on the dev split.

CPU only; zero GPU, zero Modal, zero LoRA/cartridge training.  The retry
prompt code (run_cpu_baseline.repair_prompt) is unchanged; it now uses the
fixed compact/grounded base prompt and typed GBNF automatically.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onb_swarm.cpp_backend import CppServerBackend  # noqa: E402
from onb_swarm.semantic_sql import (  # noqa: E402
    RankRollback,
    SemanticGuardOracle,
    build_queryir_gbnf,
)
from experiments.semantic_sql.schemas import all_schemas  # noqa: E402
from experiments.semantic_sql.scripts.run_cpu_baseline import (  # noqa: E402
    eval_sql_hidden,
    normalize_output,
    repair_prompt,
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts-dir",
        default=str(REPO_ROOT / "experiments/semantic_sql/artifacts"),
    )
    parser.add_argument(
        "--model-gguf",
        default="/home/vm/.cache/exp010_blood/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf",
    )
    parser.add_argument(
        "--server-bin",
        default="/home/vm/repositories/open-neural-bus.cpp/build/onb-server",
    )
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--retry-temperature", type=float, default=0.2)
    parser.add_argument("--request-timeout", type=float, default=240.0)
    parser.add_argument(
        "--checkpoint-path",
        default=str(
            REPO_ROOT
            / "experiments/semantic_sql/artifacts/cpu_baseline_fixed_c_checkpoint.jsonl"
        ),
    )
    parser.add_argument(
        "--full-path",
        default=str(
            REPO_ROOT
            / "experiments/semantic_sql/artifacts/cpu_baseline_fixed_full.json"
        ),
    )
    args = parser.parse_args(argv)

    artifacts = Path(args.artifacts_dir)
    fixed_b = json.loads(
        (artifacts / "cpu_baseline_fixed_b_full.json").read_text(encoding="utf-8")
    )
    old_full = json.loads(
        (artifacts / "cpu_baseline_full.json").read_text(encoding="utf-8")
    )
    old_by = {r["id"]: r for r in old_full}
    layers = all_schemas()
    db_paths = {
        s: {
            "primary": artifacts / "dbs" / f"{s}_primary.sqlite",
            "hidden": artifacts / "dbs" / f"{s}_hidden.sqlite",
        }
        for s in layers
    }
    checkpoint_path = Path(args.checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    completed: Dict[str, Dict[str, Any]] = {}
    if checkpoint_path.exists():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                completed[rec["id"]] = rec

    model_path = Path(args.model_gguf)
    server_bin = Path(args.server_bin)
    t_run = time.perf_counter()
    combined_rows: List[Dict[str, Any]] = []
    with CppServerBackend(
        server_bin=server_bin,
        model_path=model_path,
        port=0,
        n_ctx=args.n_ctx,
        threads=args.threads,
        timeout=args.request_timeout,
        mode="idle",
    ) as backend:
        with checkpoint_path.open("a", encoding="utf-8") as ckpt:
            for brow in fixed_b:
                rid = brow["id"]
                if rid in completed:
                    c_rec = completed[rid]
                    combined_rows.append(c_rec)
                    continue
                old = old_by[rid]
                layer = layers[brow["schema"]]
                primary = db_paths[brow["schema"]]["primary"]
                hidden = db_paths[brow["schema"]]["hidden"]
                oracle = SemanticGuardOracle(layer)
                ordered = bool(brow["gold_ir"].get("order_by"))
                b = brow["B_queryir"]
                init_att = {
                    "attempt": 0,
                    "rank": b["rank"],
                    "status": b["status"],
                    "blame_ids": b["blame_ids"],
                    "repair_hints": b.get("repair_hints") or [],
                    "ir": b.get("ir"),
                    "sql": b.get("sql"),
                    "ex_hidden": b["ex_hidden"],
                    "hidden_error": b.get("hidden_error"),
                    "pred_row_count_hidden": b.get("pred_row_count_hidden", 0),
                    "tokens_generated": b.get("tokens_generated", 0),
                    "wall_s": b.get("wall_s", 0.0),
                    "output_text": b.get("output_text") or "",
                }
                attempts: List[Dict[str, Any]] = [init_att]
                rollback = RankRollback()
                rollback.consider(b["rank"], init_att)
                retry_calls = 0
                retries_triggered = 0
                duplicate_patch_attempts = 0
                seen_outputs = (
                    {normalize_output(init_att["output_text"])}
                    if init_att["output_text"]
                    else set()
                )
                total_c_tokens = int(b.get("tokens_generated") or 0)
                total_c_wall = float(b.get("wall_s") or 0.0)
                current = init_att
                gbnf = build_queryir_gbnf(layer)
                attempt_idx = 0
                b_error = b.get("generation_error")
                while (
                    attempt_idx < args.max_retries
                    and rollback.best_rank < 1.0 - 1e-9
                    and not (b_error if attempt_idx == 0 else False)
                ):
                    retry_calls += 1
                    if attempt_idx == 0:
                        retries_triggered += 1
                    feedback = repair_prompt(
                        layer,
                        brow["question"],
                        current.get("output_text") or "",
                        current.get("blame_ids") or [],
                        current.get("repair_hints") or [],
                    )
                    t0 = time.perf_counter()
                    r_error = None
                    r_text = ""
                    r_tokens = 0
                    r_wall = 0.0
                    try:
                        res_r = backend.generate(
                            feedback,
                            gbnf=gbnf,
                            max_tokens=args.max_tokens,
                            temperature=args.retry_temperature,
                            seed=42 + retry_calls,
                            timeout=args.request_timeout,
                        )
                        r_text = str(res_r.get("text") or "")
                        r_tokens = int(res_r.get("tokens_generated") or 0)
                        r_wall = time.perf_counter() - t0
                    except Exception as exc:  # noqa: BLE001
                        r_error = f"generation_error:{exc}"
                        r_wall = time.perf_counter() - t0
                    total_c_tokens += r_tokens
                    total_c_wall += r_wall
                    norm = normalize_output(r_text) if r_text else ""
                    if norm and norm in seen_outputs:
                        duplicate_patch_attempts += 1
                    if norm:
                        seen_outputs.add(norm)
                    ro = oracle.score(brow["question"], r_text, primary)
                    rex, rherr, rnrows = eval_sql_hidden(
                        ro.sql, brow["gold_sql"], hidden, ordered
                    )
                    att = {
                        "attempt": retry_calls,
                        "rank": ro.rank,
                        "status": ro.status,
                        "blame_ids": ro.blame_ids,
                        "repair_hints": ro.repair_hints,
                        "ir": ro.ir,
                        "sql": ro.sql,
                        "ex_hidden": rex,
                        "hidden_error": rherr,
                        "pred_row_count_hidden": rnrows,
                        "tokens_generated": r_tokens,
                        "wall_s": round(r_wall, 4),
                        "output_text": r_text,
                        "generation_error": r_error,
                    }
                    attempts.append(att)
                    rollback.consider(ro.rank, att)
                    current = att
                    attempt_idx += 1
                best = rollback.best_payload
                c_summary = {
                    "rank": best["rank"],
                    "status": best["status"],
                    "blame_ids": best["blame_ids"],
                    "repair_hints": best.get("repair_hints") or [],
                    "ir": best["ir"],
                    "sql": best["sql"],
                    "ex_hidden": best["ex_hidden"],
                    "hidden_error": best.get("hidden_error"),
                    "pred_row_count_hidden": best.get("pred_row_count_hidden", 0),
                    "tokens_generated": total_c_tokens,
                    "wall_s": round(total_c_wall, 4),
                    "retries_triggered": retries_triggered,
                    "retry_calls": retry_calls,
                    "rollbacks_fired": rollback.rollbacks_fired,
                    "duplicate_patch_attempts": duplicate_patch_attempts,
                    "fixed_to_ex1": 1 if (b["ex_hidden"] == 0 and best["ex_hidden"] == 1) else 0,
                    "initial_rank": b["rank"],
                    "initial_ex_hidden": b["ex_hidden"],
                    "selected_attempt": best["attempt"],
                    "attempts": [
                        {k: v for k, v in a.items() if k != "output_text"}
                        for a in attempts
                    ],
                    "attempt_count": len(attempts),
                    "output_text": best.get("output_text") if best.get("attempt", 0) > 0 else None,
                }
                rec = {
                    "id": brow["id"],
                    "schema": brow["schema"],
                    "slice": brow["slice"],
                    "template_id": brow["template_id"],
                    "question": brow["question"],
                    "gold_ir": brow["gold_ir"],
                    "gold_sql": brow["gold_sql"],
                    "pair_id": brow.get("pair_id"),
                    "pair_kind": brow.get("pair_kind"),
                    "variant_of": brow.get("variant_of"),
                    "R_regex": old["R_regex"],
                    "A_raw_sql": old["A_raw_sql"],
                    "B_queryir": b,
                    "C_queryir_guard": c_summary,
                }
                combined_rows.append(rec)
                completed[rid] = rec
                ckpt.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
                ckpt.flush()
                os.fsync(ckpt.fileno())
                print(
                    f"[{len(combined_rows)}/{len(fixed_b)}] {rid} retries={retry_calls} "
                    f"dup={duplicate_patch_attempts} rollbacks={rollback.rollbacks_fired} "
                    f"Bex={b['ex_hidden']} Cex={best['ex_hidden']} Crank={best['rank']}",
                    flush=True,
                )
    elapsed = time.perf_counter() - t_run
    by_id = {r["id"]: r for r in combined_rows}
    combined_rows = [by_id[b["id"]] for b in fixed_b]
    full_path = Path(args.full_path)
    full_path.write_text(
        json.dumps(combined_rows, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    c_stats = {
        "questions": len(combined_rows),
        "questions_with_retries": sum(
            1 for r in combined_rows if r["C_queryir_guard"]["retry_calls"] > 0
        ),
        "total_retry_calls": sum(r["C_queryir_guard"]["retry_calls"] for r in combined_rows),
        "fixed_to_ex1_questions": sum(
            r["C_queryir_guard"]["fixed_to_ex1"] for r in combined_rows
        ),
        "rollbacks_fired_total": sum(
            r["C_queryir_guard"]["rollbacks_fired"] for r in combined_rows
        ),
        "duplicate_patch_attempts": sum(
            r["C_queryir_guard"]["duplicate_patch_attempts"] for r in combined_rows
        ),
        "duplicate_patch_percent_of_retry_calls": round(
            100.0
            * sum(r["C_queryir_guard"]["duplicate_patch_attempts"] for r in combined_rows)
            / max(1, sum(r["C_queryir_guard"]["retry_calls"] for r in combined_rows)),
            2,
        ),
        "wall_s_total": round(elapsed, 3),
    }
    print(json.dumps(c_stats, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
