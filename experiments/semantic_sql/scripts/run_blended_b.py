#!/usr/bin/env python
"""EXP-011 path A (prompt-blend): Arm B on dev using the restored B_prev prompt
plus typed GBNF and the redundant-dimension lint.

CPU only; zero GPU, zero Modal, zero LoRA/cartridge training.  Preserves all
Phase-1 artifacts (writes separate checkpoint/full outputs).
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
    SemanticGuardOracle,
    build_queryir_gbnf,
    build_queryir_prompt,
)
from experiments.semantic_sql.schemas import all_schemas  # noqa: E402
from experiments.semantic_sql.scripts.run_cpu_baseline import eval_sql_hidden  # noqa: E402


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
    parser.add_argument("--request-timeout", type=float, default=240.0)
    parser.add_argument(
        "--checkpoint-path",
        default=str(
            REPO_ROOT
            / "experiments/semantic_sql/artifacts/cpu_baseline_blended_b_checkpoint.jsonl"
        ),
    )
    parser.add_argument(
        "--full-path",
        default=str(
            REPO_ROOT
            / "experiments/semantic_sql/artifacts/cpu_baseline_blended_b_full.json"
        ),
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true", default=True)
    args = parser.parse_args(argv)

    artifacts = Path(args.artifacts_dir)
    rows_in = [
        json.loads(line)
        for line in (artifacts / "dev.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        rows_in = rows_in[: args.limit]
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
    if args.resume and checkpoint_path.exists():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                completed[rec["id"]] = rec

    model_path = Path(args.model_gguf)
    server_bin = Path(args.server_bin)
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t_run = time.perf_counter()
    results: List[Dict[str, Any]] = []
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
            for row in rows_in:
                if row["id"] in completed:
                    results.append(completed[row["id"]])
                    continue
                layer = layers[row["schema"]]
                primary = db_paths[row["schema"]]["primary"]
                hidden = db_paths[row["schema"]]["hidden"]
                oracle = SemanticGuardOracle(layer)
                ordered = bool(row["gold_ir"].get("order_by"))
                gbnf = build_queryir_gbnf(layer)
                prompt = build_queryir_prompt(layer, row["question"])
                t0 = time.perf_counter()
                gen_error = None
                text = ""
                try:
                    res = backend.generate(
                        prompt,
                        gbnf=gbnf,
                        max_tokens=args.max_tokens,
                        temperature=0.0,
                        seed=42,
                        timeout=args.request_timeout,
                    )
                    text = str(res.get("text") or "")
                    tokens = int(res.get("tokens_generated") or 0)
                    prefill_ms = round(float(res.get("prefill_ms") or 0.0), 2)
                    decode_ms = round(float(res.get("decode_ms") or 0.0), 2)
                except Exception as exc:  # noqa: BLE001
                    gen_error = f"generation_error:{exc}"
                    tokens = 0
                    prefill_ms = 0.0
                    decode_ms = 0.0
                wall = time.perf_counter() - t0
                oracle_res = oracle.score(row["question"], text, primary)
                ex, herr, nrows = eval_sql_hidden(
                    oracle_res.sql, row["gold_sql"], hidden, ordered
                )
                rec = {
                    "id": row["id"],
                    "schema": row["schema"],
                    "slice": row["slice"],
                    "template_id": row["template_id"],
                    "question": row["question"],
                    "gold_ir": row["gold_ir"],
                    "gold_sql": row["gold_sql"],
                    "pair_id": row.get("pair_id"),
                    "pair_kind": row.get("pair_kind"),
                    "variant_of": row.get("variant_of"),
                    "B_queryir": {
                        "rank": oracle_res.rank,
                        "status": oracle_res.status,
                        "blame_ids": oracle_res.blame_ids,
                        "repair_hints": oracle_res.repair_hints,
                        "ir": oracle_res.ir,
                        "sql": oracle_res.sql,
                        "ex_hidden": ex,
                        "hidden_error": herr,
                        "pred_row_count_hidden": nrows,
                        "tokens_generated": tokens,
                        "wall_s": round(wall, 4),
                        "prefill_ms": prefill_ms,
                        "decode_ms": decode_ms,
                        "generation_error": gen_error,
                        "output_text": text,
                    },
                }
                results.append(rec)
                completed[rec["id"]] = rec
                ckpt.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
                ckpt.flush()
                os.fsync(ckpt.fileno())
                print(
                    f"[{len(results)}/{len(rows_in)}] {row['id']} {row['schema']}/{row['slice']} "
                    f"B={ex} rank={oracle_res.rank} tok={tokens} "
                    f"prefill={prefill_ms} decode={decode_ms}",
                    flush=True,
                )
    elapsed = time.perf_counter() - t_run
    by_id = {r["id"]: r for r in results}
    results = [by_id[r["id"]] for r in rows_in]
    full_path = Path(args.full_path)
    full_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary = {
        "started_utc": started,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s_total": round(elapsed, 3),
        "n": len(results),
        "correct": sum(r["B_queryir"]["ex_hidden"] for r in results),
        "metadata": {
            "model_gguf": str(model_path),
            "runtime": str(server_bin),
            "device": "cpu",
            "threads": args.threads,
            "n_ctx": args.n_ctx,
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
            "seed": 42,
            "modal_spend_usd": 0.0,
            "kaggle_gpu_used": 0,
        },
    }
    (full_path.parent / "cpu_baseline_blended_b_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
