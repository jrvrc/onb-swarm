#!/usr/bin/env python
"""EXP-011 Phase-1 zero-LoRA CPU baseline: Arm R/A/B/C on the dev split.

Arms:
  R  non-LLM regex/keyword extractor -> compile -> SQLite (anti-regex bar)
  A  raw Text-to-SQL from the base model -> SqlOracle -> SQLite
  B  Semantic-BI QueryIR under schema-derived GBNF -> compile -> SQLite
  C  Arm B + SemanticGuardOracle blame/repair retries + rollback_on_regress

CPU only (open-neural-bus.cpp onb-server, Qwen2.5-Coder-1.5B-Instruct Q4_K_M),
zero GPU, zero Modal, zero LoRA/cartridge training.  No hidden-DB feedback is
used by Arm C (its oracle/rollback only sees the primary DB); EX is scored
afterwards on the hidden fixture DB.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onb_swarm.cpp_backend import CppServerBackend, CppServerError  # noqa: E402
from onb_swarm.mcnemar import exact_mcnemar_counts  # noqa: E402
from onb_swarm.semantic_sql import (  # noqa: E402
    RankRollback,
    SemanticGuardOracle,
    SemanticSQLError,
    build_queryir_gbnf,
    build_queryir_prompt,
    build_raw_sql_prompt,
    compile_ir_to_sql,
    execute_select,
    extract_ir_regex,
    extract_sql,
    rows_equal,
    score_raw_sql,
)
from experiments.semantic_sql.schemas import all_schemas  # noqa: E402

SLICES = (
    "lexical",
    "paraphrase_synonym",
    "negation_and_distractor",
    "composite_multihop",
)
ARMS = ("R_regex", "A_raw_sql", "B_queryir", "C_queryir_guard")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 100.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(100 * max(0.0, center - half), 2), round(100 * min(1.0, center + half), 2))


def summarize_arm(rows: Sequence[Mapping[str, Any]], arm: str) -> Dict[str, Any]:
    n = len(rows)
    correct = sum(1 for r in rows if r[arm]["ex_hidden"] == 1)
    ranks = collections.Counter(f"{r[arm]['rank']:.2f}" for r in rows)
    wrong = n - correct
    silent = sum(
        1 for r in rows if r[arm]["rank"] >= 1.0 - 1e-9 and r[arm]["ex_hidden"] == 0
    )
    tokens = [float(r[arm].get("tokens_generated") or 0) for r in rows]
    walls = [float(r[arm].get("wall_s") or 0.0) for r in rows]
    statuses = collections.Counter(str(r[arm].get("status") or "unknown") for r in rows)
    blame_counts: collections.Counter = collections.Counter()
    for r in rows:
        for b in r[arm].get("blame_ids") or []:
            blame_counts[b.split(":", 1)[0]] += 1
    return {
        "n": n,
        "correct": correct,
        "ex_percent": round(100.0 * correct / n, 2) if n else 0.0,
        "wilson_95_ci_percent": list(wilson_ci(correct, n)),
        "rank_breakdown": {f"{k:.2f}": ranks.get(f"{k:.2f}", 0) for k in (0.0, 0.25, 0.60, 1.0)},
        "silent_error_count": silent,
        "silent_error_share_of_wrong_percent": round(
            100.0 * silent / wrong, 2
        ) if wrong else 0.0,
        "mean_tokens_per_task": round(sum(tokens) / n, 2) if n else 0.0,
        "mean_wall_s_per_task": round(sum(walls) / n, 3) if n else 0.0,
        "status_counts": dict(sorted(statuses.items())),
        "blame_code_counts": dict(sorted(blame_counts.items())),
        "lint_error_count": sum(
            1 for r in rows if r[arm].get("status") in ("lint_error",)
        ),
        "lint_error_ex0_catch_count": sum(
            1
            for r in rows
            if r[arm].get("status") == "lint_error" and r[arm]["ex_hidden"] == 0
        ),
        "lint_error_ex1_fp_count": sum(
            1
            for r in rows
            if r[arm].get("status") == "lint_error" and r[arm]["ex_hidden"] == 1
        ),
    }


def mcnemar_pair(rows: Sequence[Mapping[str, Any]], arm_x: str, arm_y: str) -> Dict[str, Any]:
    xs = [r[arm_x]["ex_hidden"] == 1 for r in rows]
    ys = [r[arm_y]["ex_hidden"] == 1 for r in rows]
    x_only = sum(1 for x, y in zip(xs, ys) if x and not y)
    y_only = sum(1 for x, y in zip(xs, ys) if y and not x)
    both = sum(1 for x, y in zip(xs, ys) if x and y)
    neither = sum(1 for x, y in zip(xs, ys) if not x and not y)
    stats = exact_mcnemar_counts(x_only, y_only)
    n = len(rows)
    return {
        "n": n,
        "arm_X": arm_x,
        "arm_Y": arm_y,
        "X_correct": both + x_only,
        "Y_correct": both + y_only,
        "X_only_correct": x_only,
        "Y_only_correct": y_only,
        "both_correct": both,
        "both_wrong": neither,
        "net_X_minus_Y": x_only - y_only,
        "exact_two_sided_p": stats["exact_two_sided_p"],
        "chi2_continuity_corrected": stats["chi2_continuity_corrected"],
        "p_chi2_continuity_corrected": stats["p_chi2_continuity_corrected"],
    }


def perturbation_consistency(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    groups = collections.defaultdict(list)
    kinds = {}
    for row in rows:
        pid = row.get("pair_id")
        if not pid:
            continue
        groups[pid].append(row)
        kinds[pid] = row.get("pair_kind")
    out: Dict[str, Any] = {
        "pairs_total": len(groups),
        "by_kind": {},
        "by_arm": {},
    }
    for pid, items in groups.items():
        kind = str(kinds[pid])
        out["by_kind"].setdefault(
            kind, {"pairs": 0, "arms": {a: {"both_correct": 0, "consistency_percent": 0.0} for a in ARMS}}
        )
        out["by_kind"][kind]["pairs"] += 1
    for arm in ARMS:
        both_total = 0
        for pid, items in groups.items():
            both = all(r[arm]["ex_hidden"] == 1 for r in items)
            if both:
                both_total += 1
                out["by_kind"][str(kinds[pid])]["arms"][arm]["both_correct"] += 1
        out["by_arm"][arm] = {
            "pairs": len(groups),
            "both_correct": both_total,
            "consistency_percent": round(100.0 * both_total / len(groups), 2) if groups else 0.0,
        }
    for kind, d in out["by_kind"].items():
        for arm in ARMS:
            c = d["arms"][arm]["both_correct"]
            d["arms"][arm]["consistency_percent"] = (
                round(100.0 * c / d["pairs"], 2) if d["pairs"] else 0.0
            )
    return out


def eval_sql_hidden(
    sql: Optional[str], gold_sql: str, hidden_db: Path, ordered: bool
) -> Tuple[int, Optional[str], int]:
    if not sql:
        return 0, "no_sql", 0
    gold_rows, gerr = execute_select(hidden_db, gold_sql, timeout_s=2.0)
    if gerr is not None or gold_rows is None:
        return 0, f"gold_hidden_error:{gerr}", 0
    pred_rows, perr = execute_select(hidden_db, sql, timeout_s=2.0)
    if perr is not None or pred_rows is None:
        return 0, perr or "exec_error", 0
    return (1 if rows_equal(gold_rows, pred_rows, ordered=ordered) else 0), None, len(pred_rows)


def normalize_output(text: str) -> str:
    try:
        parsed = json.loads(str(text).strip())
        return json.dumps(parsed, sort_keys=True, separators=(",", ":"))
    except Exception:
        return " ".join(str(text).split())


def repair_prompt(
    layer,
    question: str,
    previous_output: str,
    blame_ids: Sequence[str],
    hints: Sequence[str],
) -> str:
    base = build_queryir_prompt(layer, question)
    feedback = (
        "\nYour previous JSON response was:\n"
        + str(previous_output).strip()
        + "\nThe deterministic SemanticGuardOracle found these issues:\n- "
        + "\n- ".join(
            f"{b}: {h}" for b, h in zip(blame_ids, hints)
        )
        + "\nReturn a corrected compact QueryIR JSON object only, no prose.\nJSON:"
    )
    # Insert feedback before the final JSON marker to keep schema prompt first.
    if base.endswith("JSON:"):
        return base[: -len("JSON:")] + feedback
    return base + feedback


def run_baseline(args: argparse.Namespace) -> Dict[str, Any]:
    artifacts = Path(args.artifacts_dir)
    dev_jsonl = Path(args.dev_jsonl) if args.dev_jsonl else artifacts / "dev.jsonl"
    rows_in = [json.loads(line) for line in dev_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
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
    metadata = {
        "model_gguf": str(model_path),
        "model_gguf_sha256": sha256_file(model_path),
        "model_gguf_bytes": model_path.stat().st_size,
        "runtime": str(server_bin),
        "runtime_sha256": sha256_file(server_bin),
        "device": "cpu",
        "threads": args.threads,
        "n_ctx": args.n_ctx,
        "max_tokens_single": args.max_tokens,
        "temperature_single": 0.0,
        "temperature_retry": args.retry_temperature,
        "retry_max": args.max_retries,
        "seed": 42,
        "modal_spend_usd": 0.0,
        "kaggle_gpu_used": 0,
        "label": "Semantic-BI (NL -> QueryIR -> SQL)",
    }

    def score_row(row: Dict[str, Any], backend: CppServerBackend) -> Dict[str, Any]:
        layer = layers[row["schema"]]
        primary = db_paths[row["schema"]]["primary"]
        hidden = db_paths[row["schema"]]["hidden"]
        oracle = SemanticGuardOracle(layer)
        ordered = bool(row["gold_ir"].get("order_by"))
        out: Dict[str, Any] = {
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
        }

        # --- Arm R: deterministic regex/keyword baseline ---
        t0 = time.perf_counter()
        r_ir = extract_ir_regex(row["question"], layer)
        r_oracle = oracle.score(row["question"], r_ir, primary)
        if r_oracle.sql is None:
            try:
                r_sql = compile_ir_to_sql(r_ir, layer)
            except SemanticSQLError:
                r_sql = None
        else:
            r_sql = r_oracle.sql
        r_ex, r_err, r_nrows = eval_sql_hidden(r_sql, row["gold_sql"], hidden, ordered)
        out["R_regex"] = {
            "rank": r_oracle.rank,
            "status": r_oracle.status,
            "blame_ids": r_oracle.blame_ids,
            "ir": r_ir,
            "sql": r_sql,
            "ex_hidden": r_ex,
            "hidden_error": r_err,
            "pred_row_count_hidden": r_nrows,
            "tokens_generated": 0,
            "wall_s": round(time.perf_counter() - t0, 4),
            "output_text": None,
        }

        # --- Arm A: raw SQL baseline ---
        raw_prompt = build_raw_sql_prompt(layer, row["question"])
        t0 = time.perf_counter()
        a_error = None
        a_text = ""
        a_tokens = 0
        a_wall = 0.0
        try:
            res_a = backend.generate(
                raw_prompt,
                gbnf=None,
                max_tokens=args.max_tokens,
                temperature=0.0,
                seed=42,
                timeout=args.request_timeout,
            )
            a_text = str(res_a.get("text") or "")
            a_tokens = int(res_a.get("tokens_generated") or 0)
            a_wall = time.perf_counter() - t0
        except Exception as exc:  # noqa: BLE001
            a_error = f"generation_error:{exc}"
            a_wall = time.perf_counter() - t0
        a_sql = extract_sql(a_text)
        a_oracle = score_raw_sql(row["question"], a_text, primary)
        a_ex, a_hidden_err, a_nrows = eval_sql_hidden(a_sql, row["gold_sql"], hidden, ordered)
        out["A_raw_sql"] = {
            "rank": a_oracle.rank,
            "status": a_oracle.status,
            "blame_ids": a_oracle.blame_ids,
            "sql": a_sql or None,
            "ex_hidden": a_ex,
            "hidden_error": a_hidden_err,
            "pred_row_count_hidden": a_nrows,
            "tokens_generated": a_tokens,
            "wall_s": round(a_wall, 4),
            "prefill_ms": round(float(res_a.get("prefill_ms") or 0.0), 2) if a_error is None else 0.0,
            "decode_ms": round(float(res_a.get("decode_ms") or 0.0), 2) if a_error is None else 0.0,
            "generation_error": a_error,
            "output_text": a_text,
        }

        # --- Arm B initial QueryIR under GBNF ---
        gbnf = build_queryir_gbnf(layer)
        q_prompt = build_queryir_prompt(layer, row["question"])
        attempts: List[Dict[str, Any]] = []
        t0 = time.perf_counter()
        b_error = None
        b_text = ""
        b_tokens = 0
        b_wall = 0.0
        try:
            res_b = backend.generate(
                q_prompt,
                gbnf=gbnf,
                max_tokens=args.max_tokens,
                temperature=0.0,
                seed=42,
                timeout=args.request_timeout,
            )
            b_text = str(res_b.get("text") or "")
            b_tokens = int(res_b.get("tokens_generated") or 0)
            b_wall = time.perf_counter() - t0
        except Exception as exc:  # noqa: BLE001
            b_error = f"generation_error:{exc}"
            b_wall = time.perf_counter() - t0
        b_oracle = oracle.score(row["question"], b_text, primary)
        b_ex, b_hidden_err, b_nrows = eval_sql_hidden(b_oracle.sql, row["gold_sql"], hidden, ordered)
        out["B_queryir"] = {
            "rank": b_oracle.rank,
            "status": b_oracle.status,
            "blame_ids": b_oracle.blame_ids,
            "repair_hints": b_oracle.repair_hints,
            "ir": b_oracle.ir,
            "sql": b_oracle.sql,
            "ex_hidden": b_ex,
            "hidden_error": b_hidden_err,
            "pred_row_count_hidden": b_nrows,
            "tokens_generated": b_tokens,
            "wall_s": round(b_wall, 4),
            "prefill_ms": round(float(res_b.get("prefill_ms") or 0.0), 2) if b_error is None else 0.0,
            "decode_ms": round(float(res_b.get("decode_ms") or 0.0), 2) if b_error is None else 0.0,
            "generation_error": b_error,
            "output_text": b_text,
        }
        attempts.append(
            {
                "attempt": 0,
                "rank": b_oracle.rank,
                "status": b_oracle.status,
                "blame_ids": b_oracle.blame_ids,
                "repair_hints": b_oracle.repair_hints,
                "ir": b_oracle.ir,
                "sql": b_oracle.sql,
                "ex_hidden": b_ex,
                "tokens_generated": b_tokens,
                "wall_s": round(b_wall, 4),
                "output_text": b_text,
            }
        )

        # --- Arm C: repair retries + rollback_on_regress (primary DB only) ---
        rollback = RankRollback()
        rollback.consider(b_oracle.rank, attempts[-1])
        retry_calls = 0
        retries_triggered = 0
        duplicate_patch_attempts = 0
        seen_outputs = {normalize_output(b_text)} if b_text else set()
        total_c_tokens = b_tokens
        total_c_wall = b_wall
        current = attempts[-1]
        attempt_idx = 0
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
                row["question"],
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
            ro = oracle.score(row["question"], r_text, primary)
            rex, rherr, rnrows = eval_sql_hidden(
                ro.sql, row["gold_sql"], hidden, ordered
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
        out["C_queryir_guard"] = {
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
            "fixed_to_ex1": 1 if (b_ex == 0 and best["ex_hidden"] == 1) else 0,
            "initial_rank": b_oracle.rank,
            "initial_ex_hidden": b_ex,
            "selected_attempt": best["attempt"],
            "attempts": [
                {k: v for k, v in a.items() if k != "output_text"}
                for a in attempts
            ],
            "attempt_count": len(attempts),
            "output_text": best.get("output_text") if best.get("attempt", 0) > 0 else None,
        }
        return out

    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t_run = time.perf_counter()
    results: List[Dict[str, Any]] = []
    # Arm R is pure CPU and can be computed without the model; still fill all
    # arms per row using the persistent server.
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
                rec = score_row(row, backend)
                results.append(rec)
                completed[row["id"]] = rec
                ckpt.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
                ckpt.flush()
                os.fsync(ckpt.fileno())
                print(
                    f"[{len(results)}/{len(rows_in)}] {row['id']} {row['schema']}/{row['slice']} "
                    f"R={rec['R_regex']['ex_hidden']} A={rec['A_raw_sql']['ex_hidden']} "
                    f"B={rec['B_queryir']['ex_hidden']} C={rec['C_queryir_guard']['ex_hidden']} "
                    f"ranks B={rec['B_queryir']['rank']} C={rec['C_queryir_guard']['rank']}",
                    flush=True,
                )
    elapsed = time.perf_counter() - t_run

    # Keep original dev order.
    by_id = {r["id"]: r for r in results}
    results = [by_id[r["id"]] for r in rows_in]

    overall = {a: summarize_arm(results, a) for a in ARMS}
    by_slice: Dict[str, Dict[str, Any]] = {}
    for sl in SLICES:
        sub = [r for r in results if r["slice"] == sl]
        by_slice[sl] = {a: summarize_arm(sub, a) for a in ARMS}
    nonlex = [r for r in results if r["slice"] != "lexical"]
    nonlex_summary = {a: summarize_arm(nonlex, a) for a in ARMS}

    comparisons = {}
    for x, y in (
        ("B_queryir", "R_regex"),
        ("B_queryir", "A_raw_sql"),
        ("C_queryir_guard", "B_queryir"),
        ("C_queryir_guard", "A_raw_sql"),
        ("A_raw_sql", "R_regex"),
    ):
        key = f"{x}_vs_{y}"
        comparisons[key] = {
            "overall": mcnemar_pair(results, x, y),
            "non_lexical": mcnemar_pair(nonlex, x, y),
        }

    c_rows = results
    c_stats = {
        "questions": len(c_rows),
        "questions_with_retries": sum(
            1 for r in c_rows if r["C_queryir_guard"]["retry_calls"] > 0
        ),
        "total_retry_calls": sum(r["C_queryir_guard"]["retry_calls"] for r in c_rows),
        "fixed_to_ex1_questions": sum(
            r["C_queryir_guard"]["fixed_to_ex1"] for r in c_rows
        ),
        "rollbacks_fired_total": sum(
            r["C_queryir_guard"]["rollbacks_fired"] for r in c_rows
        ),
        "duplicate_patch_attempts": sum(
            r["C_queryir_guard"]["duplicate_patch_attempts"] for r in c_rows
        ),
        "duplicate_patch_percent_of_retry_calls": round(
            100.0
            * sum(r["C_queryir_guard"]["duplicate_patch_attempts"] for r in c_rows)
            / max(1, sum(r["C_queryir_guard"]["retry_calls"] for r in c_rows)),
            2,
        ),
        "attempts_distribution": dict(
            sorted(collections.Counter(r["C_queryir_guard"]["attempt_count"] for r in c_rows).items())
        ),
    }

    report = {
        "experiment": "EXP-011",
        "phase": 1,
        "label": "Semantic-BI (NL -> QueryIR -> SQL)",
        "not_label": "unconstrained Text-to-SQL",
        "started_utc": started_at,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s_total": round(elapsed, 3),
        "metadata": metadata,
        "evaluation": {
            "dev_rows": len(results),
            "dev_base_rows": sum(1 for r in results if not r.get("variant_of")),
            "dev_perturbation_variants": sum(1 for r in results if r.get("variant_of")),
            "primary_db_used_for_oracle_rollback": True,
            "hidden_db_used_only_for_ex_scoring": True,
            "ex_comparison": "ordered rows if gold IR has order_by else unordered multiset; floats rounded 6dp",
        },
        "overall": overall,
        "by_slice": by_slice,
        "non_lexical_combined": nonlex_summary,
        "mcnemar": comparisons,
        "perturbation_consistency": perturbation_consistency(results),
        "arm_c_internals": c_stats,
        "examples_pool": {
            "paraphrase_B_correct_A_wrong_R_wrong": [
                {
                    "id": r["id"],
                    "schema": r["schema"],
                    "question": r["question"],
                    "gold_sql": r["gold_sql"],
                    "B_sql": r["B_queryir"].get("sql"),
                    "A_sql": r["A_raw_sql"].get("sql"),
                    "R_ir": r["R_regex"].get("ir"),
                }
                for r in results
                if r["slice"] == "paraphrase_synonym"
                and r["B_queryir"]["ex_hidden"] == 1
                and r["A_raw_sql"]["ex_hidden"] == 0
                and r["R_regex"]["ex_hidden"] == 0
            ][:5],
            "negation_B_correct_A_wrong_or_wrong_op": [
                {
                    "id": r["id"],
                    "schema": r["schema"],
                    "question": r["question"],
                    "gold_sql": r["gold_sql"],
                    "B_sql": r["B_queryir"].get("sql"),
                    "A_sql": r["A_raw_sql"].get("sql"),
                    "B_rank": r["B_queryir"]["rank"],
                    "A_rank": r["A_raw_sql"]["rank"],
                }
                for r in results
                if r["slice"] == "negation_and_distractor"
                and r["B_queryir"]["ex_hidden"] == 1
            ][:5],
            "guard_repair_or_rollback": [
                {
                    "id": r["id"],
                    "schema": r["schema"],
                    "question": r["question"],
                    "gold_sql": r["gold_sql"],
                    "B_rank": r["B_queryir"]["rank"],
                    "B_blames": r["B_queryir"]["blame_ids"],
                    "C_rank": r["C_queryir_guard"]["rank"],
                    "C_ex_hidden": r["C_queryir_guard"]["ex_hidden"],
                    "B_ex_hidden": r["B_queryir"]["ex_hidden"],
                    "retry_calls": r["C_queryir_guard"]["retry_calls"],
                    "rollbacks_fired": r["C_queryir_guard"]["rollbacks_fired"],
                    "attempts": r["C_queryir_guard"]["attempts"],
                }
                for r in results
                if r["C_queryir_guard"]["retry_calls"] > 0
            ][:10],
            "remaining_silent_failures": [
                {
                    "id": r["id"],
                    "schema": r["schema"],
                    "slice": r["slice"],
                    "question": r["question"],
                    "gold_sql": r["gold_sql"],
                    "B_sql": r["B_queryir"].get("sql"),
                    "A_sql": r["A_raw_sql"].get("sql"),
                    "B_rank": r["B_queryir"]["rank"],
                    "A_rank": r["A_raw_sql"]["rank"],
                }
                for r in results
                if r["B_queryir"]["ex_hidden"] == 0
                and r["B_queryir"]["rank"] >= 1.0 - 1e-9
            ][:5],
        },
    }
    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    full_path = Path(args.full_path)
    full_path.parent.mkdir(parents=True, exist_ok=True)
    full_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(
        {
            "overall": {a: {k: overall[a][k] for k in ("correct", "n", "ex_percent", "wilson_95_ci_percent", "silent_error_count")} for a in ARMS},
            "non_lexical": {a: {k: nonlex_summary[a][k] for k in ("correct", "n", "ex_percent")} for a in ARMS},
            "arm_c_internals": c_stats,
            "wall_s_total": round(elapsed, 3),
        },
        indent=2,
    ), flush=True)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", default=str(REPO_ROOT / "experiments/semantic_sql/artifacts"))
    parser.add_argument("--dev-jsonl", default=None)
    parser.add_argument("--model-gguf", default="/home/vm/.cache/exp010_blood/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")
    parser.add_argument("--server-bin", default="/home/vm/repositories/open-neural-bus.cpp/build/onb-server")
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--retry-temperature", type=float, default=0.2)
    parser.add_argument("--request-timeout", type=float, default=240.0)
    parser.add_argument("--checkpoint-path", default=str(REPO_ROOT / "experiments/semantic_sql/artifacts/cpu_baseline_checkpoint.jsonl"))
    parser.add_argument("--report-path", default=str(REPO_ROOT / "experiments/semantic_sql/artifacts/cpu_baseline_report.json"))
    parser.add_argument("--full-path", default=str(REPO_ROOT / "experiments/semantic_sql/artifacts/cpu_baseline_full.json"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true", default=True)
    args = parser.parse_args(argv)
    run_baseline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
