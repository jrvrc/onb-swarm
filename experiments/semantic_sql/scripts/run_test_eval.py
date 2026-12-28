#!/usr/bin/env python
"""EXP-011 frozen sealed `test` evaluation (n=120, CPU, one-shot).

Frozen at commit 3adfdf3:
  R  regex/keyword baseline
  A  raw Text-to-SQL baseline (base model, greedy)
  B  frozen B_prev QueryIR prompt + typed GBNF (single pass, T=0, seed=42)
  C  Arm B + SemanticGuardOracle (incl. grouping lint) + non-copying
     diagnostic retry prompt (T=0.3, max_retries=2) + rollback_on_regress

CPU only; zero GPU, zero Modal, zero LoRA/cartridge training. The hidden DB is
used only for post-hoc EX_hidden scoring; Arm C's oracle/rollback sees only the
primary DB.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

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
    SemanticSQLError,
    build_queryir_gbnf,
    build_queryir_prompt,
    build_queryir_repair_prompt,
    build_raw_sql_prompt,
    compile_ir_to_sql,
    extract_ir_regex,
    extract_sql,
    run_lints,
    score_raw_sql,
)
from experiments.semantic_sql.schemas import all_schemas  # noqa: E402
from experiments.semantic_sql.scripts.run_cpu_baseline import (  # noqa: E402
    ARMS,
    SLICES,
    eval_sql_hidden,
    mcnemar_pair,
    normalize_output,
    perturbation_consistency,
    sha256_file,
    summarize_arm,
)

FROZEN_COMMIT = "3adfdf3"
FROZEN_SEMANTIC_SQL_SHA256 = (
    "cd3ae7be4491dcba86acdbe21dbffe2591a3e22213edda529b35064fc95044b6"
)
FROZEN_TEST_JSONL_SHA256 = (
    "f88b3f1ce3db4740c6c0b1c7b01faec3d823c044c3f0696b1f8665fdd1d8cee7"
)
FROZEN_SCHEMAS_JSON_SHA256 = (
    "669b22df51da3ea39645f79a5ba3c370dab533e8702509e268a7f1063c914181"
)

GROUPING_LINT_PREFIX = "redundant_dimension_with_equality_filter:"


def _is_lint_error(rec: Mapping[str, Any]) -> bool:
    return rec.get("status") == "lint_error"


def _has_grouping_lint(rec: Mapping[str, Any]) -> bool:
    return any(
        str(b).startswith(GROUPING_LINT_PREFIX) for b in (rec.get("blame_ids") or [])
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts-dir",
        default=str(REPO_ROOT / "experiments/semantic_sql/artifacts"),
    )
    parser.add_argument(
        "--test-jsonl",
        default=str(REPO_ROOT / "experiments/semantic_sql/artifacts/test.jsonl"),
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
    parser.add_argument("--retry-temperature", type=float, default=0.3)
    parser.add_argument("--request-timeout", type=float, default=240.0)
    parser.add_argument(
        "--checkpoint-path",
        default=str(
            REPO_ROOT
            / "experiments/semantic_sql/artifacts/test_eval_checkpoint.jsonl"
        ),
    )
    parser.add_argument(
        "--full-path",
        default=str(REPO_ROOT / "experiments/semantic_sql/artifacts/test_eval_full.json"),
    )
    parser.add_argument(
        "--report-path",
        default=str(
            REPO_ROOT / "experiments/semantic_sql/artifacts/test_eval_report.json"
        ),
    )
    args = parser.parse_args(argv)

    artifacts = Path(args.artifacts_dir)
    test_path = Path(args.test_jsonl)
    rows_in = [
        json.loads(line)
        for line in test_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    layers = all_schemas()
    db_paths = {
        s: {
            "primary": artifacts / "dbs" / f"{s}_primary.sqlite",
            "hidden": artifacts / "dbs" / f"{s}_hidden.sqlite",
        }
        for s in layers
    }

    semantic_sql_path = REPO_ROOT / "src/onb_swarm/semantic_sql.py"
    schemas_json_path = artifacts / "schemas.json"
    semantic_sql_sha = sha256_file(semantic_sql_path)
    test_jsonl_sha = sha256_file(test_path)
    schemas_json_sha = sha256_file(schemas_json_path)
    if semantic_sql_sha != FROZEN_SEMANTIC_SQL_SHA256:
        raise SystemExit(
            f"frozen semantic_sql.py hash mismatch: {semantic_sql_sha}"
        )
    if test_jsonl_sha != FROZEN_TEST_JSONL_SHA256:
        raise SystemExit(f"frozen test.jsonl hash mismatch: {test_jsonl_sha}")
    if schemas_json_sha != FROZEN_SCHEMAS_JSON_SHA256:
        raise SystemExit(f"frozen schemas.json hash mismatch: {schemas_json_sha}")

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
    metadata = {
        "experiment": "EXP-011",
        "split": "test",
        "frozen_commit": FROZEN_COMMIT,
        "label": "Semantic-BI (NL -> QueryIR -> SQL)",
        "not_label": "unconstrained Text-to-SQL",
        "zero_lora": True,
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
        "retry_temperature": args.retry_temperature,
        "retry_max": args.max_retries,
        "seed": 42,
        "modal_spend_usd": 0.0,
        "kaggle_gpu_used": 0,
        "frozen_hashes": {
            "src/onb_swarm/semantic_sql.py": semantic_sql_sha,
            "artifacts/test.jsonl": test_jsonl_sha,
            "artifacts/schemas.json": schemas_json_sha,
        },
        "db_hashes": {
            f"{s}_{kind}": sha256_file(db_paths[s][kind])
            for s in sorted(layers)
            for kind in ("primary", "hidden")
        },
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
        a_prefill = 0.0
        a_decode = 0.0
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
            a_prefill = round(float(res_a.get("prefill_ms") or 0.0), 2)
            a_decode = round(float(res_a.get("decode_ms") or 0.0), 2)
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
            "prefill_ms": a_prefill,
            "decode_ms": a_decode,
            "generation_error": a_error,
            "output_text": a_text,
        }

        # --- Arm B: frozen B_prev QueryIR prompt + typed GBNF ---
        gbnf = build_queryir_gbnf(layer)
        q_prompt = build_queryir_prompt(layer, row["question"])
        t0 = time.perf_counter()
        b_error = None
        b_text = ""
        b_tokens = 0
        b_wall = 0.0
        b_prefill = 0.0
        b_decode = 0.0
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
            b_prefill = round(float(res_b.get("prefill_ms") or 0.0), 2)
            b_decode = round(float(res_b.get("decode_ms") or 0.0), 2)
            b_wall = time.perf_counter() - t0
        except Exception as exc:  # noqa: BLE001
            b_error = f"generation_error:{exc}"
            b_wall = time.perf_counter() - t0
        b_oracle = oracle.score(row["question"], b_text, primary)
        b_ex, b_hidden_err, b_nrows = eval_sql_hidden(
            b_oracle.sql, row["gold_sql"], hidden, ordered
        )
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
            "prefill_ms": b_prefill,
            "decode_ms": b_decode,
            "generation_error": b_error,
            "output_text": b_text,
        }
        init_att = {
            "attempt": 0,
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
            "output_text": b_text,
        }

        # --- Arm C: frozen blended guard retries + rollback_on_regress ---
        attempts: List[Dict[str, Any]] = [init_att]
        rollback = RankRollback()
        rollback.consider(b_oracle.rank, init_att)
        retry_calls = 0
        retries_triggered = 0
        duplicate_patch_attempts = 0
        seen_outputs = {normalize_output(b_text)} if b_text else set()
        total_c_tokens = b_tokens
        total_c_wall = b_wall
        current = init_att
        attempt_idx = 0
        while (
            attempt_idx < args.max_retries
            and rollback.best_rank < 1.0 - 1e-9
            and not (b_error if attempt_idx == 0 else False)
        ):
            retry_calls += 1
            if attempt_idx == 0:
                retries_triggered += 1
            feedback = build_queryir_repair_prompt(
                layer,
                row["question"],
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
            rex, rherr, rnrows = eval_sql_hidden(ro.sql, row["gold_sql"], hidden, ordered)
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
            "regressed_from_ex1": 1 if (b_ex == 1 and best["ex_hidden"] == 0) else 0,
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
                    f"[{len(results)}/{len(rows_in)}] {rec['id']} "
                    f"{rec['schema']}/{rec['slice']} "
                    f"R={rec['R_regex']['ex_hidden']} "
                    f"A={rec['A_raw_sql']['ex_hidden']} "
                    f"B={rec['B_queryir']['ex_hidden']} "
                    f"C={rec['C_queryir_guard']['ex_hidden']} "
                    f"retries={rec['C_queryir_guard']['retry_calls']} "
                    f"ranks B={rec['B_queryir']['rank']} "
                    f"C={rec['C_queryir_guard']['rank']}",
                    flush=True,
                )
    elapsed = time.perf_counter() - t_run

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
        ("C_queryir_guard", "B_queryir"),
        ("C_queryir_guard", "A_raw_sql"),
        ("C_queryir_guard", "R_regex"),
        ("B_queryir", "A_raw_sql"),
        ("B_queryir", "R_regex"),
    ):
        comparisons[f"{x}_vs_{y}"] = {
            "overall": mcnemar_pair(results, x, y),
            "non_lexical": mcnemar_pair(nonlex, x, y),
        }

    # Arm C internals
    c_rows = results
    c_stats = {
        "questions": len(c_rows),
        "questions_with_retries": sum(
            1 for r in c_rows if r["C_queryir_guard"]["retry_calls"] > 0
        ),
        "retries_triggered": sum(
            r["C_queryir_guard"]["retries_triggered"] for r in c_rows
        ),
        "total_retry_calls": sum(
            r["C_queryir_guard"]["retry_calls"] for r in c_rows
        ),
        "fixed_to_ex1_questions": sum(
            r["C_queryir_guard"]["fixed_to_ex1"] for r in c_rows
        ),
        "regressions": sum(
            r["C_queryir_guard"]["regressed_from_ex1"] for r in c_rows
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
            sorted(
                collections.Counter(
                    r["C_queryir_guard"]["attempt_count"] for r in c_rows
                ).items()
            )
        ),
        "selected_attempt_distribution": dict(
            sorted(
                collections.Counter(
                    r["C_queryir_guard"]["selected_attempt"] for r in c_rows
                ).items()
            )
        ),
        "fixed_to_ex1_ids": [
            r["id"]
            for r in c_rows
            if r["C_queryir_guard"]["fixed_to_ex1"] == 1
        ],
        "regression_ids": [
            r["id"]
            for r in c_rows
            if r["C_queryir_guard"]["regressed_from_ex1"] == 1
        ],
    }

    # Lint triggers and real-output lint false-positive check.
    # Every model-emitted IR (B initial + C retry attempts) is inspected.
    b_lint = [r["B_queryir"] for r in results if _is_lint_error(r["B_queryir"])]
    b_group = [r for r in results if _has_grouping_lint(r["B_queryir"])]
    c_selected_lint = [
        r for r in results if _is_lint_error(r["C_queryir_guard"])
    ]
    all_outputs: List[Dict[str, Any]] = []
    for r in results:
        b = r["B_queryir"]
        all_outputs.append(
            {
                "id": r["id"],
                "source": "B_initial",
                "status": b.get("status"),
                "blame_ids": b.get("blame_ids") or [],
                "ex_hidden": b["ex_hidden"],
            }
        )
        for att in r["C_queryir_guard"]["attempts"]:
            if att.get("attempt", 0) == 0:
                continue
            all_outputs.append(
                {
                    "id": r["id"],
                    "source": f"C_retry_{att.get('attempt')}",
                    "status": att.get("status"),
                    "blame_ids": att.get("blame_ids") or [],
                    "ex_hidden": att.get("ex_hidden"),
                }
            )
    lint_outputs = [o for o in all_outputs if _is_lint_error(o)]
    grouping_outputs = [
        o for o in all_outputs if _has_grouping_lint(o)
    ]
    lint_fp = [o for o in lint_outputs if o["ex_hidden"] == 1]
    grouping_fp = [o for o in grouping_outputs if o["ex_hidden"] == 1]
    lint_audit = {
        "definitions": {
            "lint_trigger": "model-emitted IR with oracle status='lint_error' (rank 0.60)",
            "real_output_lint_fp": "lint_error output whose post-hoc EX_hidden == 1",
            "grouping_lint": "blame id prefix redundant_dimension_with_equality_filter:",
        },
        "B_initial_lint_error_count": len(b_lint),
        "B_initial_lint_blame_code_counts": dict(
            sorted(
                collections.Counter(
                    str(b).split(":", 1)[0]
                    for rec in b_lint
                    for b in (rec.get("blame_ids") or [])
                ).items()
            )
        ),
        "B_initial_grouping_lint_count": len(b_group),
        "B_initial_grouping_lint_ex0_caught": sum(
            1 for r in b_group if r["B_queryir"]["ex_hidden"] == 0
        ),
        "B_initial_grouping_lint_ex1_fp": sum(
            1 for r in b_group if r["B_queryir"]["ex_hidden"] == 1
        ),
        "C_selected_lint_error_count": len(c_selected_lint),
        "C_selected_lint_ex1_fp": sum(
            1 for r in c_selected_lint if r["C_queryir_guard"]["ex_hidden"] == 1
        ),
        "all_model_outputs_checked": len(all_outputs),
        "all_model_output_lint_error_count": len(lint_outputs),
        "all_model_output_lint_error_by_source": dict(
            sorted(collections.Counter(o["source"] for o in lint_outputs).items())
        ),
        "all_model_output_grouping_lint_count": len(grouping_outputs),
        "all_model_output_grouping_lint_ex1_fp": len(grouping_fp),
        "all_model_output_lint_ex1_fp_count": len(lint_fp),
        "all_model_output_lint_fp_details": lint_fp,
        "real_output_lint_fp_count": len(lint_fp),
        "real_output_grouping_lint_fp_count": len(grouping_fp),
        "gold_ir_grouping_lint_fp_test_120": sum(
            1
            for r in results
            if any(
                str(b).startswith(GROUPING_LINT_PREFIX)
                for b in (
                    f.blame_id
                    for f in run_lints(
                        r["question"], r["gold_ir"], layers[r["schema"]]
                    )
                )
            )
        ),
    }

    report = {
        "experiment": "EXP-011",
        "phase": 1,
        "split": "test",
        "evaluation": {
            "test_rows": len(results),
            "schemas": sorted({r["schema"] for r in results}),
            "slices": {
                sl: sum(1 for r in results if r["slice"] == sl) for sl in SLICES
            },
            "non_lexical_rows": len(nonlex),
            "primary_db_used_for_oracle_rollback": True,
            "hidden_db_used_only_for_ex_scoring": True,
            "ex_comparison": "ordered rows if gold IR has order_by else unordered multiset; floats rounded 6dp",
            "frozen_zero_tuning": True,
            "zero_lora": True,
        },
        "started_utc": started_at,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s_total": round(elapsed, 3),
        "metadata": metadata,
        "overall": overall,
        "by_slice": by_slice,
        "non_lexical_combined": nonlex_summary,
        "mcnemar": comparisons,
        "perturbation_consistency": perturbation_consistency(results),
        "arm_c_internals": c_stats,
        "lint_audit": lint_audit,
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
    print(
        json.dumps(
            {
                "overall": {
                    a: {
                        k: overall[a][k]
                        for k in (
                            "correct",
                            "n",
                            "ex_percent",
                            "wilson_95_ci_percent",
                            "silent_error_count",
                        )
                    }
                    for a in ARMS
                },
                "non_lexical": {
                    a: {k: nonlex_summary[a][k] for k in ("correct", "n", "ex_percent")}
                    for a in ARMS
                },
                "arm_c_internals": c_stats,
                "lint_audit": lint_audit,
                "wall_s_total": round(elapsed, 3),
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
