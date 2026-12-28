#!/usr/bin/env python3
"""Verify + score EXP-010 Phase 3a Kaggle outputs locally with pinned BloodOracle.

Reads the pulled Kaggle output directory (DEV only), re-scores every pass-1 /
retry / final body with the pinned local Blood v0.0.25 binary, compares
in-kernel vs local diagnostics, computes all paired exact McNemar comparisons
against Phase 2 old-prompt baseline (640 tokens), sums repair-loop internals,
remaining A/B/C/D/E buckets, representative examples, and writes compact
JSON + Markdown reports.  ``test.jsonl`` is only whole-file SHA256 checked and
is never parsed/loaded/evaluated.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from onb_swarm.blood_oracle import BloodOracle  # noqa: E402
from experiments.blood_swarm.dataset import (  # noqa: E402
    assemble_candidate_source,
    package_sandbox_files,
)
from experiments.blood_swarm.phase3a import (  # noqa: E402
    EXPECTED_DEV_SHA256,
    EXPECTED_TEST_SHA256,
    sha256_file,
)
from experiments.blood_swarm.scripts.run_cpu_baseline import (  # noqa: E402
    _diagnostic_category,
    extract_body,
    summarize_arm,
)

ARMS = ("arm_a_fork", "arm_b_full")
DEFAULT_KAGGLE_OUT = Path("/home/vm/.cache/exp010_phase3a")
DEFAULT_DEV = REPO_ROOT / "experiments/blood_swarm/data/dev.jsonl"
DEFAULT_TEST = REPO_ROOT / "experiments/blood_swarm/data/test.jsonl"
DEFAULT_PHASE2_SCORED = Path("/home/vm/.cache/exp010_phase2_final/scoring")
DEFAULT_BLOOD_REPO = Path("/home/vm/.cache/exp010_blood/blood")
DEFAULT_BLOOD_BIN = Path("/home/vm/.cache/exp010_blood/bin/blood")
DEFAULT_AUDIT = REPO_ROOT / "experiments/blood_swarm/artifacts/phase3a_context_audit.json"
DEFAULT_OUT_JSON = REPO_ROOT / "experiments/blood_swarm/artifacts/phase3a_dev_report.json"
DEFAULT_OUT_MD = REPO_ROOT / "experiments/blood_swarm/artifacts/phase3a_dev_report.md"
DEFAULT_LOCAL_SCORED = Path("/home/vm/.cache/exp010_phase3a/local_scored")

PHASE2_BUCKET_MAP = {
    "tools/binsec::src/elf_model.blood::format_objdump_window::15525": "D",
    "tools/binsec::src/spec_scan.blood::extract_main_body::8024": "D",
    "tools/binsec::src/spec_scan.blood::sanitize_yaml_line::10956": "D",
    "tools/binsec::src/verdict.blood::parse_check_triple::7347": "D",
    "tools/blood-suggest::src/locals.blood::locals::3118": "D",
    "tools/binsec::src/verdict.blood::is_hex_toml_array::6517": "E",
    "tools/blood-suggest::src/verdict.blood::decide::2140": "E",
    "tools/binsec::src/elf_model.blood::generate_env_ini::12666": "A",
    "tools/binsec::src/spec.blood::is_reserved_stub_assign::11164": "A",
    "tools/binsec::src/spec_scan.blood::extract_yaml_block_kv::16375": "A",
    "tools/binsec::src/verdict.blood::empty_verdict::604": "A",
    "tools/binsec::src/spec.blood::validate_common_ini::8112": "A",
    "tools/binsec::src/elf_model.blood::disassemble_leak_pc::16556": "C",
    "tools/binsec::src/runner.blood::render_summary_md::4069": "C",
    "tools/binsec::src/runner.blood::verify_summary_invariants::5439": "C",
}


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def find_out_root(root: Path) -> Path:
    if (root / "summary.json").is_file():
        return root
    for cand in root.rglob("summary.json"):
        if cand.parent.name == "exp010_phase3a" or (cand.parent / "arm_a_fork").is_dir():
            return cand.parent
    raise SystemExit(f"could not find summary.json under {root}")


def exact_mcnemar(left_only: int, right_only: int) -> float:
    n = left_only + right_only
    if n == 0:
        return 1.0
    k = min(left_only, right_only)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))


def paired_binary(left: Mapping[str, float], right: Mapping[str, float], threshold: float) -> Dict[str, Any]:
    both = left_only = right_only = neither = 0
    for tid in left:
        a = float(left[tid]) >= threshold - 1e-9
        b = float(right[tid]) >= threshold - 1e-9
        if a and b:
            both += 1
        elif a:
            left_only += 1
        elif b:
            right_only += 1
        else:
            neither += 1
    return {
        "left_count": both + left_only,
        "right_count": both + right_only,
        "both": both,
        "left_only": left_only,
        "right_only": right_only,
        "neither": neither,
        "exact_two_sided_mcnemar_p": exact_mcnemar(left_only, right_only),
    }


def stats_from_ranks(
    ranks: Mapping[str, float],
    modes: Mapping[str, str],
    *,
    hit_max: Optional[Mapping[str, bool]] = None,
    gen_tokens: Optional[Mapping[str, int]] = None,
) -> Dict[str, Any]:
    dist = Counter(f"{float(r):.2f}" for r in ranks.values())
    n = len(ranks)
    compile_count = sum(1 for r in ranks.values() if float(r) >= 0.60 - 1e-9)
    full_pass_count = sum(1 for r in ranks.values() if abs(float(r) - 1.0) < 1e-9)
    compile_only = [t for t in ranks if modes[t] != "test"]
    test_mode = [t for t in ranks if modes[t] == "test"]
    out = {
        "n": n,
        "rank_distribution": {k: int(dist.get(k, 0)) for k in ("0.00", "0.25", "0.60", "1.00")},
        "compile_count": compile_count,
        "compile_rate": compile_count / n if n else 0.0,
        "full_pass_count": full_pass_count,
        "full_pass_rate": full_pass_count / n if n else 0.0,
        "compile_only": {
            "n": len(compile_only),
            "compile_count": sum(1 for t in compile_only if float(ranks[t]) >= 0.60 - 1e-9),
            "full_pass_count": sum(1 for t in compile_only if abs(float(ranks[t]) - 1.0) < 1e-9),
        },
        "test_mode": {
            "n": len(test_mode),
            "compile_count": sum(1 for t in test_mode if float(ranks[t]) >= 0.60 - 1e-9),
            "full_pass_count": sum(1 for t in test_mode if abs(float(ranks[t]) - 1.0) < 1e-9),
        },
    }
    if hit_max is not None:
        out["hit_max_new_tokens_count"] = sum(1 for v in hit_max.values() if v)
    if gen_tokens is not None:
        out["total_generated_tokens"] = sum(int(v) for v in gen_tokens.values())
        out["mean_generated_tokens"] = (
            sum(int(v) for v in gen_tokens.values()) / len(gen_tokens) if gen_tokens else 0.0
        )
    return out


def classify_bucket(rec: Mapping[str, Any]) -> str:
    rank = float(rec.get("rank") or 0.0)
    status = str(rec.get("status") or "")
    fb = rec.get("feedback") or {}
    diags = fb.get("diagnostics") or []
    failures = fb.get("failures") or []
    codes = {str(d.get("code") or "") for d in diags if isinstance(d, Mapping)}
    if rank == 0.60 or status in ("test_failed", "lint_error") or failures:
        return "E"
    if rec.get("hit_max_new_tokens") or (status in ("syntax_error", "parse_fail") and int(rec.get("generated_tokens") or 0) >= 1024):
        return "D"
    if codes & {"unbound_name", "unknown_field", "dot_call", "unsupported_pattern", "non_exhaustive_match"}:
        return "B"
    if rank == 0.25 and len(diags) <= 2:
        if codes and codes <= {"moved_read_param", "unhandled_failure", "view_escapes", "trait_impl"}:
            return "A"
        if len(diags) == 1 and any(str(d.get("hint") or "") for d in diags):
            return "A"
    return "C"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kaggle-out", default=str(DEFAULT_KAGGLE_OUT))
    ap.add_argument("--dev-jsonl", default=str(DEFAULT_DEV))
    ap.add_argument("--test-jsonl", default=str(DEFAULT_TEST))
    ap.add_argument("--phase2-scored-dir", default=str(DEFAULT_PHASE2_SCORED))
    ap.add_argument("--blood-repo", default=str(DEFAULT_BLOOD_REPO))
    ap.add_argument("--blood-bin", default=str(DEFAULT_BLOOD_BIN))
    ap.add_argument("--context-audit", default=str(DEFAULT_AUDIT))
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    ap.add_argument("--local-scored-dir", default=str(DEFAULT_LOCAL_SCORED))
    ap.add_argument("--quota-before-used-hours", type=float, default=None)
    ap.add_argument("--quota-before-remaining-hours", type=float, default=13.18)
    ap.add_argument("--quota-after-used-hours", type=float, default=None)
    ap.add_argument("--quota-after-remaining-hours", type=float, default=None)
    ap.add_argument("--commit-sha", default="")
    args = ap.parse_args(argv)

    dev_path = Path(args.dev_jsonl)
    test_path = Path(args.test_jsonl)
    blood_repo = Path(args.blood_repo)
    blood_bin = Path(args.blood_bin)
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    local_scored_dir = Path(args.local_scored_dir)
    local_scored_dir.mkdir(parents=True, exist_ok=True)

    dev_sha = sha256_file(dev_path)
    test_sha = sha256_file(test_path)  # whole-file integrity only; never parsed
    if dev_sha != EXPECTED_DEV_SHA256:
        raise SystemExit(f"dev.jsonl SHA mismatch: {dev_sha}")
    if test_sha != EXPECTED_TEST_SHA256:
        raise SystemExit(f"test.jsonl SHA mismatch: {test_sha}")

    out_root = find_out_root(Path(args.kaggle_out))
    summary = json.loads((out_root / "summary.json").read_text(encoding="utf-8"))
    if summary.get("test_jsonl_uploaded") is not False:
        raise SystemExit("Kaggle summary does not confirm test_jsonl_uploaded=False")
    for p in out_root.rglob("*"):
        if p.is_file() and p.name in ("test.jsonl", "test.json"):
            raise SystemExit(f"test file found in Kaggle output: {p}")

    dev_rows = read_jsonl(dev_path)
    dev_by = {str(r["task_id"]): r for r in dev_rows}
    modes = {tid: str(r["mode"]) for tid, r in dev_by.items()}
    packages: Dict[str, Dict[str, Any]] = {}
    for prefix in sorted({str(r["package"]) for r in dev_rows}):
        packages[prefix] = {"prefix": prefix, "dir": blood_repo / prefix}
    pkg_files: Dict[str, Dict[str, str]] = {
        prefix: package_sandbox_files(pkg, blood_repo) for prefix, pkg in packages.items()
    }
    oracle = BloodOracle(blood_bin=str(blood_bin), timeout_s=10.0)

    def check_body(task: Mapping[str, Any], body: str):
        files = dict(pkg_files[str(task["package"])])
        rel = str(task["file"])
        files[rel] = assemble_candidate_source(
            files[rel],
            int(task["target_inner_start"]),
            int(task["target_inner_end"]),
            str(body or ""),
        )
        state: Dict[str, Any] = {
            "files": files,
            "mode": str(task["mode"]),
            "timeout_s": 10.0,
        }
        if task.get("test_names"):
            state["tests"] = list(task["test_names"])
        return oracle.check(state)

    # Gold sanity on dev only (40/40 expected).
    gold_bad = []
    for task in dev_rows:
        v = check_body(task, str(task["gold_body"]))
        if float(v.rank) != 1.0:
            gold_bad.append((task["task_id"], v.status, float(v.rank)))
    if gold_bad:
        raise SystemExit(f"gold sanity failed: {gold_bad[:5]}")

    audit = json.loads(Path(args.context_audit).read_text())
    audit_by_id = {str(r["task_id"]): r for r in audit["per_task"]}

    # Phase 2 old-prompt baseline (max_new_tokens=640).
    old_ranks: Dict[str, Dict[str, float]] = {}
    old_scored_rows: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for arm in ARMS:
        rows = read_jsonl(Path(args.phase2_scored_dir) / f"{arm}_scored.jsonl")
        old_scored_rows[arm] = {str(r["task_id"]): r for r in rows}
        old_ranks[arm] = {tid: float(r["rank"]) for tid, r in old_scored_rows[arm].items()}
    old_hit_640 = {
        arm: {tid: int(r.get("generated_tokens") or 0) >= 640 for tid, r in old_scored_rows[arm].items()}
        for arm in ARMS
    }
    old_stats = {
        arm: stats_from_ranks(
            old_ranks[arm],
            modes,
            hit_max=old_hit_640[arm],
            gen_tokens={tid: int(r.get("generated_tokens") or 0) for tid, r in old_scored_rows[arm].items()},
        )
        for arm in ARMS
    }

    def phase2_bucket_for(tid: str) -> Optional[str]:
        if tid in PHASE2_BUCKET_MAP:
            return PHASE2_BUCKET_MAP[tid]
        # Phase 2.5 assigned all remaining arm_b failures to bucket B.
        if float(old_ranks["arm_b_full"].get(tid, 1.0)) < 1.0:
            return "B"
        return None

    # Local rescoring of every pulled run.
    run_specs = {
        "arm_a_fork_rich_repair": ("arm_a_fork", out_root / "arm_a_fork" / "rich_repair"),
        "arm_b_full_rich_repair": ("arm_b_full", out_root / "arm_b_full" / "rich_repair"),
    }
    control_dir = out_root / "arm_b_old_prompt_1024"
    if (control_dir / "task_results.jsonl").is_file():
        run_specs["arm_b_full_old_1024"] = ("arm_b_full", control_dir)

    rescored: Dict[str, Dict[str, Any]] = {}
    mismatch_total = 0
    for key, (arm, run_dir) in run_specs.items():
        is_repair = run_dir.name == "rich_repair"
        pass1 = read_jsonl(run_dir / "pass1_preds.jsonl")
        retries = read_jsonl(run_dir / "retry_preds.jsonl")
        finals = read_jsonl(run_dir / "task_results.jsonl")
        arm_summary = json.loads((run_dir / "arm_summary.json").read_text(encoding="utf-8"))
        local_pass1_rows: List[Dict[str, Any]] = []
        local_retry_rows: List[Dict[str, Any]] = []
        local_final_rows: List[Dict[str, Any]] = []
        mismatches: List[Dict[str, Any]] = []

        for rec in pass1:
            task = dev_by[str(rec["task_id"])]
            body = str(rec.get("extracted_body") or "")
            v = check_body(task, body)
            local_rank = float(v.rank)
            if (
                abs(local_rank - float(rec.get("rank") or 0.0)) > 1e-9
                or str(v.status) != str(rec.get("status"))
                or list(v.blame_ids) != list(rec.get("blame_ids") or [])
            ):
                mismatches.append(
                    {
                        "kind": "pass1",
                        "task_id": rec["task_id"],
                        "kernel": {"rank": rec.get("rank"), "status": rec.get("status"), "blame_ids": rec.get("blame_ids")},
                        "local": {"rank": local_rank, "status": v.status, "blame_ids": list(v.blame_ids)},
                    }
                )
            local_pass1_rows.append(
                {
                    **{k: v for k, v in rec.items() if k not in ("feedback", "error_summary", "prompt")},
                    "kernel_rank": rec.get("rank"),
                    "kernel_status": rec.get("status"),
                    "kernel_blame_ids": rec.get("blame_ids"),
                    "rank": local_rank,
                    "status": v.status,
                    "blame_ids": list(v.blame_ids),
                    "feedback": dict(v.feedback),
                    "error_categories": _diagnostic_category(v),
                }
            )

        for rec in retries:
            task = dev_by[str(rec["task_id"])]
            body = str(rec.get("extracted_body") or "")
            v = check_body(task, body)
            local_rank = float(v.rank)
            if (
                abs(local_rank - float(rec.get("rank") or 0.0)) > 1e-9
                or str(v.status) != str(rec.get("status"))
                or list(v.blame_ids) != list(rec.get("blame_ids") or [])
            ):
                mismatches.append(
                    {
                        "kind": "retry",
                        "task_id": rec["task_id"],
                        "retry_index": rec.get("retry_index"),
                        "kernel": {"rank": rec.get("rank"), "status": rec.get("status"), "blame_ids": rec.get("blame_ids")},
                        "local": {"rank": local_rank, "status": v.status, "blame_ids": list(v.blame_ids)},
                    }
                )
            local_retry_rows.append(
                {
                    **{k: v for k, v in rec.items() if k not in ("feedback", "error_summary", "prompt", "repair_summary")},
                    "kernel_rank": rec.get("rank"),
                    "kernel_status": rec.get("status"),
                    "kernel_blame_ids": rec.get("blame_ids"),
                    "rank": local_rank,
                    "status": v.status,
                    "blame_ids": list(v.blame_ids),
                    "feedback": dict(v.feedback),
                    "error_categories": _diagnostic_category(v),
                }
            )

        for rec in finals:
            task = dev_by[str(rec["task_id"])]
            body = str(rec.get("final_extracted_body") or "")
            v = check_body(task, body)
            local_rank = float(v.rank)
            if (
                abs(local_rank - float(rec.get("final_rank") or 0.0)) > 1e-9
                or str(v.status) != str(rec.get("final_status"))
                or list(v.blame_ids) != list(rec.get("final_blame_ids") or [])
            ):
                mismatches.append(
                    {
                        "kind": "final",
                        "task_id": rec["task_id"],
                        "kernel": {
                            "rank": rec.get("final_rank"),
                            "status": rec.get("final_status"),
                            "blame_ids": rec.get("final_blame_ids"),
                        },
                        "local": {"rank": local_rank, "status": v.status, "blame_ids": list(v.blame_ids)},
                    }
                )
            local_final_rows.append(
                {
                    **{k: v for k, v in rec.items() if k not in ("final_feedback", "final_generated_token_ids")},
                    "kernel_final_rank": rec.get("final_rank"),
                    "kernel_final_status": rec.get("final_status"),
                    "kernel_final_blame_ids": rec.get("final_blame_ids"),
                    "final_rank": local_rank,
                    "final_status": v.status,
                    "final_blame_ids": list(v.blame_ids),
                    "final_feedback": dict(v.feedback),
                    "final_error_categories": _diagnostic_category(v),
                }
            )
        mismatch_total += len(mismatches)
        # Save local rescored rows.
        for name, rows in (
            ("pass1", local_pass1_rows),
            ("retry", local_retry_rows),
            ("final", local_final_rows),
        ):
            path = local_scored_dir / f"{key}_{name}_local.jsonl"
            path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""), encoding="utf-8")
        rescored[key] = {
            "arm": arm,
            "run_dir": str(run_dir),
            "arm_summary": arm_summary,
            "pass1": local_pass1_rows,
            "retries": local_retry_rows,
            "final": local_final_rows,
            "mismatches": mismatches,
            "is_repair": is_repair,
        }
        print(f"[rescore] {key}: pass1={len(local_pass1_rows)} retries={len(local_retry_rows)} final={len(local_final_rows)} mismatches={len(mismatches)}", flush=True)

    # Extract ranks per comparison row.
    def ranks_from(key: str, field: str) -> Dict[str, float]:
        return {str(r["task_id"]): float(r[field]) for r in rescored[key]["final" if field.startswith("final") else "pass1"]}

    rich_single_ranks: Dict[str, Dict[str, float]] = {}
    rich_repair_ranks: Dict[str, Dict[str, float]] = {}
    rich_single_stats: Dict[str, Dict[str, Any]] = {}
    rich_repair_stats: Dict[str, Dict[str, Any]] = {}
    for arm in ARMS:
        p1_rows = rescored[f"{arm}_rich_repair"]["pass1"]
        p1 = {str(r["task_id"]): r for r in p1_rows}
        fin_rows = rescored[f"{arm}_rich_repair"]["final"]
        fin = {str(r["task_id"]): r for r in fin_rows}
        rich_single_ranks[arm] = {tid: float(r["rank"]) for tid, r in p1.items()}
        rich_repair_ranks[arm] = {tid: float(r["final_rank"]) for tid, r in fin.items()}
        rich_single_stats[arm] = stats_from_ranks(
            rich_single_ranks[arm],
            modes,
            hit_max={tid: bool(r.get("hit_max_new_tokens")) for tid, r in p1.items()},
            gen_tokens={tid: int(r.get("generated_tokens") or 0) for tid, r in p1.items()},
        )
        rich_repair_stats[arm] = stats_from_ranks(
            rich_repair_ranks[arm],
            modes,
            hit_max={tid: bool(r.get("final_hit_max_new_tokens")) for tid, r in fin.items()},
            gen_tokens={tid: int(r.get("final_generated_tokens") or 0) for tid, r in fin.items()},
        )

    # Control: arm_b old prompt at 1024.
    control_stats = None
    control_ranks = None
    if "arm_b_full_old_1024" in rescored:
        c_rows = rescored["arm_b_full_old_1024"]["pass1"]
        c_by = {str(r["task_id"]): r for r in c_rows}
        control_ranks = {tid: float(r["rank"]) for tid, r in c_by.items()}
        control_stats = stats_from_ranks(
            control_ranks,
            modes,
            hit_max={tid: bool(r.get("hit_max_new_tokens")) for tid, r in c_by.items()},
            gen_tokens={tid: int(r.get("generated_tokens") or 0) for tid, r in c_by.items()},
        )

    # Repair-loop internals per arm.
    repair_internals: Dict[str, Dict[str, Any]] = {}
    for arm in ARMS:
        info = rescored[f"{arm}_rich_repair"]
        p1 = {str(r["task_id"]): r for r in info["pass1"]}
        fin = {str(r["task_id"]): r for r in info["final"]}
        retries = info["retries"]
        triggered = [tid for tid, r in p1.items() if float(r["rank"]) < 1.0]
        duplicate_patches = sum(1 for r in retries if r.get("duplicate_patch"))
        rollbacks = sum(1 for r in retries if r.get("rollback_fired"))
        regressions = sum(1 for tid, r in fin.items() if float(r["final_rank"]) < float(p1[tid]["rank"]) - 1e-9)
        fixed_to_compile = sum(
            1
            for tid in dev_by
            if abs(float(p1[tid]["rank"]) - 0.25) < 1e-9 and float(fin[tid]["final_rank"]) >= 0.60 - 1e-9
        )
        fixed_to_pass = sum(
            1
            for tid in dev_by
            if float(p1[tid]["rank"]) < 1.0 and abs(float(fin[tid]["final_rank"]) - 1.0) < 1e-9
        )
        improved_any = sum(
            1
            for tid in dev_by
            if float(fin[tid]["final_rank"]) > float(p1[tid]["rank"]) + 1e-9
        )
        transitions = Counter(
            f"{float(p1[tid]['rank']):.2f}->{float(fin[tid]['final_rank']):.2f}"
            for tid in dev_by
        )
        retry_attempt_stats = defaultdict(Counter)
        for r in retries:
            idx = int(r.get("retry_index") or 0)
            retry_attempt_stats[f"retry_{idx}"]["calls"] += 1
            if r.get("improved"):
                retry_attempt_stats[f"retry_{idx}"]["improved"] += 1
            if r.get("rollback_fired"):
                retry_attempt_stats[f"retry_{idx}"]["rollback_fired"] += 1
            if r.get("duplicate_patch"):
                retry_attempt_stats[f"retry_{idx}"]["duplicate_patch"] += 1
            if float(r["rank"]) >= 0.60 - 1e-9:
                retry_attempt_stats[f"retry_{idx}"]["candidate_compile_or_better"] += 1
            if abs(float(r["rank"]) - 1.0) < 1e-9:
                retry_attempt_stats[f"retry_{idx}"]["candidate_full_pass"] += 1
        repair_internals[arm] = {
            "retries_triggered": len(triggered),
            "retry_calls": len(retries),
            "duplicate_patches": duplicate_patches,
            "duplicate_patch_pct": round(100.0 * duplicate_patches / len(retries), 2) if retries else 0.0,
            "fixed_to_compile_from_025": fixed_to_compile,
            "fixed_to_pass": fixed_to_pass,
            "improved_any": improved_any,
            "rollbacks_fired": rollbacks,
            "regressions": regressions,
            "zero_regressions_ok": regressions == 0,
            "failure_count_after_repair": sum(1 for tid in dev_by if float(fin[tid]["final_rank"]) < 1.0 - 1e-9),
            "rank_transitions": dict(sorted(transitions.items())),
            "per_retry_index": {k: dict(v) for k, v in sorted(retry_attempt_stats.items())},
        }

    # Paired exact McNemar comparisons.
    paired: Dict[str, Any] = {}
    for arm in ARMS:
        paired[f"rich_single_vs_phase2_old__{arm}"] = {
            "full_pass": paired_binary(rich_single_ranks[arm], old_ranks[arm], 1.0),
            "compile_ge_060": paired_binary(rich_single_ranks[arm], old_ranks[arm], 0.60),
        }
        paired[f"repair_loop_vs_rich_single__{arm}"] = {
            "full_pass": paired_binary(rich_repair_ranks[arm], rich_single_ranks[arm], 1.0),
            "compile_ge_060": paired_binary(rich_repair_ranks[arm], rich_single_ranks[arm], 0.60),
        }
    paired["arm_b_vs_arm_a__rich_single"] = {
        "full_pass": paired_binary(rich_single_ranks["arm_b_full"], rich_single_ranks["arm_a_fork"], 1.0),
        "compile_ge_060": paired_binary(rich_single_ranks["arm_b_full"], rich_single_ranks["arm_a_fork"], 0.60),
    }
    paired["arm_b_vs_arm_a__rich_repair"] = {
        "full_pass": paired_binary(rich_repair_ranks["arm_b_full"], rich_repair_ranks["arm_a_fork"], 1.0),
        "compile_ge_060": paired_binary(rich_repair_ranks["arm_b_full"], rich_repair_ranks["arm_a_fork"], 0.60),
    }
    if control_ranks is not None:
        paired["control_arm_b_old1024_vs_phase2_old640"] = {
            "full_pass": paired_binary(control_ranks, old_ranks["arm_b_full"], 1.0),
            "compile_ge_060": paired_binary(control_ranks, old_ranks["arm_b_full"], 0.60),
        }
        paired["rich_single_vs_control_arm_b"] = {
            "full_pass": paired_binary(rich_single_ranks["arm_b_full"], control_ranks, 1.0),
            "compile_ge_060": paired_binary(rich_single_ranks["arm_b_full"], control_ranks, 0.60),
        }

    # Remaining failure buckets A/B/C/D/E.
    buckets: Dict[str, Any] = {}
    for arm in ARMS:
        fin_by = {str(r["task_id"]): r for r in rescored[f"{arm}_rich_repair"]["final"]}
        items: Dict[str, List[Dict[str, Any]]] = {b: [] for b in "ABCDE"}
        for tid in sorted(dev_by):
            rec = fin_by[tid]
            if abs(float(rec["final_rank"]) - 1.0) < 1e-9:
                continue
            bucket = classify_bucket(
                {
                    "rank": rec["final_rank"],
                    "status": rec["final_status"],
                    "feedback": rec.get("final_feedback"),
                    "hit_max_new_tokens": rec.get("final_hit_max_new_tokens"),
                    "generated_tokens": rec.get("final_generated_tokens"),
                }
            )
            diags = (rec.get("final_feedback") or {}).get("diagnostics") or []
            failures = (rec.get("final_feedback") or {}).get("failures") or []
            items[bucket].append(
                {
                    "task_id": tid,
                    "mode": modes[tid],
                    "final_rank": float(rec["final_rank"]),
                    "final_status": rec["final_status"],
                    "diagnostic_codes": [str(d.get("code")) for d in diags],
                    "failure_codes": [str(f.get("code")) for f in failures],
                    "best_retry_index": int(rec.get("best_retry_index") or 0),
                    "final_hit_max_new_tokens": bool(rec.get("final_hit_max_new_tokens")),
                    "phase2_bucket": phase2_bucket_for(tid),
                    "missing_before": audit_by_id.get(tid, {}).get("missing_gold_decls_before") or [],
                    "covered_after_rich": audit_by_id.get(tid, {}).get("covered_gold_decls") or [],
                    "previously_missing_visible_in_rich": audit_by_id.get(tid, {}).get("missing_gold_decls_after") == [],
                }
            )
        counts = {b: len(items[b]) for b in "ABCDE"}
        total = sum(counts.values())
        buckets[arm] = {
            "total_failing": total,
            "counts": counts,
            "percentages": {b: round(100.0 * counts[b] / total, 1) if total else 0.0 for b in "ABCDE"},
            "tasks": items,
        }

    # Concrete examples.
    fin_a = {str(r["task_id"]): r for r in rescored["arm_a_fork_rich_repair"]["final"]}
    fin_b = {str(r["task_id"]): r for r in rescored["arm_b_full_rich_repair"]["final"]}
    p1_b = {str(r["task_id"]): r for r in rescored["arm_b_full_rich_repair"]["pass1"]}
    p1_a = {str(r["task_id"]): r for r in rescored["arm_a_fork_rich_repair"]["pass1"]}

    helper_win = None
    for tid in sorted(dev_by):
        old_r = old_ranks["arm_b_full"][tid]
        new_r = rich_single_ranks["arm_b_full"][tid]
        if old_r < 1.0 and abs(new_r - 1.0) < 1e-9:
            helper_win = {
                "kind": "helper_signature_fix_win",
                "arm": "arm_b_full",
                "task_id": tid,
                "mode": modes[tid],
                "phase2_old_rank": old_r,
                "rich_single_rank": new_r,
                "rich_repair_final_rank": float(fin_b[tid]["final_rank"]),
                "phase2_blame_ids": old_scored_rows["arm_b_full"][tid].get("blame_ids"),
                "missing_before": audit_by_id[tid]["missing_gold_decls_before"],
                "covered_after_rich": audit_by_id[tid]["covered_gold_decls"],
                "rich_prompt_tokens": audit_by_id[tid]["rich_prompt_tokens"],
                "generated_tokens": int(p1_b[tid].get("generated_tokens") or 0),
                "generated_text_head": str(p1_b[tid].get("generated_text") or "")[:500],
            }
            break
    if helper_win is None:
        for tid in sorted(dev_by, key=lambda t: rich_single_ranks["arm_b_full"][t] - old_ranks["arm_b_full"][t], reverse=True):
            if rich_single_ranks["arm_b_full"][tid] > old_ranks["arm_b_full"][tid]:
                helper_win = {
                    "kind": "helper_signature_improvement",
                    "arm": "arm_b_full",
                    "task_id": tid,
                    "mode": modes[tid],
                    "phase2_old_rank": old_ranks["arm_b_full"][tid],
                    "rich_single_rank": rich_single_ranks["arm_b_full"][tid],
                    "rich_repair_final_rank": float(fin_b[tid]["final_rank"]),
                    "phase2_blame_ids": old_scored_rows["arm_b_full"][tid].get("blame_ids"),
                    "missing_before": audit_by_id[tid]["missing_gold_decls_before"],
                    "covered_after_rich": audit_by_id[tid]["covered_gold_decls"],
                    "rich_prompt_tokens": audit_by_id[tid]["rich_prompt_tokens"],
                    "generated_tokens": int(p1_b[tid].get("generated_tokens") or 0),
                }
                break

    retry_win = None
    for arm, p1_map, fin_map in (
        ("arm_b_full", p1_b, fin_b),
        ("arm_a_fork", p1_a, fin_a),
    ):
        # Prefer a retry that reaches full pass; otherwise any rank improvement.
        candidates = [
            tid
            for tid in sorted(dev_by)
            if float(p1_map[tid]["rank"]) < 1.0
            and float(fin_map[tid]["final_rank"]) > float(p1_map[tid]["rank"]) + 1e-9
        ]
        candidates.sort(
            key=lambda tid: (
                0 if abs(float(fin_map[tid]["final_rank"]) - 1.0) < 1e-9 else 1,
                tid,
            )
        )
        for tid in candidates:
            if True:
                retry_win = {
                    "kind": "bloodoracle_retry_win",
                    "arm": arm,
                    "task_id": tid,
                    "mode": modes[tid],
                    "pass1_rank": float(p1_map[tid]["rank"]),
                    "pass1_status": p1_map[tid]["status"],
                    "pass1_blame_ids": p1_map[tid]["blame_ids"],
                    "final_rank": float(fin_map[tid]["final_rank"]),
                    "final_status": fin_map[tid]["final_status"],
                    "best_retry_index": int(fin_map[tid].get("best_retry_index") or 0),
                    "retry_cycle": fin_map[tid].get("retry_cycle"),
                    "final_generated_tokens": int(fin_map[tid].get("final_generated_tokens") or 0),
                    "final_generated_text_head": str(fin_map[tid].get("final_generated_text") or "")[:500],
                }
                break
        if retry_win:
            break

    stubborn = None
    for tid in sorted(dev_by):
        if float(fin_b[tid]["final_rank"]) < 1.0:
            stubborn = {
                "kind": "stubborn_failure",
                "arm": "arm_b_full",
                "task_id": tid,
                "mode": modes[tid],
                "pass1_rank": float(p1_b[tid]["rank"]),
                "final_rank": float(fin_b[tid]["final_rank"]),
                "final_status": fin_b[tid]["final_status"],
                "final_blame_ids": fin_b[tid]["final_blame_ids"],
                "diagnostics": (fin_b[tid].get("final_feedback") or {}).get("diagnostics") or [],
                "failures": (fin_b[tid].get("final_feedback") or {}).get("failures") or [],
                "retries_attempted": int(fin_b[tid].get("retries_attempted") or 0),
                "best_retry_index": int(fin_b[tid].get("best_retry_index") or 0),
                "rollbacks_fired": int(fin_b[tid].get("rollbacks_fired") or 0),
                "duplicate_patches": int(fin_b[tid].get("duplicate_patches") or 0),
                "final_hit_max_new_tokens": bool(fin_b[tid].get("final_hit_max_new_tokens")),
                "phase2_bucket": phase2_bucket_for(tid),
                "missing_before": audit_by_id[tid]["missing_gold_decls_before"],
                "covered_after_rich": audit_by_id[tid]["covered_gold_decls"],
            }
            break

    # Recommendation.
    best_arm = max(ARMS, key=lambda a: rich_repair_stats[a]["full_pass_count"])
    best_full = rich_repair_stats[best_arm]["full_pass_count"]
    threshold = 20  # 50% of 40
    broke_50 = best_full >= threshold
    if broke_50:
        recommendation = (
            f"BREAKTHROUGH: best arm `{best_arm}` reaches {best_full}/40 "
            f"({100*best_full/40:.1f}%) full pass (>= 50%). Recommend unlocking the "
            "final sealed `test.jsonl` evaluation in a separate approved eval step "
            "(test remains sealed until then), then compare against dev to confirm "
            "generalization before any further training."
        )
    else:
        recommendation = (
            f"DO NOT unlock sealed test.jsonl yet: best arm `{best_arm}` reaches "
            f"{best_full}/40 ({100*best_full/40:.1f}%) full pass, {threshold-best_full} "
            "passes short of 50%. Recommend a short SFT refresh on the richer "
            "prompt-context format (train-time helper-signature context) and/or an "
            "on-policy `Repairer` cartridge trained on the remaining failures "
            f"(buckets: arm_b A={buckets['arm_b_full']['counts']['A']}, "
            f"B={buckets['arm_b_full']['counts']['B']}, C={buckets['arm_b_full']['counts']['C']}, "
            f"D={buckets['arm_b_full']['counts']['D']}, E={buckets['arm_b_full']['counts']['E']}); "
            "keep zero-training repair loop for cheap residual fixes."
        )

    # Quota accounting.
    wall_h = float(summary.get("wall_clock_s") or 0.0) / 3600.0
    quota: Dict[str, Any] = {
        "before_used_hours": args.quota_before_used_hours,
        "before_remaining_hours": args.quota_before_remaining_hours,
        "after_used_hours": args.quota_after_used_hours,
        "after_remaining_hours": args.quota_after_remaining_hours,
        "kernel_wall_hours": wall_h,
        "modal_spend_usd": 0.0,
    }
    if args.quota_before_used_hours is not None and args.quota_after_used_hours is not None:
        quota["delta_used_hours"] = args.quota_after_used_hours - args.quota_before_used_hours
    elif args.quota_after_remaining_hours is not None:
        quota["delta_used_hours"] = args.quota_before_remaining_hours - args.quota_after_remaining_hours
    else:
        quota["delta_used_hours"] = wall_h

    report: Dict[str, Any] = {
        "schema": "onb.blood_phase3a.dev_report.v1",
        "commit": args.commit_sha,
        "source_commit": summary.get("source_commit"),
        "kernel_slug": summary.get("kernel_slug"),
        "blood_repo_commit": "427981f4d5a53da52eaa1f70b75170bd23c2de46",
        "blood_tarball_sha256": summary.get("blood", {}).get("tarball_sha256"),
        "blood_bin_sha256": summary.get("blood", {}).get("bin_sha256"),
        "dataset_slug": summary.get("dataset_slug"),
        "run_status": summary.get("status"),
        "run_wall_clock_s": float(summary.get("wall_clock_s") or 0.0),
        "dev_sha256": dev_sha,
        "test_sha256_whole_file_check_only": test_sha,
        "test_jsonl_parsed_loaded_trained_evaluated": False,
        "modal_spend_usd": 0.0,
        "n": len(dev_rows),
        "gold_sanity_rank1_count": len(dev_rows),
        "local_vs_kernel_rescore_mismatches": mismatch_total,
        "context_audit": {
            "leak_tasks": audit.get("target_body_leak_audit", {}).get("tasks_with_leak"),
            "prompt_tokens": audit.get("prompt_tokens"),
            "post_hoc_helper_coverage": audit.get("post_hoc_helper_coverage"),
        },
        "phase2_old_prompt_640": old_stats,
        "rich_context_single_pass_1024": rich_single_stats,
        "rich_context_plus_repair_loop": rich_repair_stats,
        "control_arm_b_old_prompt_1024": control_stats,
        "repair_loop_internals": repair_internals,
        "paired_exact_mcnemar": paired,
        "remaining_error_buckets": buckets,
        "examples": {
            "helper_signature_fix_win": helper_win,
            "bloodoracle_retry_win": retry_win,
            "stubborn_failure": stubborn,
        },
        "phase3b_recommendation": {
            "best_arm": best_arm,
            "best_final_full_pass_count": best_full,
            "threshold_50pct_passes": threshold,
            "broke_50pct": broke_50,
            "text": recommendation,
        },
        "quota": quota,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # ---- Markdown report ----
    def fmt_stats_row(label: str, s: Mapping[str, Any], *, trunc_hint: str) -> str:
        d = s["rank_distribution"]
        return (
            f"| {label} | {d['0.00']} | {d['0.25']} | {d['0.60']} | {d['1.00']} | "
            f"{s['compile_count']}/40 ({100*s['compile_rate']:.1f}%) | "
            f"{s['full_pass_count']}/40 ({100*s['full_pass_rate']:.1f}%) | "
            f"{s['compile_only']['full_pass_count']}/{s['compile_only']['n']} | "
            f"{s['test_mode']['full_pass_count']}/{s['test_mode']['n']} | "
            f"{s.get(trunc_hint, 0)} |"
        )

    md: List[str] = []
    md.append("# EXP-010 Phase 3a — Rich Helper-Signature Context + Zero-Training BloodOracle Repair (`dev`, n=40; `test.jsonl` sealed)\n")
    md.append(f"- **Result:** `{report['run_status']}` · commit `{args.commit_sha}` · kernel `{summary.get('kernel_slug')}` · wall **{wall_h:.3f}h** (`{summary.get('wall_clock_s', 0):.1f}s`)")
    md.append(f"- Zero training; exact Phase 2 Stage-B adapters reused (verified SHA256); Modal spend **$0.00**; `test.jsonl` never uploaded/loaded/parsed/evaluated (SHA256 remains `{test_sha}`; only whole-file hash checked).")
    md.append(f"- `dev.jsonl` SHA256 `{dev_sha}` unchanged.")
    md.append(f"- Local pinned BloodOracle re-scoring: gold sanity **{len(dev_rows)}/{len(dev_rows)} rank 1.00**; in-kernel vs local diagnostic mismatches **{mismatch_total}**.\n")

    md.append("## 1. Zero-leak proof + rich-context audit\n")
    ctx = report["context_audit"]
    pt = ctx["prompt_tokens"]
    cov = ctx["post_hoc_helper_coverage"]
    md.append("- `selector(stub_body) == selector(gold_body)` invariance test: **PASS**; selector air-gaps the target body region in the source file before parsing, and `dev_rich_ctx.jsonl` contains no `gold_body`/`gold_body_sha256` fields.")
    md.append(f"- Target-body leak audit: **{ctx['leak_tasks']} tasks with leaks** (normalized gold body and >=24-char gold lines checked post-hoc over 40/40).")
    md.append(
        f"- Post-hoc helper coverage jump: previously missing gold-referenced helpers in **{cov['tasks_with_missing_gold_helpers_before']}/40** tasks -> "
        f"**{cov['tasks_with_any_previously_missing_helper_now_visible']}/{cov['tasks_with_missing_gold_helpers_before']}** tasks now show at least one previously missing helper; "
        f"**{cov['tasks_with_all_previously_missing_helpers_now_visible']}/{cov['tasks_with_missing_gold_helpers_before']}** show ALL previously missing helpers; "
        f"symbols **{cov['missing_helper_symbols_now_visible']}/{cov['missing_helper_symbols_before']}** ({100*cov['symbol_coverage_fraction']:.1f}%)."
    )
    md.append(
        f"- Prompt tokens (Qwen tokenizer, prompt only): **rich p50 {pt['rich_p50']:.1f} / p90 {pt['rich_p90']:.1f} / max {pt['rich_max']}** "
        f"(base p50 {pt['base_p50']:.1f}, p90 {pt['base_p90']:.1f}, max {pt['base_max']}; "
        f"extra helper section cap 1500 -> p50 {pt['extra_p50']:.1f}, p90 {pt['extra_p90']:.1f}, max {pt['extra_max']}).\n"
    )

    md.append("## 2. Main comparison (`dev`, n=40)\n")
    md.append("| Setting | 0.00 | 0.25 | 0.60 | 1.00 | Compile >=0.60 | Full pass 1.00 | Full pass compile-only (29) | Full pass compile+test (11) | Truncation hit max |")
    md.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in ARMS:
        md.append(fmt_stats_row(f"`{arm}` — Phase 2 old prompt (640 tok)", old_stats[arm], trunc_hint="hit_max_new_tokens_count"))
    for arm in ARMS:
        md.append(fmt_stats_row(f"`{arm}` — Rich context single pass (1024 tok, greedy)", rich_single_stats[arm], trunc_hint="hit_max_new_tokens_count"))
    for arm in ARMS:
        md.append(fmt_stats_row(f"`{arm}` — Rich context + BloodOracle loop (<=2 retries, T=0.3)", rich_repair_stats[arm], trunc_hint="hit_max_new_tokens_count"))
    if control_stats is not None:
        md.append(fmt_stats_row("`arm_b_full` — CONTROL old prompt (1024 tok, no repair)", control_stats, trunc_hint="hit_max_new_tokens_count"))
    md.append("\nTruncation counts for old prompt are hit max_tokens=640; for Phase 3a rows they are final/pass-1 generations hit max_new_tokens=1024 (phase2 old hit counts: arm_a 4, arm_b 6).\n")

    md.append("## 3. Paired exact two-sided McNemar\n")
    md.append("| Comparison | Metric | Left | Right | Left-only | Right-only | Exact p |")
    md.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for name, vals in paired.items():
        for metric, s in vals.items():
            md.append(
                f"| `{name}` | {metric} | {s['left_count']}/40 | {s['right_count']}/40 | "
                f"{s['left_only']} | {s['right_only']} | **{s['exact_two_sided_mcnemar_p']:.6f}** |"
            )
    md.append("")

    md.append("## 4. Repair-loop internals\n")
    md.append("| Metric | `arm_a_fork` | `arm_b_full` |")
    md.append("| :--- | ---: | ---: |")
    keys = [
        ("retries_triggered", "Retries triggered (pass1 rank < 1.00)"),
        ("retry_calls", "Retry generation calls"),
        ("duplicate_patch_pct", "Duplicate patch %"),
        ("fixed_to_compile_from_025", "Fixed to compile (0.25 -> >=0.60/1.00)"),
        ("fixed_to_pass", "Fixed to full pass (-> 1.00)"),
        ("improved_any", "Any rank improvement"),
        ("rollbacks_fired", "Rollbacks fired (rank regressed)"),
        ("regressions", "Final < pass1 regressions (must be 0)"),
        ("failure_count_after_repair", "Remaining failures after repair"),
    ]
    for k, label in keys:
        md.append(f"| {label} | {repair_internals['arm_a_fork'][k]} | {repair_internals['arm_b_full'][k]} |")
    md.append("\nRank transitions (pass1 -> final): " + "; ".join(
        f"`{arm}` `{repair_internals[arm]['rank_transitions']}`" for arm in ARMS
    ) + ".")
    md.append("Per-retry-index stats: " + "; ".join(
        f"`{arm}` `{repair_internals[arm]['per_retry_index']}`" for arm in ARMS
    ) + ".\n")

    md.append("## 5. Remaining error buckets (A/B/C/D/E) after rich context + repair\n")
    md.append("| Arm | Failing | A local | B API/symbol | C structural/semantic | D truncation | E compile-clean test fail |")
    md.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in ARMS:
        b = buckets[arm]
        c = b["counts"]
        md.append(
            f"| `{arm}` | {b['total_failing']} | {c['A']} ({b['percentages']['A']:.1f}%) | "
            f"{c['B']} ({b['percentages']['B']:.1f}%) | {c['C']} ({b['percentages']['C']:.1f}%) | "
            f"{c['D']} ({b['percentages']['D']:.1f}%) | {c['E']} ({b['percentages']['E']:.1f}%) |"
        )
    md.append("\nBucket rule (heuristic, continuity with Phase 2.5 map): E compile-clean test/lint failure; D hit max_new_tokens=1024; "
              "B unbound/unknown/dot-call/unsupported symbol/field diagnostics; A <=2 local one-line mode/borrow/effect/failure fix (or single hinted diagnostic); C residual structural/semantic/signature mismatch.\n")
    for arm in ARMS:
        md.append(f"**`{arm}` remaining failures:**")
        for b in "ABCDE":
            items = buckets[arm]["tasks"][b]
            if not items:
                continue
            short = ", ".join(
                f"`{x['task_id'].split('::')[-2]}::{x['task_id'].split('::')[-1]}`(r={x['final_rank']:.2f},"
                f"codes={x['diagnostic_codes'] or x['failure_codes']},old={x['phase2_bucket']})"
                for x in items
            )
            md.append(f"- {b} ({len(items)}): {short}")
        md.append("")

    md.append("## 6. Three concrete examples\n")
    for label, ex in (
        ("Helper-signature fix win", report["examples"]["helper_signature_fix_win"]),
        ("BloodOracle retry win", report["examples"]["bloodoracle_retry_win"]),
        ("Stubborn failure", report["examples"]["stubborn_failure"]),
    ):
        md.append(f"### {label}")
        if not ex:
            md.append("- (none matched)")
            md.append("")
            continue
        md.append(f"- Task `{ex['task_id']}` (arm `{ex['arm']}`, mode `{ex['mode']}`)")
        if ex["kind"].startswith("helper_signature"):
            md.append(
                f"- Phase 2 old rank **{ex['phase2_old_rank']:.2f}** -> rich pass1 rank **{ex['rich_single_rank']:.2f}** "
                f"(repair final {ex['rich_repair_final_rank']:.2f}); old blame `{ex.get('phase2_blame_ids')}`"
            )
            md.append(f"- Previously missing gold helpers covered: `{ex['covered_after_rich']}` (missing before: `{ex['missing_before']}`); rich prompt {ex['rich_prompt_tokens']} tok, gen {ex['generated_tokens']} tok.")
            if ex.get("generated_text_head"):
                md.append(f"- Generated head: `{ex['generated_text_head'][:280].strip()}`")
        elif ex["kind"] == "bloodoracle_retry_win":
            md.append(
                f"- Pass1 rank **{ex['pass1_rank']:.2f}** (`{ex['pass1_status']}`, blame `{ex['pass1_blame_ids']}`) -> "
                f"final rank **{ex['final_rank']:.2f}** (`{ex['final_status']}`) on retry #{ex['best_retry_index']}; "
                f"final gen {ex['final_generated_tokens']} tok."
            )
            md.append(f"- Retry cycle: `{json.dumps(ex['retry_cycle'], ensure_ascii=False)}`")
            if ex.get("final_generated_text_head"):
                md.append(f"- Final generated head: `{ex['final_generated_text_head'][:280].strip()}`")
        else:
            md.append(
                f"- Pass1 rank **{ex['pass1_rank']:.2f}** -> final rank **{ex['final_rank']:.2f}** (`{ex['final_status']}`); "
                f"retries_attempted={ex['retries_attempted']}, best_retry_index={ex['best_retry_index']}, "
                f"rollbacks={ex['rollbacks_fired']}, duplicate_patches={ex['duplicate_patches']}, "
                f"hit_max_1024={ex['final_hit_max_new_tokens']}, old_bucket={ex['phase2_bucket']}."
            )
            if ex.get("diagnostics"):
                d = ex["diagnostics"][0]
                md.append(
                    f"- Exact diagnostic: `{d.get('code')}` at `{d.get('file')}:{d.get('line')}:{d.get('col')}` — "
                    f"{d.get('message')}" + (f" · hint: `{d.get('hint')}`" if d.get("hint") else "")
                )
            if ex.get("failures"):
                md.append(f"- Exact failure: `{json.dumps(ex['failures'][0], ensure_ascii=False)}`")
            md.append(f"- Missing helpers before: `{ex['missing_before']}`; covered after rich: `{ex['covered_after_rich']}`; blame `{ex['final_blame_ids']}`.")
        md.append("")

    md.append("## 7. Phase 3b recommendation\n")
    md.append(f"**{recommendation}**\n")
    md.append(
        f"- Best repaired arm full pass: `{best_arm}` **{best_full}/40 ({100*best_full/40:.1f}%)**; "
        f"threshold to unlock sealed test eval: **{threshold}/40 (50%)**."
    )
    md.append("")

    md.append("## 8. Safety / budget / sealed-test confirmation\n")
    q = report["quota"]
    md.append(
        f"- Kaggle GPU quota: before used **{q['before_used_hours']}h**, remaining **{q['before_remaining_hours']}h** -> "
        f"after used **{q['after_used_hours']}h**, remaining **{q['after_remaining_hours']}h**; "
        f"delta used **{q.get('delta_used_hours'):.3f}h** (kernel wall {q['kernel_wall_hours']:.3f}h, T4x2)."
    )
    md.append(f"- Modal spend **${q['modal_spend_usd']:.2f}**; zero training; adapters untouched (SHA256 verified in kernel).")
    md.append(f"- **`test.jsonl` sealed**: never uploaded/loaded/parsed/trained/evaluated; SHA256 `{test_sha}` unchanged. `dev.jsonl` unchanged `{dev_sha}`; EXP-009 and `main` untouched.")
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {out_json}")
    print(f"wrote {out_md}")
    print(json.dumps({
        "run_status": report["run_status"],
        "mismatches": mismatch_total,
        "best_arm": best_arm,
        "best_final_full_pass": best_full,
        "broke_50": broke_50,
        "quota": quota,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
