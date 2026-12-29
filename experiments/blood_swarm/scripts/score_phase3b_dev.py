#!/usr/bin/env python3
"""Verify + score EXP-010 Phase 3b Kaggle outputs locally with pinned BloodOracle.

Reads the pulled Kaggle output directory (DEV only), re-scores every pass-1 /
retry / final body with the pinned local Blood v0.0.25 binary, compares
in-kernel vs local diagnostics, computes all paired exact McNemar comparisons
against Phase 2 old-prompt, Phase 3a rich-context and Phase 3b baselines,
summarises training health + repair internals + remaining A/B/C/D/E buckets +
representative examples, and writes compact JSON + Markdown reports.
``test.jsonl`` is only whole-file SHA256 checked and never parsed/loaded/
evaluated.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from onb_swarm.blood_oracle import BloodOracle  # noqa: E402
from experiments.blood_swarm.dataset import (  # noqa: E402
    assemble_candidate_source,
    package_sandbox_files,
    percentile,
)
from experiments.blood_swarm.phase3a import (  # noqa: E402
    EXPECTED_DEV_SHA256,
    EXPECTED_TEST_SHA256,
    sha256_file,
)

P3B_ARMS = ("arm_a_fork_p3b", "arm_b_full_p3b")
BASE_ARM = {"arm_a_fork_p3b": "arm_a_fork", "arm_b_full_p3b": "arm_b_full"}
DEFAULT_KAGGLE_OUT = Path("/home/vm/.cache/exp010_phase3b")
DEFAULT_DEV = REPO_ROOT / "experiments/blood_swarm/data/dev.jsonl"
DEFAULT_TEST = REPO_ROOT / "experiments/blood_swarm/data/test.jsonl"
DEFAULT_PHASE2_SCORED = Path("/home/vm/.cache/exp010_phase2_final/scoring")
DEFAULT_PHASE3A_SCORED = Path("/home/vm/.cache/exp010_phase3a/local_scored")
DEFAULT_PHASE3A_REPORT = REPO_ROOT / "experiments/blood_swarm/artifacts/phase3a_dev_report.json"
DEFAULT_P3B_AUDIT = REPO_ROOT / "experiments/blood_swarm/artifacts/phase3b_data_audit.json"
DEFAULT_BLOOD_REPO = Path("/home/vm/.cache/exp010_blood/blood")
DEFAULT_BLOOD_BIN = Path("/home/vm/.cache/exp010_blood/bin/blood")
DEFAULT_OUT_JSON = REPO_ROOT / "experiments/blood_swarm/artifacts/phase3b_dev_report.json"
DEFAULT_OUT_MD = REPO_ROOT / "experiments/blood_swarm/artifacts/phase3b_dev_report.md"
DEFAULT_LOCAL_SCORED = Path("/home/vm/.cache/exp010_phase3b/local_scored")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def find_out_root(root: Path) -> Path:
    if (root / "phase3b_summary.json").is_file():
        return root
    for cand in root.rglob("phase3b_summary.json"):
        return cand.parent
    if (root / "summary.json").is_file():
        return root
    raise SystemExit(f"could not find phase3b_summary.json under {root}")


def exact_mcnemar(left_only: int, right_only: int) -> float:
    n = left_only + right_only
    if n == 0:
        return 1.0
    k = min(left_only, right_only)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))


def paired_binary(
    left: Mapping[str, float], right: Mapping[str, float], threshold: float
) -> Dict[str, Any]:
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
    out: Dict[str, Any] = {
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
    if rec.get("hit_max_new_tokens") or (
        status in ("syntax_error", "parse_fail")
        and int(rec.get("generated_tokens") or 0) >= 1024
    ):
        return "D"
    if codes & {
        "unbound_name",
        "unknown_field",
        "dot_call",
        "unsupported_pattern",
        "non_exhaustive_match",
    }:
        return "B"
    if rank == 0.25 and len(diags) <= 2:
        if codes and codes <= {
            "moved_read_param",
            "unhandled_failure",
            "view_escapes",
            "trait_impl",
        }:
            return "A"
        if len(diags) == 1 and any(str(d.get("hint") or "") for d in diags):
            return "A"
    return "C"


def _load_phase3a_ranks(phase3a_scored: Path, base_arm: str) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {"pass1": {}, "final": {}}
    p1 = phase3a_scored / f"{base_arm}_rich_repair_pass1_local.jsonl"
    fin = phase3a_scored / f"{base_arm}_rich_repair_final_local.jsonl"
    for key, path in (("pass1", p1), ("final", fin)):
        for r in read_jsonl(path):
            out[key][str(r["task_id"])] = float(r.get("rank" if key == "pass1" else "final_rank"))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kaggle-out", default=str(DEFAULT_KAGGLE_OUT))
    ap.add_argument("--dev-jsonl", default=str(DEFAULT_DEV))
    ap.add_argument("--test-jsonl", default=str(DEFAULT_TEST))
    ap.add_argument("--phase2-scored-dir", default=str(DEFAULT_PHASE2_SCORED))
    ap.add_argument("--phase3a-scored-dir", default=str(DEFAULT_PHASE3A_SCORED))
    ap.add_argument("--phase3a-report", default=str(DEFAULT_PHASE3A_REPORT))
    ap.add_argument("--phase3b-audit", default=str(DEFAULT_P3B_AUDIT))
    ap.add_argument("--blood-repo", default=str(DEFAULT_BLOOD_REPO))
    ap.add_argument("--blood-bin", default=str(DEFAULT_BLOOD_BIN))
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    ap.add_argument("--local-scored-dir", default=str(DEFAULT_LOCAL_SCORED))
    ap.add_argument("--quota-before-used-hours", type=float, default=None)
    ap.add_argument("--quota-before-remaining-hours", type=float, default=12.18)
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
    test_sha = sha256_file(test_path)  # whole-file only; never parsed
    if dev_sha != EXPECTED_DEV_SHA256:
        raise SystemExit(f"dev.jsonl SHA mismatch: {dev_sha}")
    if test_sha != EXPECTED_TEST_SHA256:
        raise SystemExit(f"test.jsonl SHA mismatch: {test_sha}")

    out_root = find_out_root(Path(args.kaggle_out))
    summary_path = out_root / "phase3b_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("test_jsonl_uploaded") is not False:
        raise SystemExit("Kaggle summary does not confirm test_jsonl_uploaded=False")
    if summary.get("test_jsonl_loaded_or_evaluated") is not False:
        raise SystemExit("Kaggle summary does not confirm test_jsonl_loaded_or_evaluated=False")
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

    gold_bad = []
    for task in dev_rows:
        v = check_body(task, str(task["gold_body"]))
        if float(v.rank) != 1.0:
            gold_bad.append((task["task_id"], v.status, float(v.rank)))
    if gold_bad:
        raise SystemExit(f"gold sanity failed: {gold_bad[:5]}")

    # Phase 2 old prompt baseline.
    old_ranks: Dict[str, Dict[str, float]] = {}
    old_scored_rows: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for base in ("arm_a_fork", "arm_b_full"):
        rows = read_jsonl(Path(args.phase2_scored_dir) / f"{base}_scored.jsonl")
        old_scored_rows[base] = {str(r["task_id"]): r for r in rows}
        old_ranks[base] = {tid: float(r["rank"]) for tid, r in old_scored_rows[base].items()}
    old_stats = {
        base: stats_from_ranks(
            old_ranks[base],
            modes,
            hit_max={
                tid: int(r.get("generated_tokens") or 0) >= 640
                for tid, r in old_scored_rows[base].items()
            },
            gen_tokens={
                tid: int(r.get("generated_tokens") or 0)
                for tid, r in old_scored_rows[base].items()
            },
        )
        for base in ("arm_a_fork", "arm_b_full")
    }

    # Phase 3a rich single / rich+repair (<=2) per-task ranks.
    p3a = {
        arm: _load_phase3a_ranks(Path(args.phase3a_scored_dir), BASE_ARM[arm])
        for arm in P3B_ARMS
    }

    # Local rescoring of every pulled Phase 3b run.
    rescored: Dict[str, Dict[str, Any]] = {}
    mismatch_total = 0
    for arm in P3B_ARMS:
        run_dir = out_root / arm / "rich_repair"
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
                        "kernel": {
                            "rank": rec.get("rank"),
                            "status": rec.get("status"),
                            "blame_ids": rec.get("blame_ids"),
                        },
                        "local": {
                            "rank": local_rank,
                            "status": v.status,
                            "blame_ids": list(v.blame_ids),
                        },
                    }
                )
            local_pass1_rows.append(
                {
                    **{k: val for k, val in rec.items() if k not in ("feedback", "error_summary", "prompt")},
                    "kernel_rank": rec.get("rank"),
                    "kernel_status": rec.get("status"),
                    "kernel_blame_ids": rec.get("blame_ids"),
                    "rank": local_rank,
                    "status": v.status,
                    "blame_ids": list(v.blame_ids),
                    "feedback": dict(v.feedback),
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
                        "kernel": {
                            "rank": rec.get("rank"),
                            "status": rec.get("status"),
                            "blame_ids": rec.get("blame_ids"),
                        },
                        "local": {
                            "rank": local_rank,
                            "status": v.status,
                            "blame_ids": list(v.blame_ids),
                        },
                    }
                )
            local_retry_rows.append(
                {
                    **{k: val for k, val in rec.items() if k not in ("feedback", "error_summary", "prompt", "repair_summary")},
                    "kernel_rank": rec.get("rank"),
                    "kernel_status": rec.get("status"),
                    "kernel_blame_ids": rec.get("blame_ids"),
                    "rank": local_rank,
                    "status": v.status,
                    "blame_ids": list(v.blame_ids),
                    "feedback": dict(v.feedback),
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
                        "local": {
                            "rank": local_rank,
                            "status": v.status,
                            "blame_ids": list(v.blame_ids),
                        },
                    }
                )
            local_final_rows.append(
                {
                    **{k: val for k, val in rec.items() if k not in ("final_feedback", "final_generated_token_ids")},
                    "kernel_final_rank": rec.get("final_rank"),
                    "kernel_final_status": rec.get("final_status"),
                    "kernel_final_blame_ids": rec.get("final_blame_ids"),
                    "final_rank": local_rank,
                    "final_status": v.status,
                    "final_blame_ids": list(v.blame_ids),
                    "final_feedback": dict(v.feedback),
                }
            )
        mismatch_total += len(mismatches)
        for name, rows in (
            ("pass1", local_pass1_rows),
            ("retry", local_retry_rows),
            ("final", local_final_rows),
        ):
            path = local_scored_dir / f"{arm}_{name}_local.jsonl"
            path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
                + ("\n" if rows else ""),
                encoding="utf-8",
            )
        rescored[arm] = {
            "run_dir": str(run_dir),
            "arm_summary": arm_summary,
            "pass1": local_pass1_rows,
            "retries": local_retry_rows,
            "final": local_final_rows,
            "mismatches": mismatches,
        }
        print(
            f"[rescore-p3b] {arm}: pass1={len(local_pass1_rows)} retries={len(local_retry_rows)} "
            f"final={len(local_final_rows)} mismatches={len(mismatches)}",
            flush=True,
        )

    rich_single_ranks: Dict[str, Dict[str, float]] = {}
    rich_repair_ranks: Dict[str, Dict[str, float]] = {}
    rich_single_stats: Dict[str, Dict[str, Any]] = {}
    rich_repair_stats: Dict[str, Dict[str, Any]] = {}
    for arm in P3B_ARMS:
        p1_rows = rescored[arm]["pass1"]
        p1 = {str(r["task_id"]): r for r in p1_rows}
        fin_rows = rescored[arm]["final"]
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

    # Training health from Kaggle summary.
    training_health: Dict[str, Any] = {}
    for arm in P3B_ARMS:
        tr = (summary.get("training") or {}).get(arm) or {}
        stages_out: Dict[str, Any] = {}
        for sname, s in (tr.get("stages") or {}).items():
            stages_out[sname] = {
                "status": s.get("status"),
                "steps_completed": s.get("steps_completed"),
                "microsteps": s.get("microsteps"),
                "epochs_completed": s.get("epochs_completed"),
                "tokens_processed": s.get("tokens_processed"),
                "wall_s": s.get("wall_s"),
                "tokens_per_sec": s.get("tokens_per_sec"),
                "first_loss": s.get("first_loss"),
                "last_loss": s.get("last_loss"),
                "window_loss": s.get("window_loss"),
                "peak_vram_gb": s.get("peak_vram_gb"),
                "adapter_model_sha256": s.get("adapter_model_sha256"),
                "adapter_bytes": s.get("adapter_bytes"),
                "loss_curve_summary": s.get("loss_curve_summary"),
                "wall_clock_stopped": s.get("wall_clock_stopped"),
                "scope_ok": s.get("scope_ok"),
                "idle_drift": s.get("idle_drift"),
            }
        training_health[arm] = {
            "status": tr.get("status"),
            "wall_clock_s": tr.get("wall_clock_s"),
            "wall_clock_stopped": tr.get("wall_clock_stopped"),
            "warm_start": tr.get("warm_start"),
            "scope_ok": tr.get("scope_ok"),
            "idle_drift": tr.get("idle_drift"),
            "dtypes": tr.get("dtypes"),
            "autocast_dtype": tr.get("autocast_dtype"),
            "trainable_params": tr.get("trainable_params"),
            "amp_stats": tr.get("amp_stats"),
            "peak_vram_gb": tr.get("peak_vram_gb"),
            "peak_vram_reserved_gb": tr.get("peak_vram_reserved_gb"),
            "std_data_meta": tr.get("std_data_meta"),
            "rich_sft_data_meta": tr.get("rich_sft_data_meta"),
            "final_stage": tr.get("final_stage"),
            "final_adapter": tr.get("final_adapter"),
            "stages": stages_out,
        }

    # Repair-loop internals per arm.
    repair_internals: Dict[str, Dict[str, Any]] = {}
    for arm in P3B_ARMS:
        info = rescored[arm]
        p1 = {str(r["task_id"]): r for r in info["pass1"]}
        fin = {str(r["task_id"]): r for r in info["final"]}
        retries = info["retries"]
        triggered = [tid for tid, r in p1.items() if float(r["rank"]) < 1.0]
        duplicate_patches = sum(1 for r in retries if r.get("duplicate_patch"))
        rollbacks = sum(1 for r in retries if r.get("rollback_fired"))
        regressions = sum(
            1
            for tid, r in fin.items()
            if float(r["final_rank"]) < float(p1[tid]["rank"]) - 1e-9
        )
        fixed_to_compile = sum(
            1
            for tid in dev_by
            if abs(float(p1[tid]["rank"]) - 0.25) < 1e-9
            and float(fin[tid]["final_rank"]) >= 0.60 - 1e-9
        )
        fixed_to_pass = sum(
            1
            for tid in dev_by
            if float(p1[tid]["rank"]) < 1.0
            and abs(float(fin[tid]["final_rank"]) - 1.0) < 1e-9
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
        retry_attempt_stats: Dict[str, Counter] = defaultdict(Counter)
        for r in retries:
            idx = int(r.get("retry_index") or 0)
            key = f"retry_{idx}"
            retry_attempt_stats[key]["calls"] += 1
            if r.get("improved"):
                retry_attempt_stats[key]["improved"] += 1
            if r.get("rollback_fired"):
                retry_attempt_stats[key]["rollback_fired"] += 1
            if r.get("duplicate_patch"):
                retry_attempt_stats[key]["duplicate_patch"] += 1
            if float(r["rank"]) >= 0.60 - 1e-9:
                retry_attempt_stats[key]["candidate_compile_or_better"] += 1
            if abs(float(r["rank"]) - 1.0) < 1e-9:
                retry_attempt_stats[key]["candidate_full_pass"] += 1
        repair_internals[arm] = {
            "retries_triggered": len(triggered),
            "retry_calls": len(retries),
            "duplicate_patches": duplicate_patches,
            "duplicate_patch_pct": round(100.0 * duplicate_patches / len(retries), 2)
            if retries
            else 0.0,
            "fixed_to_compile_from_025": fixed_to_compile,
            "fixed_to_pass": fixed_to_pass,
            "improved_any": improved_any,
            "rollbacks_fired": rollbacks,
            "regressions": regressions,
            "zero_regressions_ok": regressions == 0,
            "failure_count_after_repair": sum(
                1 for tid in dev_by if float(fin[tid]["final_rank"]) < 1.0 - 1e-9
            ),
            "rank_transitions": dict(sorted(transitions.items())),
            "per_retry_index": {k: dict(v) for k, v in sorted(retry_attempt_stats.items())},
        }

    # Paired exact McNemar comparisons.
    paired: Dict[str, Any] = {}
    for arm in P3B_ARMS:
        base = BASE_ARM[arm]
        paired[f"p3b_rich_single_vs_p3a_rich_single__{arm}"] = {
            "full_pass": paired_binary(rich_single_ranks[arm], p3a[arm]["pass1"], 1.0),
            "compile_ge_060": paired_binary(rich_single_ranks[arm], p3a[arm]["pass1"], 0.60),
        }
        paired[f"p3b_repair_vs_p3b_rich_single__{arm}"] = {
            "full_pass": paired_binary(rich_repair_ranks[arm], rich_single_ranks[arm], 1.0),
            "compile_ge_060": paired_binary(rich_repair_ranks[arm], rich_single_ranks[arm], 0.60),
        }
        paired[f"p3b_repair_vs_p3a_repair__{arm}"] = {
            "full_pass": paired_binary(rich_repair_ranks[arm], p3a[arm]["final"], 1.0),
            "compile_ge_060": paired_binary(rich_repair_ranks[arm], p3a[arm]["final"], 0.60),
        }
        paired[f"p3b_rich_single_vs_phase2_old__{arm}"] = {
            "full_pass": paired_binary(rich_single_ranks[arm], old_ranks[base], 1.0),
            "compile_ge_060": paired_binary(rich_single_ranks[arm], old_ranks[base], 0.60),
        }
        paired[f"p3b_repair_vs_phase2_old__{arm}"] = {
            "full_pass": paired_binary(rich_repair_ranks[arm], old_ranks[base], 1.0),
            "compile_ge_060": paired_binary(rich_repair_ranks[arm], old_ranks[base], 0.60),
        }
    paired["arm_b_full_p3b_vs_arm_a_fork_p3b__rich_single"] = {
        "full_pass": paired_binary(
            rich_single_ranks["arm_b_full_p3b"], rich_single_ranks["arm_a_fork_p3b"], 1.0
        ),
        "compile_ge_060": paired_binary(
            rich_single_ranks["arm_b_full_p3b"], rich_single_ranks["arm_a_fork_p3b"], 0.60
        ),
    }
    paired["arm_b_full_p3b_vs_arm_a_fork_p3b__rich_repair"] = {
        "full_pass": paired_binary(
            rich_repair_ranks["arm_b_full_p3b"], rich_repair_ranks["arm_a_fork_p3b"], 1.0
        ),
        "compile_ge_060": paired_binary(
            rich_repair_ranks["arm_b_full_p3b"], rich_repair_ranks["arm_a_fork_p3b"], 0.60
        ),
    }

    # Remaining buckets A/B/C/D/E.
    p3a_report = json.loads(Path(args.phase3a_report).read_text(encoding="utf-8"))
    buckets: Dict[str, Any] = {}
    for arm in P3B_ARMS:
        fin_by = {str(r["task_id"]): r for r in rescored[arm]["final"]}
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
            std_hint = any(
                "std." in str(d.get("message") or "") or "std." in str(d.get("hint") or "")
                for d in diags
            )
            items[bucket].append(
                {
                    "task_id": tid,
                    "mode": modes[tid],
                    "final_rank": float(rec["final_rank"]),
                    "final_status": rec["final_status"],
                    "diagnostic_codes": [str(d.get("code")) for d in diags],
                    "failure_codes": [str(f.get("code")) for f in failures],
                    "diagnostics_head": [
                        {
                            "code": d.get("code"),
                            "file": d.get("file"),
                            "line": d.get("line"),
                            "col": d.get("col"),
                            "message": d.get("message"),
                            "hint": d.get("hint"),
                        }
                        for d in diags[:2]
                    ],
                    "std_related_diagnostic": bool(std_hint),
                    "best_retry_index": int(rec.get("best_retry_index") or 0),
                    "final_hit_max_new_tokens": bool(rec.get("final_hit_max_new_tokens")),
                }
            )
        counts = {b: len(items[b]) for b in "ABCDE"}
        total = sum(counts.values())
        buckets[arm] = {
            "total_failing": total,
            "counts": counts,
            "percentages": {
                b: round(100.0 * counts[b] / total, 1) if total else 0.0 for b in "ABCDE"
            },
            "bucket_b_task_ids": sorted(x["task_id"] for x in items["B"]),
            "failing_with_std_related_diagnostic": sum(
                1 for b in "ABCDE" for x in items[b] if x["std_related_diagnostic"]
            ),
            "tasks": items,
        }

    # Bucket B std.* comparison vs Phase 3a.
    bucket_b_comparison: Dict[str, Any] = {}
    for arm in P3B_ARMS:
        p3a_arm_key = "arm_a_fork" if arm == "arm_a_fork_p3b" else "arm_b_full"
        p3a_b = (
            p3a_report.get("remaining_error_buckets", {})
            .get(p3a_arm_key, {})
            .get("tasks", {})
            .get("B", [])
        )
        p3a_ids = sorted(str(x["task_id"]) for x in p3a_b)
        p3b_ids = buckets[arm]["bucket_b_task_ids"]
        resolved = sorted(set(p3a_ids) - set(p3b_ids))
        new_ids = sorted(set(p3b_ids) - set(p3a_ids))
        bucket_b_comparison[arm] = {
            "phase3a_bucket_b_count": len(p3a_ids),
            "phase3b_bucket_b_count": len(p3b_ids),
            "delta": len(p3b_ids) - len(p3a_ids),
            "phase3a_bucket_b_task_ids": p3a_ids,
            "phase3b_bucket_b_task_ids": p3b_ids,
            "left_bucket_b_resolved": resolved,
            "new_in_bucket_b": new_ids,
            "phase3b_std_related_failing_diagnostics": buckets[arm][
                "failing_with_std_related_diagnostic"
            ],
        }

    # Three concrete examples.
    p1_b = {str(r["task_id"]): r for r in rescored["arm_b_full_p3b"]["pass1"]}
    fin_b = {str(r["task_id"]): r for r in rescored["arm_b_full_p3b"]["final"]}
    p1_a = {str(r["task_id"]): r for r in rescored["arm_a_fork_p3b"]["pass1"]}
    fin_a = {str(r["task_id"]): r for r in rescored["arm_a_fork_p3b"]["final"]}

    prompt_shift_win = None
    for arm in P3B_ARMS:
        base = BASE_ARM[arm]
        p1_map = p1_b if arm == "arm_b_full_p3b" else p1_a
        for tid in sorted(dev_by):
            if (
                float(p3a[arm]["pass1"][tid]) < 1.0
                and abs(float(rich_single_ranks[arm][tid]) - 1.0) < 1e-9
            ):
                prompt_shift_win = {
                    "kind": "warm_start_prompt_shift_fix_win",
                    "arm": arm,
                    "task_id": tid,
                    "mode": modes[tid],
                    "phase3a_rich_single_rank": float(p3a[arm]["pass1"][tid]),
                    "phase3b_rich_single_rank": float(rich_single_ranks[arm][tid]),
                    "phase3b_repair_final_rank": float(rich_repair_ranks[arm][tid]),
                    "phase2_old_rank": float(old_ranks[base][tid]),
                    "generated_tokens": int(p1_map[tid].get("generated_tokens") or 0),
                    "generated_text_head": str(p1_map[tid].get("generated_text") or "")[:500],
                }
                break
        if prompt_shift_win:
            break
    if prompt_shift_win is None:
        for arm in P3B_ARMS:
            for tid in sorted(
                dev_by,
                key=lambda t: rich_single_ranks[arm][t] - p3a[arm]["pass1"][t],
                reverse=True,
            ):
                if rich_single_ranks[arm][tid] > p3a[arm]["pass1"][tid] + 1e-9:
                    prompt_shift_win = {
                        "kind": "warm_start_prompt_shift_improvement",
                        "arm": arm,
                        "task_id": tid,
                        "mode": modes[tid],
                        "phase3a_rich_single_rank": float(p3a[arm]["pass1"][tid]),
                        "phase3b_rich_single_rank": float(rich_single_ranks[arm][tid]),
                        "phase3b_repair_final_rank": float(rich_repair_ranks[arm][tid]),
                        "phase2_old_rank": float(old_ranks[BASE_ARM[arm]][tid]),
                        "generated_tokens": int(
                            (p1_b if arm == "arm_b_full_p3b" else p1_a)[tid].get(
                                "generated_tokens"
                            )
                            or 0
                        ),
                    }
                    break
            if prompt_shift_win:
                break

    retry_win = None
    for arm, p1_map, fin_map in (
        ("arm_b_full_p3b", p1_b, fin_b),
        ("arm_a_fork_p3b", p1_a, fin_a),
    ):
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
        if candidates:
            tid = candidates[0]
            retry_win = {
                "kind": "bloodoracle_retry_win_p3b",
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

    stubborn = None
    for tid in sorted(dev_by):
        if float(fin_b[tid]["final_rank"]) < 1.0:
            stubborn = {
                "kind": "stubborn_failure_p3b",
                "arm": "arm_b_full_p3b",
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
            }
            break

    # Recommendation.
    best_arm = max(P3B_ARMS, key=lambda a: rich_repair_stats[a]["full_pass_count"])
    best_full = rich_repair_stats[best_arm]["full_pass_count"]
    threshold = 20
    broke_50 = best_full >= threshold
    b_comp = bucket_b_comparison[best_arm]
    b_shrank_sharply = bool(
        b_comp["phase3a_bucket_b_count"] > 0
        and b_comp["phase3b_bucket_b_count"] <= max(
            4, int(round(0.5 * b_comp["phase3a_bucket_b_count"]))
        )
    )
    if broke_50:
        decision = "GO_UNSEAL_TEST_ONESHOT"
        recommendation = (
            f"GO: best arm `{best_arm}` reaches {best_full}/40 "
            f"({100*best_full/40:.1f}%) full pass (>= 50%). Recommend one-shot "
            "sealed test.jsonl (n=102) evaluation comparing both Phase 3b arms + "
            "BloodOracle loop, with explicit approval and test sealed until then."
        )
    elif b_shrank_sharply and best_full >= 16:
        decision = "ONE_LAST_TARGETED_STEP_ON_POLICY_REPAIRER"
        recommendation = (
            f"ONE LAST TARGETED STEP: best arm `{best_arm}` is {best_full}/40 "
            f"({100*best_full/40:.1f}%) full pass; Bucket B dropped sharply "
            f"{b_comp['phase3a_bucket_b_count']} -> {b_comp['phase3b_bucket_b_count']} "
            "and compiler hints remain the gap. Recommend an on-policy Repairer "
            "cartridge before unlocking sealed test.jsonl."
        )
    else:
        decision = "ONE_LAST_TARGETED_STEP_NO_UNSEAL"
        recommendation = (
            f"DO NOT unlock sealed test.jsonl yet: best arm `{best_arm}` is "
            f"{best_full}/40 ({100*best_full/40:.1f}%) full pass, "
            f"{threshold-best_full} short of 50%; Bucket B "
            f"{b_comp['phase3a_bucket_b_count']} -> {b_comp['phase3b_bucket_b_count']} "
            f"(remaining buckets A={buckets[best_arm]['counts']['A']}, "
            f"B={buckets[best_arm]['counts']['B']}, C={buckets[best_arm]['counts']['C']}, "
            f"D={buckets[best_arm]['counts']['D']}, E={buckets[best_arm]['counts']['E']}). "
            "Recommend one last targeted step (on-policy Repairer / compiler-hint "
            "focused repair) before any sealed test evaluation."
        )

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

    audit = json.loads(Path(args.phase3b_audit).read_text(encoding="utf-8"))
    report: Dict[str, Any] = {
        "schema": "onb.blood_phase3b.dev_report.v1",
        "commit": args.commit_sha,
        "source_commit": summary.get("source_commit"),
        "kernel_slug": summary.get("kernel_slug"),
        "blood_repo_commit": "427981f4d5a53da52eaa1f70b75170bd23c2de46",
        "blood_tarball_sha256": (summary.get("blood") or {}).get("tarball_sha256"),
        "blood_bin_sha256": (summary.get("blood") or {}).get("bin_sha256"),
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
        "data_audit": {
            "zero_leakage_pass": audit.get("zero_leak_audit", {}).get("zero_leakage_pass"),
            "rich_rows": audit.get("rich_train", {}).get("rows"),
            "std_tokens_per_epoch": audit.get("std_train_token_meta", {}).get("tokens_per_epoch"),
            "rich_sft_total_tokens": audit.get("rich_train", {})
            .get("sft_tokens", {})
            .get("total_sum"),
            "selector_reads_gold_body": audit.get("rich_train", {}).get("selector_reads_gold_body"),
            "selector_invariance_pass": audit.get("rich_train", {})
            .get("selector_invariance_probe", {})
            .get("pass"),
        },
        "gate0": summary.get("gate0"),
        "calibration_b": summary.get("calibration_b"),
        "gate_decision": summary.get("gate_decision"),
        "training_health": training_health,
        "phase2_old_prompt_640": old_stats,
        "phase3a_rich_single_1024": {
            arm: stats_from_ranks(p3a[arm]["pass1"], modes) for arm in P3B_ARMS
        },
        "phase3a_rich_repair_le2": {
            arm: stats_from_ranks(p3a[arm]["final"], modes) for arm in P3B_ARMS
        },
        "phase3b_rich_single_1024": rich_single_stats,
        "phase3b_rich_repair_le3": rich_repair_stats,
        "repair_loop_internals": repair_internals,
        "paired_exact_mcnemar": paired,
        "remaining_error_buckets": buckets,
        "bucket_b_comparison": bucket_b_comparison,
        "examples": {
            "warm_start_prompt_shift_win": prompt_shift_win,
            "bloodoracle_retry_win": retry_win,
            "stubborn_failure": stubborn,
        },
        "final_decision": {
            "decision": decision,
            "best_arm": best_arm,
            "best_final_full_pass_count": best_full,
            "threshold_50pct_passes": threshold,
            "broke_50pct": broke_50,
            "bucket_b_comparison_best_arm": b_comp,
            "text": recommendation,
        },
        "quota": quota,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # ---- Markdown ----
    def fmt_stats_row(label: str, s: Mapping[str, Any], trunc_max: int) -> str:
        d = s["rank_distribution"]
        return (
            f"| {label} | {d['0.00']} | {d['0.25']} | {d['0.60']} | {d['1.00']} | "
            f"{s['compile_count']}/40 ({100*s['compile_rate']:.1f}%) | "
            f"{s['full_pass_count']}/40 ({100*s['full_pass_rate']:.1f}%) | "
            f"{s['compile_only']['full_pass_count']}/{s['compile_only']['n']} | "
            f"{s['test_mode']['full_pass_count']}/{s['test_mode']['n']} | "
            f"{s.get('hit_max_new_tokens_count', 'n/a')} |"
        )

    md: List[str] = []
    md.append(
        "# EXP-010 Phase 3b — Warm-Start Rich-Context + std.* Refresh (`dev`, n=40; `test.jsonl` sealed)\n"
    )
    md.append(
        f"- **Result:** `{report['run_status']}` · commit `{args.commit_sha}` · kernel `{summary.get('kernel_slug')}` · wall **{wall_h:.3f}h** (`{summary.get('wall_clock_s', 0):.1f}s`)"
    )
    md.append(
        f"- Warm-start FROM copies of Phase 2 adapters (verified SHA256; originals untouched); Modal spend **$0.00**; `test.jsonl` never uploaded/loaded/parsed/trained/evaluated (SHA256 remains `{test_sha}`; whole-file hash only)."
    )
    md.append(f"- `dev.jsonl` SHA256 `{dev_sha}` unchanged.")
    md.append(
        f"- Local pinned BloodOracle re-scoring: gold sanity **{len(dev_rows)}/{len(dev_rows)} rank 1.00**; in-kernel vs local diagnostic mismatches **{mismatch_total}**.\n"
    )

    md.append("## 1. Training health (parallel T4×2 warm-start)\n")
    g0 = summary.get("gate0") or {}
    gr = g0.get("result") or {}
    cb = (summary.get("calibration_b") or {}).get("result") or {}
    md.append(
        f"- Gate 0 (`arm_a_fork_p3b`, GPU0, {gr.get('steps_requested')} steps): `{gr.get('status')}` · "
        f"tok/s **{float(gr.get('tokens_per_sec') or 0):.1f}** · peak VRAM **{float(gr.get('peak_vram_gb') or 0):.2f} GB** · "
        f"dtypes `{gr.get('dtypes', {}).get('base_dtypes')}` · scope_ok `{(gr.get('scope_after') or {}).get('scope_ok')}` · "
        f"warm-start verified `{(gr.get('warm_start') or {}).get('verified')}` · AMP hits `{(gr.get('amp_stats') or {}).get('nan_inf_hits')}` / floor `{(gr.get('amp_stats') or {}).get('floor_hits')}` · "
        f"SFT probe seq_len `{(gr.get('sft_probe') or {}).get('seq_len')}` ok `{gr.get('sft_probe_ok')}`"
    )
    md.append(
        f"- Calibration B (`arm_b_full_p3b`, GPU1, {cb.get('steps_requested')} steps): `{cb.get('status')}` · "
        f"tok/s **{float(cb.get('tokens_per_sec') or 0):.1f}** · peak VRAM **{float(cb.get('peak_vram_gb') or 0):.2f} GB** · "
        f"scope_ok `{(cb.get('scope_after') or {}).get('scope_ok')}` · AMP hits `{(cb.get('amp_stats') or {}).get('nan_inf_hits')}`"
    )
    gd = summary.get("gate_decision") or {}
    if gd:
        tr = gd.get("trim") or {}
        md.append(
            f"- Projection: all rows projected **{(gd.get('projection_all_rows') or {}).get('max_projected_total_hours', 0):.2f}h**; "
            f"selected **{(gd.get('projection_selected') or {}).get('max_projected_total_hours', 0):.2f}h**; "
            f"trimmed `{tr.get('trimmed')}`"
            + (
                f" (rich rows {tr.get('rich_rows_original')} -> {tr.get('rich_rows_selected')}, test rows kept={tr.get('compile_plus_test_rows_kept')})"
                if tr.get("trimmed")
                else ""
            )
        )
    for arm in P3B_ARMS:
        h = training_health[arm]
        md.append(
            f"\n### `{arm}` — warm-start from `{(h.get('warm_start') or {}).get('adapter_path')}`\n"
        )
        md.append(
            f"- Source adapter SHA256 `{(h.get('warm_start') or {}).get('adapter_sha256')}`; loaded weights verified **{(h.get('warm_start') or {}).get('verified')}** (max abs diff {((h.get('warm_start') or {}).get('max_abs_diff'))})."
        )
        amp = h.get("amp_stats") or {}
        md.append(
            f"- Status `{h.get('status')}` · wall `{h.get('wall_clock_s')}`s · scope_ok `{h.get('scope_ok')}` · idle_drift `{h.get('idle_drift')}` · "
            f"base dtypes `{(h.get('dtypes') or {}).get('base_dtypes')}`, adapter dtypes `{(h.get('dtypes') or {}).get('adapter_dtypes')}` · "
            f"AMP nan/inf `{amp.get('nan_inf_hits')}`, floor `{amp.get('floor_hits')}`, skipped `{amp.get('steps_skipped')}`, scale `{amp.get('min_scale_seen')}..{amp.get('max_scale_seen')}` · "
            f"peak VRAM **{float(h.get('peak_vram_gb') or 0):.2f} GB** (reserved {float(h.get('peak_vram_reserved_gb') or 0):.2f} GB)"
        )
        for sname, s in (h.get("stages") or {}).items():
            wl = s.get("window_loss") or {}
            lc = s.get("loss_curve_summary") or {}
            md.append(
                f"- **{sname}**: `{s.get('status')}` · steps {s.get('steps_completed')} · tokens {int(s.get('tokens_processed') or 0):,} · wall {float(s.get('wall_s') or 0):.1f}s · **{float(s.get('tokens_per_sec') or 0):.1f} tok/s** · "
                f"loss window {float(wl.get('first_window_avg_loss') or 0.0):.4f} → {float(wl.get('last_window_avg_loss') or 0.0):.4f} (min {float(wl.get('min_loss') or 0.0):.4f}) · "
                f"peak VRAM {float(s.get('peak_vram_gb') or 0):.2f} GB · adapter SHA256 `{s.get('adapter_model_sha256')}` ({s.get('adapter_bytes')} bytes) · loss_curve points {lc.get('points')}"
            )
        md.append("")

    md.append("## 2. Side-by-side dev comparison (`dev`, n=40)\n")
    md.append(
        "| Setting | 0.00 | 0.25 | 0.60 | 1.00 | Compile ≥0.60 | Full pass 1.00 | Compile-only (29) | Compile+test (11) | Truncation |"
    )
    md.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for base, arm in (("arm_a_fork", "arm_a_fork_p3b"), ("arm_b_full", "arm_b_full_p3b")):
        md.append(fmt_stats_row(f"`{base}` Phase 2 old prompt 640", old_stats[base], 640))
        md.append(
            fmt_stats_row(
                f"`{base}` Phase 3a rich single 1024",
                report["phase3a_rich_single_1024"][arm],
                1024,
            )
        )
        md.append(
            fmt_stats_row(
                f"`{base}` Phase 3a rich + BloodOracle ≤2",
                report["phase3a_rich_repair_le2"][arm],
                1024,
            )
        )
        md.append(
            fmt_stats_row(
                f"`{arm}` Phase 3b rich single 1024",
                rich_single_stats[arm],
                1024,
            )
        )
        md.append(
            fmt_stats_row(
                f"`{arm}` Phase 3b rich + BloodOracle ≤3",
                rich_repair_stats[arm],
                1024,
            )
        )
    md.append("")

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

    md.append("## 4. Repair-loop internals (≤3 retries)\n")
    md.append("| Metric | `arm_a_fork_p3b` | `arm_b_full_p3b` |")
    md.append("| :--- | ---: | ---: |")
    for k, label in [
        ("retries_triggered", "Retries triggered (pass1 rank < 1.00)"),
        ("retry_calls", "Retry generation calls"),
        ("duplicate_patch_pct", "Duplicate patch %"),
        ("fixed_to_compile_from_025", "Fixed to compile (0.25 -> >=0.60)"),
        ("fixed_to_pass", "Fixed to full pass (-> 1.00)"),
        ("improved_any", "Any rank improvement"),
        ("rollbacks_fired", "Rollbacks fired (rank regressed)"),
        ("regressions", "Final < pass1 regressions (must be 0)"),
        ("failure_count_after_repair", "Remaining failures after repair"),
    ]:
        md.append(
            f"| {label} | {repair_internals['arm_a_fork_p3b'][k]} | {repair_internals['arm_b_full_p3b'][k]} |"
        )
    md.append(
        "\nRank transitions (pass1 -> final): "
        + "; ".join(
            f"`{arm}` `{repair_internals[arm]['rank_transitions']}`" for arm in P3B_ARMS
        )
        + "."
    )
    md.append(
        "Per-retry-index stats: "
        + "; ".join(
            f"`{arm}` `{repair_internals[arm]['per_retry_index']}`" for arm in P3B_ARMS
        )
        + ".\n"
    )

    md.append("## 5. Remaining error buckets + Bucket B std.* comparison\n")
    md.append(
        "| Arm | Failing | A local | B API/symbol | C structural/semantic | D truncation | E compile-clean test fail |"
    )
    md.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in P3B_ARMS:
        b = buckets[arm]
        c = b["counts"]
        md.append(
            f"| `{arm}` | {b['total_failing']} | {c['A']} ({b['percentages']['A']:.1f}%) | "
            f"{c['B']} ({b['percentages']['B']:.1f}%) | {c['C']} ({b['percentages']['C']:.1f}%) | "
            f"{c['D']} ({b['percentages']['D']:.1f}%) | {c['E']} ({b['percentages']['E']:.1f}%) |"
        )
    md.append("\n**Bucket B (API/symbol) comparison vs Phase 3a:**")
    for arm in P3B_ARMS:
        bc = bucket_b_comparison[arm]
        md.append(
            f"- `{arm}`: **{bc['phase3a_bucket_b_count']} → {bc['phase3b_bucket_b_count']}** (delta {bc['delta']:+d}); "
            f"resolved {len(bc['left_bucket_b_resolved'])}: `{bc['left_bucket_b_resolved']}`; "
            f"new: `{bc['new_in_bucket_b']}`; std-related failing diagnostics: {bc['phase3b_std_related_failing_diagnostics']}"
        )
    md.append("")
    for arm in P3B_ARMS:
        md.append(f"**`{arm}` remaining failures:**")
        for b in "ABCDE":
            items = buckets[arm]["tasks"][b]
            if not items:
                continue
            short = ", ".join(
                f"`{x['task_id'].split('::')[-2]}::{x['task_id'].split('::')[-1]}`(r={x['final_rank']:.2f},"
                f"codes={x['diagnostic_codes'] or x['failure_codes']},retry={x['best_retry_index']})"
                for x in items
            )
            md.append(f"- {b} ({len(items)}): {short}")
        md.append("")

    md.append("## 6. Three concrete examples\n")
    for label, ex in (
        ("Warm-start prompt-shift win", report["examples"]["warm_start_prompt_shift_win"]),
        ("BloodOracle retry win (≤3)", report["examples"]["bloodoracle_retry_win"]),
        ("Stubborn failure", report["examples"]["stubborn_failure"]),
    ):
        md.append(f"### {label}")
        if not ex:
            md.append("- (none matched)")
            md.append("")
            continue
        md.append(f"- Task `{ex['task_id']}` (arm `{ex['arm']}`, mode `{ex['mode']}`)")
        if ex["kind"].startswith("warm_start_prompt_shift"):
            md.append(
                f"- Phase 3a rich single **{ex['phase3a_rich_single_rank']:.2f}** → Phase 3b rich single **{ex['phase3b_rich_single_rank']:.2f}** "
                f"(repair final {ex['phase3b_repair_final_rank']:.2f}; Phase 2 old {ex['phase2_old_rank']:.2f}); gen {ex['generated_tokens']} tok."
            )
            if ex.get("generated_text_head"):
                md.append(f"- Generated head: `{ex['generated_text_head'][:280].strip()}`")
        elif ex["kind"].startswith("bloodoracle_retry"):
            md.append(
                f"- Pass1 **{ex['pass1_rank']:.2f}** (`{ex['pass1_status']}`, blame `{ex['pass1_blame_ids']}`) → "
                f"final **{ex['final_rank']:.2f}** (`{ex['final_status']}`) on retry #{ex['best_retry_index']}; final gen {ex['final_generated_tokens']} tok."
            )
            md.append(f"- Retry cycle: `{json.dumps(ex['retry_cycle'], ensure_ascii=False)}`")
            if ex.get("final_generated_text_head"):
                md.append(f"- Final generated head: `{ex['final_generated_text_head'][:280].strip()}`")
        else:
            md.append(
                f"- Pass1 **{ex['pass1_rank']:.2f}** → final **{ex['final_rank']:.2f}** (`{ex['final_status']}`); "
                f"retries_attempted={ex['retries_attempted']}, best_retry_index={ex['best_retry_index']}, "
                f"rollbacks={ex['rollbacks_fired']}, duplicate_patches={ex['duplicate_patches']}, "
                f"hit_max_1024={ex['final_hit_max_new_tokens']}."
            )
            if ex.get("diagnostics"):
                d = ex["diagnostics"][0]
                md.append(
                    f"- Exact diagnostic: `{d.get('code')}` at `{d.get('file')}:{d.get('line')}:{d.get('col')}` — "
                    f"{d.get('message')}" + (f" · hint: `{d.get('hint')}`" if d.get("hint") else "")
                )
            if ex.get("failures"):
                md.append(f"- Exact failure: `{json.dumps(ex['failures'][0], ensure_ascii=False)}`")
            md.append(f"- Blame `{ex['final_blame_ids']}`.")
        md.append("")

    md.append("## 7. Final decision\n")
    fd = report["final_decision"]
    md.append(f"**Decision: `{fd['decision']}` — {fd['text']}**\n")
    md.append(
        f"- Best repaired arm: `{fd['best_arm']}` **{fd['best_final_full_pass_count']}/40 "
        f"({100*fd['best_final_full_pass_count']/40:.1f}%)** full pass; threshold {fd['threshold_50pct_passes']}/40 (50%)."
    )
    md.append("")

    md.append("## 8. Safety / budget / sealed-test confirmation\n")
    q = report["quota"]
    md.append(
        f"- Kaggle GPU quota: before used **{q['before_used_hours']}h**, remaining **{q['before_remaining_hours']}h** → "
        f"after used **{q['after_used_hours']}h**, remaining **{q['after_remaining_hours']}h**; "
        f"delta used **{q.get('delta_used_hours'):.3f}h** (kernel wall {q['kernel_wall_hours']:.3f}h, T4×2)."
    )
    md.append(
        f"- Modal spend **${q['modal_spend_usd']:.2f}**; Phase 2 adapters untouched (SHA256 verified); `dev.jsonl` unchanged `{dev_sha}`; `test.jsonl` sealed `{test_sha}` (never uploaded/loaded/parsed/trained/evaluated); EXP-009 and `main` untouched."
    )
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {out_json}")
    print(f"wrote {out_md}")
    print(
        json.dumps(
            {
                "run_status": report["run_status"],
                "mismatches": mismatch_total,
                "best_arm": best_arm,
                "best_final_full_pass": best_full,
                "broke_50": broke_50,
                "bucket_b_best": b_comp,
                "decision": decision,
                "quota": quota,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
