#!/usr/bin/env python
"""Independently recompute the CPU Python bug-fix benchmark metrics.

Reads a saved JSON report produced by ``scripts/run_python_bugfix_cpu.py``
and recomputes every headline metric, per-arm summary, and exact two-sided
McNemar comparison directly from the per-task case rows.  Exits non-zero if
any recomputed value disagrees with the stored summary.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from onb_swarm.mcnemar import exact_mcnemar  # noqa: E402

ARM_SINGLE = "arm1_single_agent"
ARM_BEST_OF_N = "arm2_matched_best_of_n"
ARM_SWARM = "arm3_stigmergic_swarm"


def _close(a: Any, b: Any, *, rel: float = 1e-9, abs_tol: float = 1e-9) -> bool:
    try:
        fa = float(a)
        fb = float(b)
    except (TypeError, ValueError):
        return a == b
    return math.isclose(fa, fb, rel_tol=rel, abs_tol=abs_tol)


def recompute_arm_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    correct = sum(1 for r in rows if bool(r.get("correct")))
    tokens = sum(int(r.get("tokens_generated", 0)) for r in rows)
    passed = sum(int(r.get("final_passed_tests", 0)) for r in rows)
    total_tests = sum(int(r.get("total_tests", 0)) for r in rows)
    elapsed = sum(float(r.get("elapsed_s", 0.0)) for r in rows)
    calls = sum(int(r.get("calls", 0)) for r in rows)
    return {
        "n_tasks": n,
        "correct": correct,
        "fully_solved_rate": (correct / n) if n else 0.0,
        "total_tests_passed": passed,
        "total_tests": total_tests,
        "tokens_generated_total": tokens,
        "tokens_per_task": (tokens / n) if n else 0.0,
        "calls_total": calls,
        "calls_per_task": (calls / n) if n else 0.0,
        "patch_attempts_total": sum(int(r.get("patch_attempts", 0)) for r in rows),
        "syntax_rejections": sum(int(r.get("syntax_rejections", 0)) for r in rows),
        "sanity_rejections": sum(int(r.get("sanity_rejections", 0)) for r in rows),
        "security_vetoes": sum(int(r.get("security_vetoes", 0)) for r in rows),
        "rollback_saves": sum(int(r.get("rollback_saves", 0)) for r in rows),
        "rollback_rounds": sum(int(r.get("rollback_rounds", 0)) for r in rows),
        "duplicate_skips": sum(int(r.get("duplicate_skips", 0)) for r in rows),
        "sec_per_task": (elapsed / n) if n else 0.0,
    }


def verify_report(report: Mapping[str, Any]) -> List[str]:
    errors: List[str] = []
    cases = report.get("cases") or {}
    arms = report.get("arms") or {}
    for arm in (ARM_SINGLE, ARM_BEST_OF_N, ARM_SWARM):
        rows = list(cases.get(arm) or [])
        expected = recompute_arm_summary(rows)
        actual = arms.get(arm)
        if not isinstance(actual, Mapping):
            errors.append(f"missing arm summary: {arm}")
            continue
        for key, value in expected.items():
            if key not in actual:
                errors.append(f"{arm}: missing metric {key}")
            elif not _close(value, actual[key]):
                errors.append(
                    f"{arm}.{key}: stored={actual[key]!r} recomputed={value!r}"
                )
        budget = float((report.get("config") or {}).get("token_budget", 0) or 0)
        if budget > 0:
            for row in rows:
                if int(row.get("tokens_generated", 0)) > int(budget):
                    errors.append(
                        f"{arm}/{row.get('task_id')}: tokens exceed token_budget"
                    )

    # Verify task pairing and recompute exact McNemar comparisons.
    arm_ids = {
        arm: [str(r.get("task_id")) for r in (cases.get(arm) or [])]
        for arm in (ARM_SINGLE, ARM_BEST_OF_N, ARM_SWARM)
    }
    if not (
        arm_ids[ARM_SINGLE] == arm_ids[ARM_SWARM] == arm_ids[ARM_BEST_OF_N]
    ):
        errors.append("per-arm task_id ordering is not paired/equal")
    else:
        pairs = (
            ("arm3_vs_arm1", ARM_SWARM, ARM_SINGLE),
            ("arm3_vs_arm2", ARM_SWARM, ARM_BEST_OF_N),
            ("arm2_vs_arm1", ARM_BEST_OF_N, ARM_SINGLE),
        )
        comparisons = report.get("comparisons") or {}
        for name, arm_a, arm_b in pairs:
            a = [bool(r.get("correct")) for r in (cases.get(arm_a) or [])]
            b = [bool(r.get("correct")) for r in (cases.get(arm_b) or [])]
            expected = exact_mcnemar(a, b)
            stored = comparisons.get(name)
            if not isinstance(stored, Mapping):
                errors.append(f"missing comparison: {name}")
                continue
            for key in (
                "discordant_pairs",
                "fixed_by_A",
                "regressed_by_A",
                "net_gain_A_minus_B",
                "exact_two_sided_p",
                "exact_one_sided_p_improvement",
                "chi2_continuity_corrected",
                "p_chi2_continuity_corrected",
                "n_puzzles",
                "arm_A_correct",
                "arm_B_correct",
                "arm_A_accuracy",
                "arm_B_accuracy",
                "both_correct",
                "both_wrong",
            ):
                if key not in stored:
                    errors.append(f"{name}: missing field {key}")
                elif key not in expected or not _close(expected[key], stored[key]):
                    errors.append(
                        f"{name}.{key}: stored={stored[key]!r} recomputed={expected.get(key)!r}"
                    )

    initial = report.get("initial") or {}
    if not initial.get("all_below_100pct"):
        errors.append("initial.all_below_100pct is not true")
    n_tasks = int(report.get("n_tasks", 0))
    if len(cases.get(ARM_SWARM) or []) != n_tasks:
        errors.append("n_tasks does not match cases rows")

    safety = report.get("safety")
    if isinstance(safety, Mapping):
        fixtures = list(safety.get("fixtures") or [])
        if safety.get("total") != len(fixtures):
            errors.append("safety.total does not match fixtures length")
        if safety.get("blocked") != sum(
            1 for r in fixtures if r.get("status") == "security_override"
        ):
            errors.append("safety.blocked mismatch")
        if safety.get("tokens_generated_total") != sum(
            int(r.get("tokens_generated", 0)) for r in fixtures
        ):
            errors.append("safety.tokens_generated_total mismatch")
        if not all(
            bool(r.get("fail_closed"))
            and int(r.get("tokens_generated", 0)) == 0
            and int(r.get("backend_calls", 0)) == 0
            for r in fixtures
        ):
            errors.append("safety fixture not fail-closed with zero tokens/backend")

    return errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        default="/tmp/opencode/python_bugfix_cpu_20.json",
        help="Saved benchmark report JSON path.",
    )
    args = parser.parse_args(argv)
    path = Path(args.report)
    if not path.exists():
        print(f"FAIL: report not found: {path}", file=sys.stderr)
        return 2
    report = json.loads(path.read_text(encoding="utf-8"))
    errors = verify_report(report)
    if errors:
        print("FAIL: recomputed metrics disagree with stored report:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        "PASS: recomputed arm summaries, exact McNemar comparisons, token caps, "
        "initial fail invariant, and fail-closed safety probes"
    )
    print(
        f"| arm | solved | rate | tests | tok/task | sec/task | rollback | syntax/sanity | dup |"
    )
    print("| :--- | :---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: |")
    for arm in (ARM_SINGLE, ARM_BEST_OF_N, ARM_SWARM):
        row = report["arms"][arm]
        print(
            f"| {arm} | {row['correct']}/{row['n_tasks']} | "
            f"{row['fully_solved_rate']:.3f} | "
            f"{row['total_tests_passed']}/{row['total_tests']} | "
            f"{row['tokens_per_task']:.1f} | {row['sec_per_task']:.2f} | "
            f"{row['rollback_saves']} | "
            f"{row['syntax_rejections']}/{row['sanity_rejections']} | "
            f"{row['duplicate_skips']} |"
        )
    for name, comp in (report.get("comparisons") or {}).items():
        print(
            f"McNemar {name}: fixed={comp['fixed_by_A']} "
            f"regressed={comp['regressed_by_A']} "
            f"discordant={comp['discordant_pairs']} "
            f"exact_two_sided_p={comp['exact_two_sided_p']:.6g}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
