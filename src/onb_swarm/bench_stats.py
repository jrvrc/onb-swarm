"""Reusable CPU benchmark summary helper and tiny CLI.

Compares the saved ZebraLogic artifacts as:

``Single`` (Arm 1) vs ``Matched-Token best-of-N`` (Arm 2) vs ``Swarm`` (Arm 3)

with exact McNemar two-sided p-values, fixed/regressed discordant counts,
rollback saves, and mean tokens/item.  Also provides an optional
``Escalation`` vs ``Random Escalation`` comparison helper for JSONL ablation
runs.  The helper only reads artifacts; it never modifies them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .mcnemar import exact_mcnemar

BENCH_STATS_SCHEMA = "onb.bench_stats.v1"
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ZEBRA_CASES = (
    _REPO_ROOT
    / "experiments"
    / "zebralogic_swarm"
    / "artifacts"
    / "swarm_zebralogic1000_modal.cases.jsonl"
)

_ARM_KEYS = {
    "single": ("arm1_v7_1_baseline", "arm1"),
    "matched_best_of_n": ("arm2_matched_parser_a_best_of_n", "arm2"),
    "swarm": ("arm3_stigmergic_swarm", "arm3"),
}
_LABELS = {
    "single": "Single",
    "matched_best_of_n": "Matched-Token best-of-N",
    "swarm": "Swarm",
}


def _row_arm(row: Mapping[str, Any], keys: Sequence[str]) -> Mapping[str, Any] | Any:
    for key in keys:
        if key in row:
            return row[key]
    return {}


def _is_correct(value: Any) -> bool:
    if isinstance(value, Mapping):
        return bool(value.get("correct"))
    return bool(value)


def _number(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _token_value(row: Mapping[str, Any], arm: str) -> float:
    raw = _row_arm(row, _ARM_KEYS[arm])
    if not isinstance(raw, Mapping):
        return 0.0
    if arm == "single":
        for key in (
            "generated_tokens_total",
            "generated_tokens",
            "extra_decode_tokens",
            "spent_tokens",
        ):
            if key in raw and not isinstance(raw[key], Mapping):
                return _number(raw[key])
        gt = raw.get("generated_tokens")
        if isinstance(gt, Mapping):
            return _number(gt.get("mean", 0.0))
        return 0.0
    for key in (
        "spent_tokens",
        "extra_decode_tokens",
        "generated_tokens_total",
    ):
        if key in raw and not isinstance(raw[key], Mapping):
            return _number(raw[key])
    return _number(raw.get("rewriter_generated_tokens", 0.0)) + _number(
        raw.get("parser_b_generated_tokens", 0.0)
    )


def _rollback_rounds_from_case(row: Mapping[str, Any]) -> int:
    raw = _row_arm(row, _ARM_KEYS["swarm"])
    if not isinstance(raw, Mapping):
        return 0
    events = raw.get("role_events")
    if isinstance(events, Mapping):
        val = events.get("rollback_rounds")
        if val is None:
            val = events.get("rollback")
        return int(_number(val, 0))
    val = raw.get("rollback_rounds", 0)
    return int(_number(val, 0))


def arm_summary(
    correct: Sequence[bool],
    tokens: Sequence[float],
    *,
    rollback_saves: Optional[int] = None,
    rollback_rounds: Optional[int] = None,
) -> Dict[str, Any]:
    n = len(correct)
    n_correct = sum(1 for x in correct if bool(x))
    total_tokens = float(sum(float(t) for t in tokens))
    return {
        "n": int(n),
        "correct": int(n_correct),
        "accuracy": (n_correct / n) if n else 0.0,
        "total_tokens": total_tokens,
        "mean_tokens_per_item": (total_tokens / n) if n else 0.0,
        "rollback_saves": (
            int(rollback_saves) if rollback_saves is not None else None
        ),
        "rollback_rounds": (
            int(rollback_rounds) if rollback_rounds is not None else None
        ),
    }


def compare_arms(
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
) -> Dict[str, Any]:
    """Paired comparison with Arm A as candidate and Arm B as baseline."""
    stats = exact_mcnemar(correct_a, correct_b)
    out = dict(stats)
    out["fixed"] = int(stats["fixed_by_A"])
    out["regressed"] = int(stats["regressed_by_A"])
    out["p_value"] = float(stats["exact_two_sided_p"])
    return out


def summarize_zebralogic(
    cases_path: str | Path,
    *,
    report_path: Optional[str | Path] = None,
    size_bucket: str = "X-Large",
) -> Dict[str, Any]:
    cases = Path(cases_path)
    rows = [
        json.loads(line)
        for line in cases.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if report_path is None:
        candidate = cases.with_name(
            cases.name.replace(".cases.jsonl", ".json")
        )
        report_path = candidate if candidate.is_file() else None
    report: Dict[str, Any] = {}
    if report_path is not None:
        report_path = Path(report_path)
        if report_path.is_file():
            report = json.loads(report_path.read_text(encoding="utf-8"))

    role_attribution = (
        (report.get("role_attribution") or {})
        if isinstance(report, Mapping)
        else {}
    )
    rollback_saves = (
        int(_number(role_attribution.get("unique_sat_flagged_rollback_preserved"), 0))
        if role_attribution
        else None
    )
    rollback_rounds_from_cases = sum(_rollback_rounds_from_case(r) for r in rows)
    rollback_rounds = (
        int(_number(role_attribution.get("rollback_regress"), rollback_rounds_from_cases))
        if role_attribution
        else int(rollback_rounds_from_cases)
    )

    def build(selected: Sequence[Mapping[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        correctness: Dict[str, List[bool]] = {}
        tokens: Dict[str, List[float]] = {}
        for arm in ("single", "matched_best_of_n", "swarm"):
            correctness[arm] = [
                _is_correct(_row_arm(row, _ARM_KEYS[arm])) for row in selected
            ]
            tokens[arm] = [_token_value(row, arm) for row in selected]
        arms: Dict[str, Any] = {}
        for arm in ("single", "matched_best_of_n", "swarm"):
            arms[arm] = {
                "label": _LABELS[arm],
                **arm_summary(
                    correctness[arm],
                    tokens[arm],
                    rollback_saves=rollback_saves if arm == "swarm" else None,
                    rollback_rounds=rollback_rounds if arm == "swarm" else None,
                ),
            }
        comparisons: Dict[str, Any] = {}
        for name, a_arm, b_arm in (
            ("best_of_n_vs_single", "matched_best_of_n", "single"),
            ("swarm_vs_single", "swarm", "single"),
            ("swarm_vs_best_of_n", "swarm", "matched_best_of_n"),
        ):
            comp = compare_arms(correctness[a_arm], correctness[b_arm])
            comp["arm_A"] = _LABELS[a_arm]
            comp["arm_B"] = _LABELS[b_arm]
            comp["mean_tokens_per_item_A"] = (
                sum(tokens[a_arm]) / len(tokens[a_arm]) if tokens[a_arm] else 0.0
            )
            comp["mean_tokens_per_item_B"] = (
                sum(tokens[b_arm]) / len(tokens[b_arm]) if tokens[b_arm] else 0.0
            )
            comparisons[name] = comp
        return arms, comparisons

    overall_arms, overall_comparisons = build(rows)
    subset = [row for row in rows if row.get("complexity_bucket") == size_bucket]
    subset_arms, subset_comparisons = build(subset)

    return {
        "schema": BENCH_STATS_SCHEMA,
        "source_cases": str(cases),
        "source_report": str(report_path) if report_path else None,
        "n_items": len(rows),
        "size_bucket": str(size_bucket),
        "arms": overall_arms,
        "comparisons": overall_comparisons,
        size_bucket: {
            "n_items": len(subset),
            "arms": subset_arms,
            "comparisons": subset_comparisons,
        },
        "rollback_saves": rollback_saves,
        "rollback_rounds": rollback_rounds,
        "artifact_fields": {
            "single_tokens": "generated_tokens_total saved per puzzle",
            "best_of_n_tokens": "spent_tokens (matched extra decode tokens)",
            "swarm_tokens": "extra_decode_tokens (rewriter + parser_b)",
        },
    }


def _load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def summarize_escalation_runs(
    target_rows: Sequence[Mapping[str, Any]],
    random_rows: Sequence[Mapping[str, Any]],
    *,
    item_key: str = "item_id",
    correct_key: str = "correct",
    tokens_key: str = "tokens",
    rollback_key: str = "rollback_saves",
) -> Dict[str, Any]:
    """Compare targeted Escalation vs matched Random Escalation rows."""
    def keyed(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Mapping[str, Any]]:
        if rows and all(item_key in r for r in rows):
            return {str(r[item_key]): r for r in rows}
        return {str(i): r for i, r in enumerate(rows)}

    target_map = keyed(target_rows)
    random_map = keyed(random_rows)
    keys = [k for k in target_map if k in random_map]
    target_correct = [bool(target_map[k].get(correct_key)) for k in keys]
    random_correct = [bool(random_map[k].get(correct_key)) for k in keys]
    target_tokens = [_number(target_map[k].get(tokens_key, 0.0)) for k in keys]
    random_tokens = [_number(random_map[k].get(tokens_key, 0.0)) for k in keys]

    def rollback_total(rows: Sequence[Mapping[str, Any]]) -> int:
        total = 0
        for row in rows:
            value = row.get(rollback_key, False)
            if isinstance(value, bool):
                total += int(value)
            else:
                total += int(_number(value, 0))
        return total

    comparison = compare_arms(target_correct, random_correct)
    comparison["arm_A"] = "Escalation"
    comparison["arm_B"] = "Random Escalation"
    return {
        "schema": BENCH_STATS_SCHEMA,
        "mode": "escalation_vs_random",
        "n_items": len(keys),
        "arms": {
            "escalation": {
                "label": "Escalation",
                **arm_summary(
                    target_correct,
                    target_tokens,
                    rollback_saves=rollback_total(target_rows),
                ),
            },
            "random_escalation": {
                "label": "Random Escalation",
                **arm_summary(
                    random_correct,
                    random_tokens,
                    rollback_saves=rollback_total(random_rows),
                ),
            },
        },
        "comparison": comparison,
    }


def format_bench_stats(summary: Mapping[str, Any]) -> str:
    lines: List[str] = []
    if summary.get("mode") == "escalation_vs_random":
        lines.append("CPU benchmark summary: Escalation vs Random Escalation")
        lines.append(
            f"{'Arm':<26} {'Correct':>10} {'Acc':>8} {'Mean tokens/item':>18} {'Rollback saves':>15}"
        )
        for key in ("escalation", "random_escalation"):
            arm = (summary.get("arms") or {})[key]
            rb = arm.get("rollback_saves")
            lines.append(
                f"{arm['label']:<26} "
                f"{arm['correct']:>4}/{arm['n']:<5} "
                f"{arm['accuracy'] * 100:>7.1f}% "
                f"{arm['mean_tokens_per_item']:>18.3f} "
                f"{(str(rb) if rb is not None else '-'):>15}"
            )
        comp = summary.get("comparison") or {}
        lines.append("")
        lines.append(
            f"Escalation vs Random Escalation — fixed / regressed = "
            f"{comp.get('fixed', 0)} / {comp.get('regressed', 0)}, "
            f"exact McNemar two-sided p={comp.get('p_value', 1.0):.6g}"
        )
        return "\n".join(lines)

    lines.append("CPU benchmark summary: Single vs Matched-Token best-of-N vs Swarm")
    lines.append(
        f"{'Arm':<26} {'Correct':>10} {'Acc':>8} {'Mean tokens/item':>18} {'Rollback saves':>15}"
    )
    for key in ("single", "matched_best_of_n", "swarm"):
        arm = (summary.get("arms") or {})[key]
        rb = arm.get("rollback_saves")
        lines.append(
            f"{arm['label']:<26} "
            f"{arm['correct']:>4}/{arm['n']:<5} "
            f"{arm['accuracy'] * 100:>7.1f}% "
            f"{arm['mean_tokens_per_item']:>18.3f} "
            f"{(str(rb) if rb is not None else '-'):>15}"
        )

    def append_comparisons(
        title: str,
        comparisons: Mapping[str, Any],
    ) -> None:
        lines.append("")
        lines.append(f"{title}: exact McNemar paired comparisons")
        lines.append(
            f"{'Comparison':<34} {'A vs B':>13} {'fixed / regressed':>18} "
            f"{'p (two-sided)':>14} {'tokens/item A/B':>18}"
        )
        for name in (
            "best_of_n_vs_single",
            "swarm_vs_single",
            "swarm_vs_best_of_n",
        ):
            comp = comparisons.get(name)
            if not comp:
                continue
            lines.append(
                f"{name:<34} "
                f"{comp['arm_A_correct']:>4} vs {comp['arm_B_correct']:<4} "
                f"{comp['fixed']:>8} / {comp['regressed']:<7} "
                f"{comp['p_value']:>14.6g} "
                f"{comp['mean_tokens_per_item_A']:>8.3f}/{comp['mean_tokens_per_item_B']:.3f}"
            )

    append_comparisons("Overall", summary.get("comparisons") or {})
    bucket = str(summary.get("size_bucket", "X-Large"))
    if bucket in summary:
        append_comparisons(
            f"{bucket} (n={(summary.get(bucket) or {}).get('n_items', 0)})",
            (summary.get(bucket) or {}).get("comparisons") or {},
        )
    if summary.get("rollback_saves") is not None or summary.get("rollback_rounds") is not None:
        lines.append("")
        lines.append(
            "Rollback saves (unique_sat state preserved): "
            f"{summary.get('rollback_saves')}; rollback rounds: {summary.get('rollback_rounds')}"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="CPU benchmark summary: Single vs Matched-Token best-of-N vs Swarm"
    )
    parser.add_argument(
        "--cases",
        default=str(DEFAULT_ZEBRA_CASES),
        help="Path to ZebraLogic cases JSONL.",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Optional ZebraLogic report JSON (for rollback saves).",
    )
    parser.add_argument(
        "--size-bucket",
        default="X-Large",
        help="Complexity bucket to report separately (default X-Large).",
    )
    parser.add_argument(
        "--escalation-target",
        default=None,
        help="Optional targeted Escalation JSONL rows (item_id, correct, tokens, rollback_saves).",
    )
    parser.add_argument(
        "--escalation-random",
        default=None,
        help="Optional matched Random Escalation JSONL rows.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON instead of tables.",
    )
    args = parser.parse_args(argv)

    summary = summarize_zebralogic(
        args.cases,
        report_path=args.report,
        size_bucket=args.size_bucket,
    )
    output: Dict[str, Any] = {"zebralogic": summary}
    if args.escalation_target and args.escalation_random:
        output["escalation"] = summarize_escalation_runs(
            _load_jsonl(args.escalation_target),
            _load_jsonl(args.escalation_random),
        )
    if args.json:
        print(json.dumps(output, indent=2, sort_keys=True))
    else:
        print(format_bench_stats(summary))
        if "escalation" in output:
            print()
            print(format_bench_stats(output["escalation"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "BENCH_STATS_SCHEMA",
    "arm_summary",
    "compare_arms",
    "summarize_zebralogic",
    "summarize_escalation_runs",
    "format_bench_stats",
    "main",
]
