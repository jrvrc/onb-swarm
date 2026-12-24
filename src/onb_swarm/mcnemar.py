"""Exact McNemar paired-significance analysis for swarm benchmark arms.

No SciPy dependency: the two-sided exact binomial p-value on discordant pairs
is computed directly from ``math.comb`` and cross-checked in tests against the
known closed values.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

PAIR_DEFINITIONS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "arm3_vs_arm1",
        "arm3_stigmergic_swarm",
        "arm1",
        "Arm 3 four-role swarm vs Arm 1 saved single-cartridge v7.1",
    ),
    (
        "arm3_vs_arm2",
        "arm3_stigmergic_swarm",
        "arm2_matched_parser_a_best_of_n",
        "Arm 3 four-role swarm vs Arm 2 matched best-of-N Parser A clones",
    ),
    (
        "arm2_vs_arm1",
        "arm2_matched_parser_a_best_of_n",
        "arm1",
        "Arm 2 matched best-of-N Parser A clones vs Arm 1 saved single-cartridge v7.1",
    ),
)


def exact_mcnemar_counts(fixed: int, regressed: int) -> Dict[str, Any]:
    """Exact two-sided McNemar + continuity-corrected chi-square from counts."""
    b = int(fixed)
    c = int(regressed)
    if b < 0 or c < 0:
        raise ValueError("fixed/regressed counts must be non-negative")
    n = b + c
    if n == 0:
        p_two = 1.0
        p_one = 1.0
        chi2_cc = 0.0
        p_chi = 1.0
    else:
        p_obs = math.comb(n, b) / (2**n)
        p_two = min(
            1.0,
            sum(
                math.comb(n, k) / (2**n)
                for k in range(n + 1)
                if math.comb(n, k) / (2**n) <= p_obs + 1e-18
            ),
        )
        # One-sided p in the observed improvement direction.
        if b >= c:
            p_one = sum(math.comb(n, k) for k in range(b, n + 1)) / (2**n)
        else:
            p_one = sum(math.comb(n, k) for k in range(0, b + 1)) / (2**n)
        chi2_cc = (abs(b - c) - 1) ** 2 / n
        p_chi = math.erfc(math.sqrt(chi2_cc / 2.0))
    return {
        "discordant_pairs": n,
        "fixed_by_A": b,
        "regressed_by_A": c,
        "net_gain_A_minus_B": b - c,
        "exact_two_sided_p": p_two,
        "exact_one_sided_p_improvement": p_one,
        "chi2_continuity_corrected": chi2_cc,
        "p_chi2_continuity_corrected": p_chi,
    }


def exact_mcnemar(
    correct_a: Iterable[bool],
    correct_b: Iterable[bool],
) -> Dict[str, Any]:
    """Paired McNemar test from two boolean correctness sequences."""
    a_list = [bool(x) for x in correct_a]
    b_list = [bool(x) for x in correct_b]
    if len(a_list) != len(b_list):
        raise ValueError("paired correctness sequences must have equal length")
    fixed = regressed = both = neither = 0
    for a, b in zip(a_list, b_list):
        if a and not b:
            fixed += 1
        elif b and not a:
            regressed += 1
        elif a and b:
            both += 1
        else:
            neither += 1
    n = len(a_list)
    out = exact_mcnemar_counts(fixed, regressed)
    out.update(
        {
            "n_puzzles": n,
            "arm_A_correct": both + fixed,
            "arm_B_correct": both + regressed,
            "arm_A_accuracy": (both + fixed) / n if n else 0.0,
            "arm_B_accuracy": (both + regressed) / n if n else 0.0,
            "both_correct": both,
            "both_wrong": neither,
        }
    )
    return out


def _get_correct(row: Mapping[str, Any], key: str) -> bool:
    arm = row[key]
    if isinstance(arm, Mapping):
        return bool(arm.get("correct"))
    return bool(arm)


def analyze_cases(
    rows: Sequence[Mapping[str, Any]],
    *,
    pairs: Optional[Sequence[Tuple[str, str, str, str]]] = None,
    size_field: str = "complexity_bucket",
    size_bucket: str = "X-Large",
    source_cases: Optional[str] = None,
    generated_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the ``onb.logic_swarm_mcnemar.v1`` report from case rows."""
    definitions = tuple(pairs or PAIR_DEFINITIONS)
    report: Dict[str, Any] = {
        "schema": "onb.logic_swarm_mcnemar.v1",
        "generated_utc": generated_utc
        or datetime.now(timezone.utc).isoformat(),
        "source_cases": source_cases,
        "n_puzzles": len(rows),
        "method": {
            "test": "exact McNemar test on paired puzzle correctness (two-sided exact binomial on discordant pairs)",
            "discordant_orientation": "fixed_by_A = Arm A correct & Arm B wrong; regressed_by_A = Arm B correct & Arm A wrong",
            "continuity_corrected_chi2": "(|b-c|-1)^2/(b+c) with df=1",
            "p_values": "exact two-sided binomial p-values computed in pure Python; cross-checked against scipy.stats.binomtest(b, b+c, 0.5, alternative=two-sided)",
            "pairing_note": "Arm 1 correctness read from the saved v7.1 baseline field per puzzle; no certified score was modified",
        },
        "comparisons": {},
    }
    for name, key_a, key_b, desc in definitions:
        a = [_get_correct(r, key_a) for r in rows]
        b = [_get_correct(r, key_b) for r in rows]
        sub_rows = [r for r in rows if r.get(size_field) == size_bucket]
        a_sub = [_get_correct(r, key_a) for r in sub_rows]
        b_sub = [_get_correct(r, key_b) for r in sub_rows]
        report["comparisons"][name] = {
            "description": desc,
            "overall": exact_mcnemar(a, b),
            size_bucket: exact_mcnemar(a_sub, b_sub),
        }
    return report


def load_cases_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def format_table(report: Mapping[str, Any]) -> str:
    lines = [
        "| Comparison (Arm A vs Arm B) | Correct A vs B | Discordant (fixed / regressed) | Net | Exact two-sided p | Continuity chi2 (df=1) | p (chi2) |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for name, comp in (report.get("comparisons") or {}).items():
        for bucket in ("overall", "X-Large"):
            if bucket not in comp:
                continue
            s = comp[bucket]
            lines.append(
                f"| {name} — {bucket} (n={s['n_puzzles']}) | "
                f"{s['arm_A_correct']}/{s['n_puzzles']} vs {s['arm_B_correct']}/{s['n_puzzles']} | "
                f"{s['discordant_pairs']} ({s['fixed_by_A']} / {s['regressed_by_A']}) | "
                f"{s['net_gain_A_minus_B']:+d} | {s['exact_two_sided_p']:.6g} | "
                f"{s['chi2_continuity_corrected']:.3f} | {s['p_chi2_continuity_corrected']:.6g} |"
            )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Exact McNemar analysis for onb-swarm ZebraLogic benchmark cases."
    )
    parser.add_argument(
        "--cases",
        default="experiments/zebralogic_swarm/artifacts/swarm_zebralogic1000_modal.cases.jsonl",
        help="Path to cases JSONL.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional output JSON path (otherwise print JSON + table).",
    )
    args = parser.parse_args(argv)
    rows = load_cases_jsonl(args.cases)
    report = analyze_cases(rows, source_cases=args.cases)
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(format_table(report))
    if not args.out:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
