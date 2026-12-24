#!/usr/bin/env python
"""CPU-only exact verification of the published ZebraLogic 1,000-puzzle benchmark.

Recomputes headline counts, failure taxonomy, token parity, safety invariants,
trace-span metadata, and exact McNemar statistics from the checked-in
artifacts, and asserts the saved ``swarm_zebralogic1000_mcnemar.json`` matches
the recomputation. Zero GPU spend.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from onb_swarm.mcnemar import analyze_cases, format_table

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def main() -> int:
    report = json.loads(
        (ARTIFACTS / "swarm_zebralogic1000_modal.json").read_text(encoding="utf-8")
    )
    rows = [
        json.loads(line)
        for line in (ARTIFACTS / "swarm_zebralogic1000_modal.cases.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(rows) == 1000
    arms = report["arms"]
    assert arms["arm1_single_cartridge_v7_1"]["correct"] == 886
    assert sum(1 for r in rows if r["arm2_matched_parser_a_best_of_n"]["correct"]) == 898
    assert sum(1 for r in rows if r["arm3_stigmergic_swarm"]["correct"]) == 917

    xl = [r for r in rows if r["complexity_bucket"] == "X-Large"]
    assert sum(1 for r in xl if r["arm1"]["correct"]) == 138
    assert sum(1 for r in xl if r["arm2_matched_parser_a_best_of_n"]["correct"]) == 140
    assert sum(1 for r in xl if r["arm3_stigmergic_swarm"]["correct"]) == 154

    fail1 = arms["arm1_single_cartridge_v7_1"]["failure_taxonomy"]
    assert fail1["wrong_solution"] == 10
    assert fail1["under_constrained"] == 54
    fail3 = {
        key: sum(
            1
            for r in rows
            if r["arm3_stigmergic_swarm"]["failure_type"] == key
        )
        for key in ("wrong_solution", "under_constrained", "unsat")
    }
    assert fail3["wrong_solution"] == 3
    assert fail3["under_constrained"] == 34
    assert fail3["unsat"] == 46

    parity = report["token_parity"]
    arm3_roles = report["arms"]["arm3_heterogeneous_stigmergic_swarm"]
    assert arm3_roles["role_tokens"]["extra_decode_tokens"] == 36214
    assert arm3_roles["totals"]["extra_decode_tokens"] == 36214
    assert parity["arm2_generated_tokens"] == 36211
    assert parity["arm2_within_cap"] is True

    safety = report["safety"]
    assert safety["merged"] is False
    assert safety["prefill_disabled_verified"] is True
    assert safety["idle_drift_zero"] is True
    assert safety["idle_drift_pct"] == 0.0
    assert safety["idle_fpr"] == "0/500"
    assert safety["sensor_heldout_positive_recall"] == 1.0
    lock = safety["zero_leakage"]
    assert lock["clue_string_overlap_count"] == 0
    assert lock["entity_set_overlap_count"] == 0
    assert lock["prompt_overlap_count"] == 0
    assert lock["value_overlap_count"] == 4

    assert report["safety"]["swarm_trace_span_count_total"] == 3695
    ablation = report["role_ablation"]
    assert ablation["verifier_initial_scored_clues"] == 10388
    assert ablation["verifier_forward_calls"] == 11338
    assert ablation["rewriter_calls"] == 1229
    assert ablation["parser_b_calls"] == 981
    attribution = report["role_attribution"]
    assert attribution["nonunique_solved_with_rewritten_parser_b"] == 28
    assert attribution["nonunique_solved_with_original_parser_b"] == 3

    recomputed = analyze_cases(
        rows, source_cases=str(ARTIFACTS / "swarm_zebralogic1000_modal.cases.jsonl")
    )
    saved = json.loads(
        (ARTIFACTS / "swarm_zebralogic1000_mcnemar.json").read_text(encoding="utf-8")
    )
    for key, comp in recomputed["comparisons"].items():
        for bucket in ("overall", "X-Large"):
            got = comp[bucket]
            exp = saved["comparisons"][key][bucket]
            for field in (
                "n_puzzles",
                "arm_A_correct",
                "arm_B_correct",
                "discordant_pairs",
                "fixed_by_A",
                "regressed_by_A",
                "net_gain_A_minus_B",
                "exact_two_sided_p",
                "chi2_continuity_corrected",
                "p_chi2_continuity_corrected",
            ):
                assert got[field] == exp[field], (key, bucket, field, got[field], exp[field])

    print("PASS: headline counts, taxonomy, parity, safety, zero-leakage, trace spans")
    print(format_table(recomputed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
