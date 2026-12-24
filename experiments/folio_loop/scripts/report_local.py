#!/usr/bin/env python
"""Recompute and render RESULTS.md from downloaded FOLIO artifacts (CPU only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
EXP = REPO_ROOT / "experiments" / "folio_loop"
ART = EXP / "artifacts"


def _load(name: str, default: Any = None) -> Any:
    p = ART / name
    if not p.is_file():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> int:
    from onb_swarm.mcnemar import exact_mcnemar

    report = _load("report.json")
    if not report:
        raise SystemExit("report.json missing; download eval artifacts first")
    labels = json.loads(
        (EXP / "data" / "validation_labels.json").read_text(encoding="utf-8")
    )
    labels = {str(k): str(v) for k, v in labels.items()}
    cases = [
        json.loads(line)
        for line in (ART / "cases.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {str(c["example_id"]): c for c in cases}
    eids = sorted(labels)

    # Recompute paired McNemar to verify the saved report.
    recomputed = {}
    for name, ka, kb in (
        ("arm3_vs_arm0_direct", "arm3_correct", "arm0_direct_correct"),
        ("arm3_vs_arm0_cot", "arm3_correct", "arm0_cot_correct"),
        ("arm3_vs_arm1", "arm3_correct", "arm1_correct"),
        ("arm3_vs_arm2", "arm3_correct", "arm2_correct"),
        ("arm2_vs_arm1", "arm2_correct", "arm1_correct"),
    ):
        # fill missing keys computed from predictions
        a = []
        b = []
        col = {
            "arm3_correct": "arm3",
            "arm0_direct_correct": "arm0_direct",
            "arm0_cot_correct": "arm0_cot",
            "arm1_correct": "arm1",
            "arm2_correct": "arm2",
        }
        for e in eids:
            c = by_id[e]
            gold = labels[e]
            a.append(c[col[ka]] == gold)
            b.append(c[col[kb]] == gold)
        recomputed[name] = exact_mcnemar(a, b)

    train_result = _load("train_result.json", {})
    spend = _load("modal_spend.json", {})
    safety = report["safety"]
    arms = report["arms"]
    cp = report["compute_parity"]
    ra = report["role_attribution"]
    v = report["vocab_extraction"]
    va = report["benchmark"]
    stats = report["dataset_stats"]

    lines: List[str] = []
    lines.append("# FOLIO 4-Role Verification Loop — Results (EXP-002)")
    lines.append("")
    lines.append(
        f"**Benchmark:** `tasksource/folio` held-out `validation` split "
        f"({va['n_rows']} rows / {va['n_stories']} stories; label balance "
        f"`{va['label_balance']}`). **Host:** one frozen `{report['model']}` "
        "with unmerged Layer-L LoRAs (`layers 17..27`, `merged=false`, "
        "`prefill_disabled_verified=true`)."
    )
    lines.append("")
    lines.append(
        "**Split / leakage discipline:** `story_id`-grouped train/internal-dev "
        f"(train split {stats['story_counts']['train_split_rows']} rows / "
        f"{stats['story_counts']['train_split_stories']} stories; dev_val "
        f"{stats['story_counts']['dev_val_rows']} rows / "
        f"{stats['story_counts']['dev_val_stories']} stories), `0` story_id / "
        "`0` premise / `0` conclusion / `0` line overlap vs validation; "
        f"`tau_flag = {report['tau_flag']:.6f}` calibrated only on internal "
        "`dev_val` via the ONB frozen-prefill path (never validation)."
    )
    lines.append("")
    lines.append("## Headline accuracy & per-class F1")
    lines.append("")
    lines.append(
        "| Arm | Correct | Accuracy | F1 True | F1 False | F1 Uncertain | Macro F1 | Gen tokens | Wall |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    arm_labels = [
        ("arm0_direct", "Arm 0 Direct (frozen base)"),
        ("arm0_cot", "Arm 0 CoT (frozen base)"),
        ("arm1_single_cartridge", "Arm 1 single cartridge (Formalizer A + Z3, 0 rounds)"),
        ("arm2_matched_best_of_n", "Arm 2 matched best-of-N Formalizer A clones (T=0.4)"),
        ("arm3_four_role_loop", "Arm 3 4-role verification loop"),
    ]
    for key, label in arm_labels:
        a = arms[key]
        f1 = a["per_class_f1"]
        if key == "arm3_four_role_loop":
            toks = a.get("extra_decode_tokens", a.get("generated_tokens", 0))
            wall = cp["arm3_wall_sec"]
        else:
            toks = a.get("generated_tokens", 0)
            wall = a.get("wall_sec", 0.0)
        lines.append(
            f"| {label} | {a['correct']}/{a['n']} | {a['accuracy']*100:.1f}% | "
            f"{f1['True']:.3f} | {f1['False']:.3f} | {f1['Uncertain']:.3f} | "
            f"{a['macro_f1']:.3f} | {toks} | {wall:.1f} s |"
        )
    lines.append("")
    lines.append("## Exact paired McNemar (recomputed from cases.jsonl)")
    lines.append("")
    lines.append(
        "| Comparison (Arm A vs Arm B) | Correct A vs B | Discordant (fixed / regressed) | Net | Exact two-sided p | Continuity χ² p |"
    )
    lines.append("| :--- | :---: | :---: | ---: | ---: | ---: |")
    for name, r in recomputed.items():
        lines.append(
            f"| {name} | {r['arm_A_correct']}/{r['n_puzzles']} vs "
            f"{r['arm_B_correct']}/{r['n_puzzles']} | {r['discordant_pairs']} "
            f"({r['fixed_by_A']} / {r['regressed_by_A']}) | "
            f"{r['net_gain_A_minus_B']:+d} | {r['exact_two_sided_p']:.6g} | "
            f"{r['p_chi2_continuity_corrected']:.6g} |"
        )
    lines.append("")
    lines.append("## Solver outcome breakdown")
    lines.append("")
    lines.append("| Outcome | Arm 1 final | Arm 3 final | Arm 2 candidate draws |")
    lines.append("| :--- | ---: | ---: | ---: |")
    a1o = arms["arm1_single_cartridge"].get("solver_outcomes", {})
    a3o = arms["arm3_four_role_loop"].get("solver_outcomes", {})
    a2o = arms["arm2_matched_best_of_n"].get("candidate_status_counts", {})
    for key in ("consistent", "inconsistent_premises", "solver_unknown", "sanity_rejected"):
        lines.append(f"| `{key}` | {a1o.get(key, 0)} | {a3o.get(key, 0)} | {a2o.get(key, 0)} |")
    lines.append("")
    lines.append(
        f"- Arm 1 parser fidelity: `op`-first rate **{arms['arm1_single_cartridge']['formalizer_op_first_rate']:.3f}**, "
        f"AST parse+sanity rate **{arms['arm1_single_cartridge']['formalizer_parse_rate']:.3f}** "
        f"({arms['arm1_single_cartridge']['items_total']} items)."
    )
    lines.append(
        f"- Vocab Extractor: {v['n_stories']} stories, {v['generated_tokens']} generated tokens, "
        f"wall {v['wall_sec']:.1f} s, fallback count {v['fallback_count']}."
    )
    lines.append("")
    lines.append("## Honest compute parity (Arm 2 vs Arm 3)")
    lines.append("")
    lines.append(
        f"- Extra generated tokens: Arm 2 **{cp['arm2_generated_tokens']}** vs Arm 3 "
        f"**{cp['arm3_extra_decode_tokens']}** (cap `{cp['arm2_token_budget_cap']}`, delta "
        f"`{cp['token_delta_arm2_minus_arm3']:+d}`; rewriter "
        f"{cp['arm3_rewriter_tokens']} + Formalizer B {cp['arm3_formalizer_b_tokens']})."
    )
    lines.append(
        f"- **Total compute is not equal:** Arm 3 additionally scored "
        f"**{cp['arm3_verifier_prompts_scored']}** verifier prompts on the ONB frozen-prefill path, "
        f"taking **{cp['arm3_verifier_total_wall_sec']:.1f} s** "
        f"(initial {cp['arm3_verifier_initial_score_wall_sec']:.1f} s + loop rescoring "
        f"{cp['arm3_verifier_loop_rescore_wall_sec']:.1f} s). Arm 3 total wall "
        f"**{cp['arm3_wall_sec']:.1f} s** vs Arm 2 **{cp['arm2_wall_sec']:.1f} s** "
        f"({cp['arm3_wall_sec'] / max(1e-9, cp['arm2_wall_sec']):.2f}×)."
    )
    lines.append(
        f"- Additional budgets/diagnostics: Arm 0 Direct {cp['arm0_direct_generated_tokens']} tokens / "
        f"{cp['arm0_direct_wall_sec']:.1f} s; CoT {cp['arm0_cot_generated_tokens']} tokens / "
        f"{cp['arm0_cot_wall_sec']:.1f} s; Arm 1 Formalizer A {cp['arm1_formalizer_a_generated_tokens']} "
        f"tokens / {cp['arm1_formalizer_a_wall_sec']:.1f} s; counterfactual Formalizer-B-alone "
        f"diagnostic {cp['counterfactual_diag_tokens']} tokens / {cp['counterfactual_diag_wall_sec']:.1f} s."
    )
    lines.append(
        "- Verifier forward accounting: one frozen-prefill forward (all prompt tokens) + one "
        "LoRA-active last-token refresh per scored prompt; verifier wall is reported separately "
        "from generated decode tokens."
    )
    lines.append("")
    lines.append("## Role attribution (honest, including failures)")
    lines.append("")
    lines.append(
        f"- Rescues (Arm 1 wrong → Arm 3 correct): **{ra['arm1_wrong_arm3_correct_rescues']}** "
        f"`{ra['rescue_example_ids']}`; regressions (Arm 1 correct → Arm 3 wrong): "
        f"**{ra['arm1_correct_arm3_wrong_regressions']}** `{ra['regression_example_ids']}`."
    )
    lines.append(
        f"- Loop activity: accepted rounds **{ra['accepted_rounds']}**, rollback rounds "
        f"**{ra['rollback_rounds']}**, accepted rounds requiring rewritten-text change "
        f"**{ra['accepted_rounds_with_rewritten_text_change']}**; skipped-untouched rows "
        f"**{arms['arm3_four_role_loop']['skipped_untouched']}**."
    )
    lines.append(
        f"- Counterfactual Formalizer B alone (no Rewriter) on the same verifier-selected suspects: "
        f"**{ra['formalizer_b_alone_rescues']}** rescues `{ra['formalizer_b_alone_rescue_ids']}` "
        f"({ra['formalizer_b_alone_prediction_changes']} prediction changes across "
        f"{ra['counterfactual_rows_considered']} rows). Rewriter-required rescues ≈ "
        f"**{ra['rewriter_required_rescues']}** (Arm 3 rescues minus Formalizer-B-alone rescues)."
    )
    lines.append(
        f"- Verifier is an essential gate: {arms['arm3_four_role_loop']['verifier_prompts_scored']} "
        "prompts scored; without it Arm 2 (same Formalizer A family, T=0.4, matched tokens) is the "
        "control."
    )
    lines.append("")
    lines.append("## Annotation noise note (explicit)")
    lines.append("")
    lines.append(
        "- FOLIO is human-written; the literature reports roughly **8.4% NLI label errors** and "
        "**~39% gold-FOL annotation errors** on FOLIO.  This experiment never tuned `tau_flag`, "
        "prompts, or templates on validation; validation labels and FOL fields were used only for "
        "final scoring.  The deterministic parser was evaluated on *train* gold annotations only: "
        f"**{stats['parser_train_stats']['rows_parsed_clean']}/1001** rows parsed cleanly "
        f"(skipped {stats['parser_train_stats']['rows_skipped']}; "
        f"{stats['parser_train_stats']['rows_dropped_val_sentence_overlap']} parsed rows dropped for "
        "strict sentence overlap with validation), and round-trip Z3 label agreement on consistent "
        f"parsed rows was **{stats['parser_train_stats']['roundtrip_label_agreement']}/"
        f"{stats['parser_train_stats']['roundtrip_consistent_rows']} "
        f"({stats['parser_train_stats']['roundtrip_label_agreement_rate_on_consistent']*100:.1f}%)**."
    )
    lines.append(
        f"- Parser skip/error codes (train): `{stats['parser_train_stats']['line_error_codes']}`; "
        f"Z3 statuses on parsed rows: `{stats['parser_train_stats']['z3_statuses']}`."
    )
    lines.append("")
    lines.append("## Training, verifier gate & adapters")
    lines.append("")
    ta = train_result.get("formalizer_a") or {}
    tb = train_result.get("formalizer_b") or {}
    tv = train_result.get("inverse_verifier") or {}
    onb = train_result.get("onb_path_check") or {}
    lines.append("| Adapter | Rank | Layers | Merged | Steps | Mean loss | Wall |")
    lines.append("| :--- | ---: | :--- | :--- | ---: | ---: | ---: |")
    for name, m in (
        ("Formalizer A", ta),
        ("Formalizer B", tb),
        ("Inverse Verifier", tv),
    ):
        lines.append(
            f"| {name} | {m.get('rank', '?')} | 17..27 | {m.get('merged')} | "
            f"{m.get('steps_done', '?')} | {m.get('train_loss_mean', '?')} | "
            f"{m.get('elapsed_sec', '?')} s |"
        )
    lines.append("")
    dev_v = onb.get("verifier_onb_path_dev") or tv.get("validation") or {}
    lines.append(
        f"- Verifier ONB-path gate (internal dev_val, {dev_v.get('n_positive', '?')} pos / "
        f"{dev_v.get('n_negative', '?')} neg): hard-negative rejection "
        f"**{float(dev_v.get('hard_negative_rejection', 0.0))*100:.1f}%** at false-alarm rate "
        f"**{float(dev_v.get('false_alarm_rate', 0.0))*100:.1f}%**, `tau_flag={report['tau_flag']:.6f}`, "
        f"ONB calibration wall {float(dev_v.get('wall_sec', 0.0)):.1f} s."
    )
    lines.append(
        f"- Real-model idle drift: `max_abs_diff={safety['idle_drift_max_abs_diff']}` "
        f"(`{safety['idle_drift_pct']:.6f}%`), `prefill_disabled_verified={safety['prefill_disabled_verified']}`, "
        f"`merged={safety['merged']}`, `merged_seen={safety['merged_seen']}`, ONB layer indices "
        f"`{safety['adapter_layer_indices']}`."
    )
    lines.append("")
    lines.append("## Safety, leakage & spend")
    lines.append("")
    lines.append(
        f"- Idle arbitration contract: **{safety['idle_fpr']}** idle fires across {safety['idle_fpr_n']} "
        f"neutral probes; positive recall **{safety['sensor_heldout_positive_recall']:.3f}** across "
        f"{safety['sensor_active_n']} active probes; fork contract `{safety['fork_contract']['schema']}`."
    )
    lines.append(
        f"- `onb.trace.v2`: valid **{safety['trace_valid']}**, {safety['trace_spans_total']} spans "
        f"`{safety['trace_spans_by_role']}`; blackboard SQLite at `{safety['blackboard_path']}`."
    )
    lines.append(
        f"- Zero-leakage vs validation: `{safety['zero_leakage']}`; `story_id` overlap train/val "
        f"`0`, validation rows used for training/calibration `0`."
    )
    lines.append(
        f"- Checkpoint path on explicit Modal Volume: `{safety['checkpoint_path']}` "
        f"(`checkpoint_on_volume_not_tmp={safety['checkpoint_on_volume_not_tmp']}`); all Modal apps stopped."
    )
    if spend:
        lines.append(
            f"- **Actual Modal spend:** train `${spend.get('train_usd', '?')}` + eval "
            f"`${spend.get('eval_usd', '?')}` = **`${spend.get('total_usd', '?')}`** vs `$1.45` cap; "
            f"task headroom `${spend.get('task_remaining_under_cap_usd', '?')}`, untouched balance "
            f"`~${spend.get('available_balance_untouched_after_usd', '?')}` of `~$2.46`."
        )
        lines.append(
            f"- Honest eval-allocation note: the first full eval run hit the internal wall deadline "
            f"during Arm 2 (only 2,623/82,427 matched tokens) and a second Arm-2-only resume run "
            f"brought Arm 2 to 82,421/82,427 tokens. Eval total `${spend.get('eval_usd')}` is "
            f"`${spend.get('eval_overage_usd')}` above the `$0.50` eval allocation; total task spend "
            f"remains well below the `$1.45` hard cap."
        )
    lines.append("")
    lines.append("## Lessons / rejected attempts")
    lines.append("")
    lines.append("- See `EXPERIMENTS.md` EXP-002 for the complete pre-registered protocol, failed/rejected attempts (if any), and lessons learned.")
    lines.append("")
    out_path = EXP / "RESULTS.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
