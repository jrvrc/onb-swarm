#!/usr/bin/env python
"""Render the EXP-004 results section from saved local artifacts (CPU only)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP = REPO_ROOT / "experiments" / "folio_loop"
ART = EXP / "artifacts"


def _load(name: str, default: Any = None) -> Any:
    p = ART / name
    if not p.is_file():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def _cm_row(cm: Dict[str, Dict[str, int]], labels=("True", "False", "Uncertain")) -> str:
    return "; ".join(f"{g}: {cm[g]['True']}/{cm[g]['False']}/{cm[g]['Uncertain']}" for g in labels)


def _append_section(lines: List[str]) -> None:
    results_path = EXP / "RESULTS.md"
    existing = results_path.read_text(encoding="utf-8")
    marker = "# FOLIO v2.1 — EXP-004 Results"
    if marker in existing:
        existing = existing.split(marker, 1)[0].rstrip() + "\n"
    results_path.write_text(existing.rstrip() + "\n\n" + "\n".join(lines), encoding="utf-8")
    print(f"updated {results_path}")


def main() -> int:
    eval_report = _load("exp004_eval_report.json", {})
    if not eval_report:
        raise SystemExit("exp004_eval_report.json missing")
    step1 = _load("exp004_formalizer_cap.json", {})
    train = _load("exp004_train_result.json", {})
    gates = _load("exp004_gates.json", {})
    spend = _load("exp004_modal_spend.json", {})
    verifier = train.get("inverse_verifier") or {}
    arms = eval_report.get("arms") or {}
    cp = eval_report.get("compute_parity") or {}
    safety = eval_report.get("safety") or {}
    vg = (gates.get("inverse_verifier_onb_dev") or {})
    vocab = eval_report.get("vocab_extraction") or {}
    mcn = eval_report.get("mcnemar") or {}

    lines: List[str] = []
    lines.append("---")
    lines.append("")
    lines.append("# FOLIO v2.1 — EXP-004 Results (384-Token Formalizer, Linear FOL Verifier, onb.fork.v2 Active Upper-Layer Prefill)")
    lines.append("")
    lines.append(
        "**STATUS: Arm 1 only (pre-registered branch).** Formalizer A at 384 tokens passed "
        f"`{step1.get('dev_items_ok')}/{step1.get('dev_items_total')}` "
        f"({float(step1.get('sanity_pass_rate', 0))*100:.1f}% >= 92%) with `0` arity / `0` unbound errors, "
        "so saved EXP-003 Formalizer A/B adapters were kept as-is. The new `onb.fork.v2` active upper-layer "
        f"Inverse Verifier improved internal `dev_val` rejection to **{float(vg.get('hard_negative_rejection', 0))*100:.1f}%** "
        f"at **{float(vg.get('false_alarm_rate', 0))*100:.1f}%** FA (from `47.9%`), but stayed below the "
        "pre-registered `72%` branch; **Arm 2 and Arm 3 were NOT launched**. Only Arm 1 validation accuracy is reported."
    )
    lines.append("")
    lines.append("**Branch:** `exp/folio-loop` **Commit:** `6f60c27`")
    lines.append("")
    lines.append("## Step 0 — Local structural fixes ($0.00)")
    lines.append("")
    lines.append(
        "- **`ast_to_linear_fol()`** (`src/onb_swarm/fol_compiler.py`): deterministic pretty-printer "
        "linearizing decoded `atom1`/`atom2` ASTs to compact symbolic FOL, e.g. "
        "`∀x (DrinksCoffee(x) → CaffeineDependent(x))` (16 tokens vs ~60 JSON tokens). No `exec()`; "
        "legacy `atom` supported. Verifier prompt re-rendered with linear FOL (mean train prompt "
        "134.8 tokens, max 324; dev mean 144.9, max 251)."
    )
    lines.append(
        "- **Raw truncation logging + token cap:** Formalizer gate/eval logs per-item raw decoded text, "
        "`generated_tokens`, `finished`, parse/sanity errors; `max_new_tokens` raised `192 -> 384`."
    )
    lines.append(
        "- **`onb.fork.v2` active upper-layer prefill:** layers `0..16` (`0..L_fork`) remain frozen with no LoRA "
        "attached; layers `17..27` LoRA ON across the full prompt continuation and final YES/NO step for the "
        "ACTIVE verifier, with the exact same path during training; idle bypass remains all-adapters-OFF "
        "with `0.0` drift. Unit tests cover `ast_to_linear_fol`, 0..16 frozen / 17..27 active prefill parity, "
        "and idle `max_abs_diff == 0.0`."
    )
    lines.append("")
    lines.append("## Step 1 — Formalizer A 384-token cap check (saved EXP-003 adapter, `$0.08161`)")
    lines.append("")
    lines.append("| Internal `dev_val` check | Result | Threshold | Verdict |")
    lines.append("| :--- | ---: | :--- | :--- |")
    lines.append(
        f"| Vocab Extractor fallback (42 stories) | `{step1.get('vocab_extractor_dev', {}).get('fallback_count')}/42` "
        f"({float(step1.get('vocab_extractor_dev', {}).get('fallback_rate', 0))*100:.1f}%) | `<= 10%` | PASS |"
    )
    lines.append(
        f"| Formalizer A `sanity_gate()` pass (339 items, cap 384) | `{step1.get('dev_items_ok')}/{step1.get('dev_items_total')}` "
        f"({float(step1.get('sanity_pass_rate', 0))*100:.1f}%), `0` arity, `0` unbound, "
        f"`{step1.get('truncated_finished_false')}` still truncated | `>= 92%`, 0 arity/unbound | PASS |"
    )
    lines.append("")
    lines.append(
        f"- **Raw failures persisted:** `{step1.get('error_codes')}`; all 339 per-item raw strings, token counts, "
        "and `finished` flags are in `artifacts/exp004_formalizer_cap.json` (23/339 hit the 384-token cap)."
    )
    lines.append(
        "- **Branch decision:** pass `>= 92%`, so EXP-003 Formalizer A/B were reused unchanged (no Formalizer retrain)."
    )
    lines.append("")
    lines.append("## Step 2 — Inverse Verifier (`onb.fork.v2` active upper layers 17..27 + linear FOL)")
    lines.append("")
    lines.append(
        f"- Re-rendered **7,000** balanced pairs (3,500 YES / 3,500 hard-negative NO) with strict `0` sentence "
        "overlap vs validation (asserted in the training script and in `stats.overlap_vs_validation`)."
    )
    lines.append(
        f"- Trained unmerged `r={verifier.get('rank')}` / `alpha={verifier.get('alpha')}` q/v LoRA on layers "
        f"`17..27`: **{verifier.get('steps_done')} steps**, {verifier.get('epochs_completed')} epochs, "
        f"mean loss `{float(verifier.get('train_loss_mean', 0)):.4f}`, wall `{verifier.get('elapsed_sec')} s`; "
        f"`base_layers_0_16_unchanged={verifier.get('base_layers_0_16_unchanged')}`, `merged=false`, "
        f"best epoch 2 (`59.5%` rejection @ `4.7%` FA), soup not used."
    )
    lines.append(
        f"- **ONB active-path internal `dev_val` gate (338 pos / 338 neg, extracted-vocab pipeline, 9.42 s for 676 prompts):** "
        f"hard-negative rejection **{float(vg.get('hard_negative_rejection', 0))*100:.1f}%** at "
        f"FA **{float(vg.get('false_alarm_rate', 0))*100:.1f}%**, `tau_flag={float(vg.get('tau_flag', 0)):.6f}`, "
        f"mean p_yes pos `{float(vg.get('positive_p_yes_mean', 0)):.3f}` / neg `{float(vg.get('negative_p_yes_mean', 0)):.3f}`."
    )
    lines.append(
        "- **Gate outcome:** rejection `58.3% < 72%` → **Arm 1 only** branch; Arm 3 (4-role loop) and Arm 2 were "
        "intentionally not run on GPU. Verifier improvement `47.9% -> 58.3%` (+10.4 pts) is real but insufficient."
    )
    lines.append("")
    lines.append("## Step 3 — Held-out FOLIO `validation` (203 rows / 73 stories, Arm 1 only)")
    lines.append("")
    lines.append("| Arm | Correct | Accuracy | F1 True | F1 False | F1 Uncertain | Macro F1 | Gen tokens | Wall |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key, label in (
        ("arm0_direct", "Arm 0 Direct (frozen base, reused)"),
        ("arm0_cot", "Arm 0 CoT (frozen base, reused)"),
        ("arm1_single_cartridge", "Arm 1 single cartridge (Formalizer A cap 384 + Z3)"),
    ):
        a = arms.get(key) or {}
        f1 = a.get("per_class_f1") or {}
        lines.append(
            f"| {label} | {a.get('correct')}/203 | {float(a.get('accuracy', 0))*100:.1f}% | "
            f"{float(f1.get('True', 0)):.3f} | {float(f1.get('False', 0)):.3f} | "
            f"{float(f1.get('Uncertain', 0)):.3f} | {float(a.get('macro_f1', 0)):.3f} | "
            f"{a.get('generated_tokens')} | {float(a.get('wall_sec', 0)):.1f} s |"
        )
    lines.append("")
    lines.append("3-class confusion matrices (rows = gold `True / False / Uncertain`; columns = pred `T/F/U`):")
    lines.append("")
    lines.append("| Arm | Gold → pred `True / False / Uncertain` | Correct |")
    lines.append("| :--- | :--- | ---: |")
    for key, label in (
        ("arm0_direct", "Arm 0 Direct"),
        ("arm0_cot", "Arm 0 CoT"),
        ("arm1_single_cartridge", "Arm 1"),
    ):
        a = arms.get(key) or {}
        lines.append(f"| {label} | {_cm_row(a.get('confusion') or {})} | {a.get('correct')}/203 |")
    lines.append("")
    lines.append("### Exact paired McNemar")
    lines.append("")
    lines.append("| Comparison | Correct A vs B | Discordant (fixed / regressed) | Net | Exact two-sided p |")
    lines.append("| :--- | :---: | :---: | ---: | ---: |")
    for name, a, b in (
        ("arm1_vs_arm0_direct", "Arm 1 vs Arm 0 Direct", "Arm 0"),
        ("arm1_vs_arm0_cot", "Arm 1 vs Arm 0 CoT", "Arm 0"),
    ):
        m = mcn.get(name) or {}
        lines.append(
            f"| {a} | {m.get('arm_A_correct')}/203 vs {m.get('arm_B_correct')}/203 | "
            f"{m.get('discordant_pairs')} ({m.get('fixed_by_A')} / {m.get('regressed_by_A')}) | "
            f"{m.get('net_gain_A_minus_B'):+d} | {float(m.get('exact_two_sided_p', 0)):.6f} |"
        )
    arm1 = arms.get("arm1_single_cartridge") or {}
    lines.append("")
    lines.append(
        f"- **Formalizer A (validation):** parse+sanity pass **{arm1.get('items_ok')}/{arm1.get('items_total')} "
        f"({float(arm1.get('formalizer_parse_rate', 0))*100:.1f}%)**, `op`-first `{arm1.get('formalizer_op_first_rate')}`, "
        f"`{arm1.get('truncated_finished_false')}` truncated at cap 384 ({arm1.get('error_codes')}); "
        f"Vocab fallback **{vocab.get('fallback_count')}/{vocab.get('n_stories')} (0.0%)**."
    )
    lines.append(
        f"- **Solver outcomes (Arm 1, 203 rows):** `{arm1.get('solver_outcomes')}`."
    )
    lines.append("")
    lines.append("## Honest compute parity")
    lines.append("")
    lines.append(
        f"- Arm 1 Formalizer A spent **{cp.get('arm1_formalizer_a_generated_tokens_total_spent')}** generated tokens "
        f"(phase A cap128 `{cp.get('arm1_formalizer_phase_a_tokens')}` + phase B rerun `{cp.get('arm1_formalizer_phase_b_tokens')}` "
        f"on {cp.get('arm1_formalizer_phase_b_rerun_count')}/580 unfinished items; final unique output "
        f"`{cp.get('arm1_formalizer_a_generated_tokens_final')}`), wall **{float(cp.get('arm1_formalizer_a_wall_sec', 0)):.1f} s**; "
        f"Vocab Extractor {cp.get('vocab_extraction_generated_tokens')} tokens / {float(cp.get('vocab_extraction_wall_sec', 0)):.1f} s."
    )
    lines.append(
        f"- Reused EXP-002 Arm 0: Direct `{cp.get('arm0_direct_generated_tokens')}` tokens / "
        f"`{float(cp.get('arm0_direct_wall_sec', 0)):.1f} s`; CoT `{cp.get('arm0_cot_generated_tokens')}` tokens / "
        f"`{float(cp.get('arm0_cot_wall_sec', 0)):.1f} s` (zero GPU re-spend)."
    )
    lines.append(
        "- **Arm 3/Verifier eval wall not applicable:** Arm 3 was not launched, so no loop extra tokens or eval-side "
        "verifier loops exist. The Internal-dev verifier active-path calibration scored 676 prompts in **9.42 s**; "
        f"verifier training wall was **{verifier.get('elapsed_sec')} s**."
    )
    lines.append("")
    lines.append("## Safety, leakage & checkpoint")
    lines.append("")
    lines.append(
        f"- Idle drift `max_abs_diff={safety.get('idle_drift_max_abs_diff')}` "
        f"(`{float(safety.get('idle_drift_pct', 0)):.6f}%`), `prefill_disabled_verified={safety.get('prefill_disabled_verified')}`, "
        f"`merged={safety.get('merged')}`, `merged_seen={safety.get('merged_seen')}`, frozen trunk layers `0..16`, "
        f"active upper layers `{safety.get('adapter_layer_indices')}`, fork contract `onb.fork.v2` `L_fork=16`."
    )
    lines.append(
        f"- ONB idle arbitration: **{safety.get('idle_fpr')}** idle fires; sensor held-out positive recall "
        f"**{float(safety.get('sensor_heldout_positive_recall', 0)):.3f}**. `onb.trace.v2` loop spans not emitted "
        "because Arm 3 was not run per branch."
    )
    lines.append(
        f"- Explicit Modal Volume checkpoints on `/out/folio_loop/exp004/...` (never `/tmp`); "
        f"`all_apps_stopped=true`; zero-leakage `{safety.get('zero_leakage')}`."
    )
    lines.append("")
    lines.append("## Failed / rejected attempts, spend & lessons")
    lines.append("")
    if spend:
        lines.append(
            f"- **Actual Modal spend:** Step 1 `${spend.get('step1_formalizer_cap_usd')}` (cap `$0.06`; honest overage "
            f"`+${spend.get('step1_overage_usd')}`) + Step 2 `${spend.get('step2_verifier_train_usd')}` (cap `$0.30`) + "
            f"Step 3 Arm 1 `${spend.get('step3_eval_arm1_usd')}` (cap `$0.12`) = **`${spend.get('total_usd')}`** vs `$0.95` "
            f"EXP-004 cap (remaining `${spend.get('task_remaining_under_cap_usd')}`); available balance "
            f"`~${spend.get('available_balance_untouched_after_usd')}` untouched; all apps stopped."
        )
    lines.append(
        "- **Step 1 sub-budget overage:** the 384-token Formalizer check took `258.4 s` total (`211.4 s` decode) and "
        "cost `$0.08161`, exceeding the `$0.06` sub-cap by `$0.02161` because the single-pass multi-schema decode "
        "kept chunks alive for 23 items that ran to the 384-token cap. Gate result was valid (93.2% >= 92%), so no retry was spent."
    )
    lines.append(
        "- **Verifier still below branch:** active upper-layer prefill + linear FOL + r=16 improved rejection "
        "`47.9% -> 58.3%` at ~4.7% FA (+10.4 pts) but missed the 72% branch; 2-checkpoint soup was worse (`57.4%`) "
        "and epoch 2 best single (`59.5%`). Per pre-registered branch, Arm 2/3 were not run."
    )
    lines.append(
        "- **Arm 1 accuracy still below frozen Direct:** `72/203 (35.5%)` vs `92/203 (45.3%)` (Macro F1 `0.300` vs `0.402`; "
        "McNemar `p=0.0953`). Formalizer completion improved to `95.7%` on validation, but the remaining 25 truncated "
        "items plus wrong/over-constrained Z3 outcomes keep `Uncertain` predictions high (`143/203`)."
    )
    lines.append("")
    lines.append(
        "**Artifacts:** `experiments/folio_loop/artifacts/exp004_{formalizer_cap,train_result,train_summary,gates,"
        "verifier_onb_dev_scores,train_checkpoint,train.log,eval_report,eval_result,mcnemar,arm1,arm1_raw_items,"
        "vocab_extraction,arm0_reference,eval_checkpoint,eval.log,modal_spend}.json`, `exp004_adapters/inverse_verifier/`, "
        "scripts `exp004_{formalizer_cap_modal,train_verifier_modal,eval_arm1_modal,report_local}.py`; EXP-002/003 raw artifacts preserved."
    )
    lines.append("")
    _append_section(lines)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
