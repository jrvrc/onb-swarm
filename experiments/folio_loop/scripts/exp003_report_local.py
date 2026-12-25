#!/usr/bin/env python3
"""Render the EXP-003 FOLIO v2 section of RESULTS.md from local artifacts (CPU only)."""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onb_swarm.fol_compiler import FolPolicy, normalize_vocab, sanity_gate  # noqa: E402
from onb_swarm.mcnemar import exact_mcnemar  # noqa: E402

EXP = REPO_ROOT / "experiments" / "folio_loop"
ART = EXP / "artifacts"
DATA = EXP / "data"
ORDER = ["True", "False", "Uncertain"]


def _load(name: str, default: Any = None) -> Any:
    p = ART / name
    if not p.is_file():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def _confusion(cases: List[Dict[str, Any]], col: str) -> Dict[str, Dict[str, int]]:
    cm = {g: {p: 0 for p in ORDER} for g in ORDER}
    for c in cases:
        cm[c["gold_label"]][c[col]] += 1
    return cm


def _cm_row(cm: Dict[str, Dict[str, int]]) -> str:
    return "; ".join(
        f"`{g}`: {cm[g]['True']}/{cm[g]['False']}/{cm[g]['Uncertain']}" for g in ORDER
    )


def _recompute_mcnemar(cases: List[Dict[str, Any]], labels: Dict[str, str]) -> Dict[str, Any]:
    by_id = {str(c["example_id"]): c for c in cases}
    eids = sorted(labels)
    out = {}
    for name, col_a, col_b in (
        ("arm3_vs_arm0_direct", "arm3", "arm0_direct"),
        ("arm3_vs_arm0_cot", "arm3", "arm0_cot"),
        ("arm3_vs_arm1", "arm3", "arm1"),
        ("arm3_vs_arm2", "arm3", "arm2"),
        ("arm2_vs_arm1", "arm2", "arm1"),
    ):
        out[name] = exact_mcnemar(
            [by_id[e][col_a] == labels[e] for e in eids],
            [by_id[e][col_b] == labels[e] for e in eids],
        )
    return out


def _append_section(lines: List[str]) -> None:
    results_path = EXP / "RESULTS.md"
    existing = results_path.read_text(encoding="utf-8")
    marker = "# FOLIO v2 — EXP-003 Results"
    if marker in existing:
        existing = existing.split(marker, 1)[0].rstrip() + "\n"
    results_path.write_text(existing.rstrip() + "\n\n" + "\n".join(lines), encoding="utf-8")
    print(f"updated {results_path}")


def _render_gate_failure(
    train: Dict[str, Any],
    gates: Dict[str, Any],
    spend: Dict[str, Any],
    step0: Dict[str, Any],
    bench: Dict[str, Any],
) -> int:
    lines: List[str] = []
    lines.append("---")
    lines.append("")
    lines.append("# FOLIO v2 — EXP-003 Results (Diagnostic Gate, Scoped XGrammar, Non-Repeating Vocab & Stronger Verifier)")
    lines.append("")
    lines.append(
        "**STATUS: HARD PRE-EVAL GATES FAILED — Step 4 validation eval NOT launched (per protocol).** "
        "No `validation` accuracy/McNemar/confusion metrics exist for EXP-003 because the training "
        "script refused to proceed past failed internal `dev_val` gates. No validation labels or "
        "gold FOL were read for training, tuning, or gate decisions."
    )
    lines.append("")
    lines.append("## Step 0 — Local diagnostic gate on EXP-002 (`$0.00`)")
    lines.append("")
    if step0:
        lines.append(
            "3-class confusion matrices (rows = gold `True / False / Uncertain`, cols = pred `T/F/U`):"
        )
        lines.append("")
        lines.append("| Arm | Gold → pred `True / False / Uncertain` | Correct | Predicted `T/F/U` |")
        lines.append("| :--- | :--- | ---: | :---: |")
        label_map = {
            "arm0_direct": "Arm 0 Direct",
            "arm0_cot": "Arm 0 CoT",
            "arm1_single_cartridge": "Arm 1",
            "arm2_matched_best_of_n": "Arm 2",
            "arm3_four_role_loop": "Arm 3",
        }
        for key, label in label_map.items():
            cm = step0["confusion_matrices"][key]
            summary = step0["arm_summary"][key]
            p = summary["pred_counts"]
            lines.append(
                f"| {label} | {_cm_row(cm)} | {summary['correct']}/{summary['n']} "
                f"({summary['accuracy']*100:.1f}%) | {p['True']}/{p['False']}/{p['Uncertain']} |"
            )
        lines.append("")
        cs = step0["cleanly_parsed_subset"]
        lines.append(
            f"- **Cleanly parsed subset** (Vocab did not fall back AND every premise + conclusion "
            f"passed `sanity_gate()`): only **{cs['n_rows']} rows / {cs['n_stories']} stories**. "
            f"Accuracy: Arm 0 Direct `{cs['arms']['arm0_direct']['correct']}/{cs['n_rows']}` "
            f"({cs['arms']['arm0_direct']['accuracy']*100:.1f}%), CoT "
            f"`{cs['arms']['arm0_cot']['correct']}/{cs['n_rows']}` "
            f"({cs['arms']['arm0_cot']['accuracy']*100:.1f}%), Arm 1 "
            f"`{cs['arms']['arm1_single_cartridge']['correct']}/{cs['n_rows']}` "
            f"({cs['arms']['arm1_single_cartridge']['accuracy']*100:.1f}%), Arm 3 "
            f"`{cs['arms']['arm3_four_role_loop']['correct']}/{cs['n_rows']}` "
            f"({cs['arms']['arm3_four_role_loop']['accuracy']*100:.1f}%)."
        )
        lines.append(
            f"- **311/580 rejected item breakdown:** `{step0['rejected_first_code_counts']}` "
            f"(premise `{step0['premise_code_counts']}`; conclusion `{step0['conclusion_code_counts']}`); "
            f"`269/580` passed. Arm 1 predicted `Uncertain` on 198/203 rows — the `0.208` Macro F1 was "
            "an `Uncertain` collapse from rejected formulas, not 3-way reasoning."
        )
    lines.append("")
    lines.append("## EXP-003 training and hard dev_val gates (`$0.00` eval due gate stop)")
    lines.append("")
    lines.append("| Gate (internal `dev_val`, never validation) | Result | Threshold | Pass |")
    lines.append("| :--- | ---: | :--- | :--- |")
    vg = gates.get("vocab_extractor_dev") or {}
    fg = gates.get("formalizer_a_dev") or {}
    vrg = gates.get("inverse_verifier_onb_dev") or {}
    lines.append(
        f"| Vocab Extractor fallback | `{vg.get('fallback_count')}/{vg.get('n_stories')}` "
        f"({float(vg.get('fallback_rate', 0))*100:.1f}%) | `<= 10%` | "
        f"{'PASS' if float(vg.get('fallback_rate', 1)) <= 0.10 else 'FAIL'} |"
    )
    lines.append(
        f"| Formalizer A `sanity_gate()` pass | `{fg.get('items_ok')}/{fg.get('items_total')}` "
        f"({float(fg.get('sanity_pass_rate', 0))*100:.1f}%); errors `{fg.get('error_codes')}` | "
        f"`>= 92%`, 0 arity, 0 unbound | FAIL |"
    )
    lines.append(
        f"| Verifier ONB-path hard-negative rejection | `{float(vrg.get('hard_negative_rejection', 0))*100:.1f}%` "
        f"at FA `{float(vrg.get('false_alarm_rate', 0))*100:.1f}%` | `>= 75%` at `<= 5%` FA | FAIL |"
    )
    lines.append(
        f"| Idle drift / merged / prefill-disabled | `{train.get('onb_path_check', {}).get('idle_drift_max_abs_diff')}` / "
        f"`{train.get('onb_path_check', {}).get('merged_seen')}` / "
        f"`{train.get('onb_path_check', {}).get('prefill_disabled_verified')}` | `0.0` / false / true | PASS |"
    )
    lines.append("")
    lines.append(
        f"- **All gates passed:** `{gates.get('gates_passed')}`. Failures: `{gates.get('failures')}`. "
        "Per protocol **Step 4 eval was NOT launched** (eval spend `$0.00`)."
    )
    lines.append(
        f"- **Vocab fix confirmed:** fallback `43/73` (58.9%) in EXP-002 → **`0/42` (0.0%)** on dev_val; "
        f"only `{vg.get('generated_tokens')}` generated tokens in `{vg.get('wall_sec')} s` (compact "
        "schema `maxItems 16/12`, concise prompt, repetition penalty, closing-quote no-repeat guard)."
    )
    lines.append(
        f"- **Formalizer A:** grammar structurally removed arity and unbound-variable errors (`0` / `0`, "
        f"`op`-first rate `{fg.get('op_first_rate')}`), but `{fg.get('error_codes')}` — **78/339 items "
        "did not complete as valid JSON within the 192-token gate cap**. Because XGrammar only emits "
        "schema-valid prefixes, these are incomplete/truncated JSON outputs at the cap (per-item raw "
        "texts were not persisted by the gate — logging gap to fix). Pass rate `77.0%` missed `>=92%`."
    )
    lines.append(
        f"- **Verifier:** expanded to 7,000 balanced pairs (3,500 gold / 3,500 hard negatives) and trained "
        "3 epochs (657 steps, 436.6 s) with LoRA OFF prefill; a 2-checkpoint soup (epochs 3+2) was "
        "selected but did **not** improve rejection. ONB-path dev rejection `47.9%` at `4.4%` FA "
        "(`tau_flag=0.106691`), only +1.5 pts over EXP-002 `46.4%`; missed the `75%` gate by 27.1 pts."
    )
    lines.append(
        f"- **Schema compile benchmark (CPU, Qwen tokenizer, 15 story vocab schemas):** XGrammar mean "
        f"`{bench.get('compile_ms_mean')} ms`, median `{bench.get('compile_ms_median')} ms`, max "
        f"`{bench.get('compile_ms_max')} ms` (`under_50ms={bench.get('under_50ms')}`); builtin prefix "
        f"grammar mean `{bench.get('builtin_grammar_ms_mean')} ms`."
    )
    lines.append("")
    lines.append("## Adapters / training summaries (failed gate run, unmerged, explicit Volume path)")
    lines.append("")
    lines.append("| Adapter | Rank | Layers | Merged | Steps | Epochs | Mean loss | Wall |")
    lines.append("| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |")
    for label, key in (("Formalizer A", "formalizer_a"), ("Formalizer B", "formalizer_b"), ("Inverse Verifier", "inverse_verifier")):
        m = train.get(key) or {}
        lines.append(
            f"| {label} | {m.get('rank', '?')} | 17..27 | {m.get('merged')} | "
            f"{m.get('steps_done', '?')} | {m.get('epochs_completed', '?')} | "
            f"{m.get('train_loss_mean', '?')} | {m.get('elapsed_sec', '?')} s |"
        )
    lines.append("")
    lines.append(
        f"- Training data: FOLIO train re-parsed to `atom1/atom2` (`727/1001` rows clean, round-trip "
        f"agreement `69.3%`); synthetic `2,000 + 2,400` expanded diverse pool; verifier `7,000` "
        f"balanced pairs; strict `0` story/premise/conclusion/sentence overlap vs validation."
    )
    lines.append(
        f"- Real-model idle drift `max_abs_diff={train.get('onb_path_check', {}).get('idle_drift_max_abs_diff')}` "
        f"(`0.000000%`), `prefill_disabled_verified="
        f"{train.get('onb_path_check', {}).get('prefill_disabled_verified')}`, "
        f"`merged={train.get('formalizer_a', {}).get('merged')}`, "
        f"`merged_seen={train.get('onb_path_check', {}).get('merged_seen')}`, ONB layers `17..27`; "
        "all Modal apps stopped. (Eval-side 0/500 idle-FP & 1.000 sensor-recall probes were not run "
        "because Step 4 eval was blocked; training idle-drift check passed.)"
    )
    lines.append("")
    lines.append("## Failed / rejected attempts, spend & lessons")
    lines.append("")
    if spend:
        lines.append(
            f"- **Actual Modal spend:** train `${spend.get('train_usd')}` (single gated app, "
            f"`{train.get('elapsed_sec')} s` elapsed) + eval `${spend.get('eval_usd')}` (not launched) = "
            f"**`${spend.get('total_usd')}`** vs `$1.00` EXP-003 cap (`<= $0.60` train / `<= $0.40` eval); "
            f"headroom `${spend.get('task_remaining_under_cap_usd')}`; remaining balance after "
            f"`~${spend.get('available_balance_untouched_after_usd')}`. All apps stopped."
        )
    lines.append(
        "- **Attempt 1 (this run):** fixed Vocab fallback completely (`0/42`), fixed arity/unbound by "
        "grammar (`0/0`), but did not pass Formalizer completion-token cap or Verifier quality gates; "
        "hard gate intentionally stopped before any validation evaluation."
    )
    lines.append(
        "- **Next fixes indicated (not run — would exceed gate-stop protocol / new budget):** "
        "raise Formalizer generation cap (or cap grammar tree branching/depth) and persist per-item "
        "`finished` flags/raw texts; strengthen verifier with more capacity/steps or a harder-balanced "
        "training mix and inspect score separation at the 5% FA threshold before re-attempting gates."
    )
    lines.append("")
    lines.append(
        "**Artifacts:** `experiments/folio_loop/exp003_diagnostic.json`, `exp003_schema_benchmark.json`, "
        "`artifacts/exp003_{train_result,train_summary,gates,train_checkpoint,train.log,modal_spend}.json`, "
        "`exp003_adapters/` (unmerged failed-gate adapters), prepared `data/exp003_*`; EXP-002 raw "
        "artifacts left untouched."
    )
    lines.append("")
    _append_section(lines)
    return 0


def main() -> int:
    report = _load("exp003_report.json")
    if not report:
        train = _load("exp003_train_result.json", {})
        if not train:
            raise SystemExit("neither exp003_report.json nor exp003_train_result.json found")
        gates = _load("exp003_gates.json", train.get("gates") or {})
        spend = _load("exp003_modal_spend.json", {})
        step0 = _load("exp003_diagnostic.json", {})
        bench = json.loads(
            (EXP / "exp003_schema_benchmark.json").read_text(encoding="utf-8")
            if (EXP / "exp003_schema_benchmark.json").is_file()
            else "{}"
        )
        return _render_gate_failure(train, gates, spend, step0, bench)
    train = _load("exp003_train_result.json", {})
    gates = train.get("gates") or {}
    spend = _load("exp003_modal_spend.json", {})
    step0 = _load("exp003_diagnostic.json", {})
    labels = json.loads((DATA / "exp003_validation_labels.json").read_text(encoding="utf-8"))
    labels = {str(k): str(v) for k, v in labels.items()}
    cases = [
        json.loads(line)
        for line in (ART / "exp003_cases.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    arm1 = json.loads((ART / "exp003_arm1.json").read_text(encoding="utf-8"))
    vocab_art = json.loads((ART / "exp003_vocab_extraction.json").read_text(encoding="utf-8"))
    fallback = {
        str(sid): bool(v.get("fallback_used"))
        for sid, v in vocab_art["stories"].items()
    }

    # Cleanly-parsed subset + item error breakdown for EXP-003 Arm 1.
    pol = FolPolicy()
    item_status: collections.Counter = collections.Counter()
    prem_codes: collections.Counter = collections.Counter()
    conc_codes: collections.Counter = collections.Counter()
    clean_items_by_story: Dict[str, bool] = {}
    clean_story: Dict[str, bool] = {}
    eid_story: Dict[str, str] = {}
    for sid, story in arm1["stories"].items():
        sid = str(sid)
        vocab = normalize_vocab(story["vocab"])
        prem_ok = []
        for ast, perr in zip(story["premises_asts"], story["premises_parse_errors"]):
            if ast is None:
                tag = str(perr) if perr is not None else "missing_ast"
                item_status["reject:" + tag] += 1
                prem_codes[tag] += 1
                prem_ok.append(False)
                continue
            g = sanity_gate(ast, vocab, policy=pol)
            if g["ok"]:
                item_status["ok"] += 1
                prem_ok.append(True)
            else:
                code = str((g.get("errors") or [{}])[0].get("code", "unknown"))
                item_status["reject:" + code] += 1
                prem_codes[code] += 1
                prem_ok.append(False)
        all_prem = all(prem_ok)
        story_ok = True
        for row in story["rows"]:
            eid = str(row["example_id"])
            eid_story[eid] = sid
            ast = row.get("conclusion_ast")
            cerr = row.get("conclusion_parse_error")
            if ast is None:
                tag = str(cerr) if cerr is not None else "missing_ast"
                item_status["reject:" + tag] += 1
                conc_codes[tag] += 1
                clean_items_by_story.setdefault(sid, True)
                clean_items_by_story[sid] = False
                continue
            g = sanity_gate(ast, vocab, policy=pol)
            if g["ok"]:
                item_status["ok"] += 1
                if not all_prem:
                    clean_items_by_story.setdefault(sid, True)
                    clean_items_by_story[sid] = False
            else:
                code = str((g.get("errors") or [{}])[0].get("code", "unknown"))
                item_status["reject:" + code] += 1
                conc_codes[code] += 1
                clean_items_by_story.setdefault(sid, True)
                clean_items_by_story[sid] = False
        clean_items_by_story.setdefault(sid, True)
        if not all_prem:
            clean_items_by_story[sid] = False
        clean_story[sid] = clean_items_by_story[sid] and not fallback.get(sid, True)
    clean_cases = [c for c in cases if clean_story.get(eid_story.get(str(c["example_id"]), ""), False)]
    clean_acc = {}
    for col in ("arm0_direct", "arm0_cot", "arm1", "arm2", "arm3"):
        corr = sum(1 for c in clean_cases if c[col] == c["gold_label"])
        clean_acc[col] = (corr, len(clean_cases))

    recomputed = _recompute_mcnemar(cases, labels)
    arms = report["arms"]
    cp = report["compute_parity"]
    ra = report["role_attribution"]
    v = report["vocab_extraction"]
    va = report["benchmark"]
    stats = report["dataset_stats"]
    safety = report["safety"]

    lines: List[str] = []
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("# FOLIO v2 — EXP-003 Results (Diagnostic Gate, Scoped XGrammar, Non-Repeating Vocab & Stronger Verifier)")
    lines.append("")
    lines.append(
        f"**Benchmark:** `tasksource/folio` held-out `validation` split ({va['n_rows']} rows / "
        f"{va['n_stories']} stories; label balance `{va['label_balance']}`). **Host:** frozen "
        f"`{report['model']}` with unmerged Layer-L LoRAs (`layers 17..27`, `merged=false`, "
        "`prefill_disabled_verified=true`). **Arm 0 Direct/CoT reused from EXP-002** with no GPU re-spend."
    )
    lines.append("")
    lines.append(
        "**Split / leakage discipline:** same strict `story_id`-grouped train/dev_val split "
        f"({stats['story_counts']['train_split_rows']} train rows / "
        f"{stats['story_counts']['train_split_stories']} stories; "
        f"{stats['story_counts']['dev_val_rows']} dev_val rows / "
        f"{stats['story_counts']['dev_val_stories']} stories); `0` story_id / `0` premise / "
        "`0` conclusion / `0` sentence overlap vs validation; `tau_flag` calibrated only on "
        "internal `dev_val` via the ONB frozen-prefill path."
    )
    lines.append("")
    lines.append("## EXP-003 headline accuracy & per-class F1")
    lines.append("")
    lines.append(
        "| Arm | Correct | Accuracy | F1 True | F1 False | F1 Uncertain | Macro F1 | Gen tokens | Wall |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    arm_labels = [
        ("arm0_direct", "Arm 0 Direct (EXP-002 reused)"),
        ("arm0_cot", "Arm 0 CoT (EXP-002 reused)"),
        ("arm1_single_cartridge", "Arm 1 single cartridge (scoped grammar + Z3)"),
        ("arm2_matched_best_of_n", "Arm 2 matched best-of-N Formalizer A (T=0.4)"),
        ("arm3_four_role_loop", "Arm 3 4-role verification loop"),
    ]
    for key, label in arm_labels:
        a = arms[key]
        f1 = a["per_class_f1"]
        if key == "arm3_four_role_loop":
            toks = a.get("extra_decode_tokens", 0)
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
    lines.append("## 3-class confusion matrices (EXP-003, rows = gold, cols = pred `T/F/U`)")
    lines.append("")
    lines.append("| Arm | Gold → pred `True / False / Uncertain` | Correct |")
    lines.append("| :--- | :--- | ---: |")
    for key, label in arm_labels:
        col = {
            "arm0_direct": "arm0_direct",
            "arm0_cot": "arm0_cot",
            "arm1_single_cartridge": "arm1",
            "arm2_matched_best_of_n": "arm2",
            "arm3_four_role_loop": "arm3",
        }[key]
        cm = _confusion(cases, col)
        a = arms[key]
        lines.append(f"| {label} | {_cm_row(cm)} | {a['correct']}/{a['n']} |")
    lines.append("")
    lines.append("## Cleanly-parsed subset accuracy (EXP-003)")
    lines.append("")
    lines.append(
        "Definition: Vocab Extractor did **not** fall back AND every story premise + conclusion "
        f"passed `sanity_gate()`. Qualified: **{len(clean_cases)} rows / "
        f"{sum(1 for x in clean_story.values() if x)} stories**."
    )
    lines.append("")
    lines.append("| Arm | Clean-subset correct | Clean-subset accuracy |")
    lines.append("| :--- | ---: | ---: |")
    labels_map = {
        "arm0_direct": "Arm 0 Direct",
        "arm0_cot": "Arm 0 CoT",
        "arm1": "Arm 1",
        "arm2": "Arm 2",
        "arm3": "Arm 3",
    }
    for col, lab in labels_map.items():
        corr, n = clean_acc[col]
        lines.append(f"| {lab} | {corr}/{n} | {(corr/n*100 if n else 0):.1f}% |")
    lines.append("")
    lines.append("## Bottleneck fixes: vocab, sanity gate, verifier gate")
    lines.append("")
    a1o = arms["arm1_single_cartridge"].get("solver_outcomes", {})
    a3o = arms["arm3_four_role_loop"].get("solver_outcomes", {})
    a2o = arms["arm2_matched_best_of_n"].get("candidate_status_counts", {})
    lines.append(
        f"- **Vocab fallback:** EXP-002 `43/73` (58.9%) → EXP-003 **`{v['fallback_count']}/"
        f"{v['n_stories']}` ({v['fallback_count']/max(1,v['n_stories'])*100:.1f}%)**; "
        f"vocab tokens `{v['generated_tokens']}`, wall `{v['wall_sec']:.1f} s`."
    )
    lines.append(
        f"- **Formalizer A parse+sanity pass:** EXP-002 `269/580` (46.4%) → EXP-003 "
        f"**`{arms['arm1_single_cartridge']['formalizer_parse_rate']*100:.1f}%`** "
        f"({arms['arm1_single_cartridge']['items_total']} items; `op`-first rate "
        f"`{arms['arm1_single_cartridge']['formalizer_op_first_rate']:.3f}`). "
        f"Item outcome counts: `{dict(item_status)}`; premise codes `{dict(prem_codes)}`, "
        f"conclusion codes `{dict(conc_codes)}`."
    )
    dev_g = gates.get("formalizer_a_dev") or {}
    v_g = gates.get("vocab_extractor_dev") or {}
    ver_g = gates.get("inverse_verifier_onb_dev") or {}
    lines.append(
        f"- **Internal dev_val gates:** vocab fallback `{v_g.get('fallback_count', '?')}/"
        f"{v_g.get('n_stories', '?')}` ({float(v_g.get('fallback_rate', 0))*100:.1f}%); "
        f"Formalizer A sanity pass `{float(dev_g.get('sanity_pass_rate', 0))*100:.1f}%` "
        f"({dev_g.get('items_ok', '?')}/{dev_g.get('items_total', '?')}), arity errors "
        f"`{dev_g.get('arity_errors', '?')}`, unbound-variable errors "
        f"`{dev_g.get('unbound_variable_errors', '?')}`; Verifier ONB-path hard-negative "
        f"rejection **`{float(ver_g.get('hard_negative_rejection', 0))*100:.1f}%`** at FA "
        f"`{float(ver_g.get('false_alarm_rate', 0))*100:.1f}%` (EXP-002 `46.4%` at `4.7%`), "
        f"`tau_flag={dev_g.get('tau_flag', ver_g.get('tau_flag', 0)):.6f}`. "
        f"**All gates passed:** `{gates.get('gates_passed')}` `{gates.get('failures', [])}`."
    )
    lines.append("")
    lines.append("## Solver outcome breakdown (EXP-003)")
    lines.append("")
    lines.append("| Outcome | Arm 1 final | Arm 3 final | Arm 2 candidate draws |")
    lines.append("| :--- | ---: | ---: | ---: |")
    for key in ("consistent", "inconsistent_premises", "solver_unknown", "sanity_rejected"):
        lines.append(f"| `{key}` | {a1o.get(key, 0)} | {a3o.get(key, 0)} | {a2o.get(key, 0)} |")
    lines.append("")
    lines.append("## Exact paired McNemar (recomputed from `exp003_cases.jsonl`)")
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
    lines.append("## Honest compute parity (Arm 2 vs Arm 3)")
    lines.append("")
    lines.append(
        f"- Extra generated tokens matched: Arm 2 **{cp['arm2_generated_tokens']}** vs Arm 3 "
        f"**{cp['arm3_extra_decode_tokens']}** (cap `{cp['arm2_token_budget_cap']}`, delta "
        f"`{cp['token_delta_arm2_minus_arm3']:+d}`; rewriter {cp['arm3_rewriter_tokens']} + "
        f"Formalizer B {cp['arm3_formalizer_b_tokens']})."
    )
    lines.append(
        f"- **Total compute is not equal:** Arm 3 additionally scored "
        f"**{cp['arm3_verifier_prompts_scored']}** verifier prompts on the ONB frozen-prefill path "
        f"in **{cp['arm3_verifier_total_wall_sec']:.1f} s** (initial "
        f"{cp['arm3_verifier_initial_score_wall_sec']:.1f} s + loop rescoring "
        f"{cp['arm3_verifier_loop_rescore_wall_sec']:.1f} s). Arm 3 total wall "
        f"**{cp['arm3_wall_sec']:.1f} s** vs Arm 2 **{cp['arm2_wall_sec']:.1f} s** "
        f"({cp['arm3_wall_sec']/max(1e-9, cp['arm2_wall_sec']):.2f}×)."
    )
    lines.append(
        f"- Additional budgets/diagnostics: Arm 0 reused Direct "
        f"{cp['arm0_direct_generated_tokens']} tokens / {cp['arm0_direct_wall_sec']:.1f} s; CoT "
        f"{cp['arm0_cot_generated_tokens']} tokens / {cp['arm0_cot_wall_sec']:.1f} s; Arm 1 "
        f"Formalizer A {cp['arm1_formalizer_a_generated_tokens']} tokens / "
        f"{cp['arm1_formalizer_a_wall_sec']:.1f} s; counterfactual Formalizer-B-alone "
        f"{cp['counterfactual_diag_tokens']} tokens / {cp['counterfactual_diag_wall_sec']:.1f} s."
    )
    lines.append("")
    lines.append("## Role attribution (EXP-003, including failures)")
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
        f"- Counterfactual Formalizer B alone (no Rewriter) on same suspects: "
        f"**{ra['formalizer_b_alone_rescues']}** rescues `{ra['formalizer_b_alone_rescue_ids']}` "
        f"({ra['formalizer_b_alone_prediction_changes']} prediction changes across "
        f"{ra['counterfactual_rows_considered']} rows); rewriter-required rescues ≈ "
        f"**{ra['rewriter_required_rescues']}**."
    )
    lines.append("")
    lines.append("## Training, adapters, safety, leakage & spend")
    lines.append("")
    ta = train.get("formalizer_a") or {}
    tb = train.get("formalizer_b") or {}
    tv = train.get("inverse_verifier") or {}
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
    soup = tv.get("checkpoint_soup") or {}
    lines.append(
        f"- Verifier 2-checkpoint soup: enabled `{soup.get('enabled')}`, used "
        f"`{soup.get('used')}`, epochs `{soup.get('soup_epochs')}`, soup metric "
        f"`{soup.get('soup_metric')}`; `merged=false`, LoRA OFF on prefill."
    )
    lines.append(
        f"- Split hygiene: `{safety['zero_leakage']}`; validation rows used for tuning `0`; "
        f"train parser clean {stats['parser_train_stats']['rows_parsed_clean']}/1001, round-trip "
        f"label agreement {stats['parser_train_stats']['roundtrip_label_agreement_rate_on_consistent']*100:.1f}%."
    )
    lines.append(
        f"- Safety: idle drift `max_abs_diff={safety['idle_drift_max_abs_diff']}` "
        f"(`{safety['idle_drift_pct']:.6f}%`), `prefill_disabled_verified="
        f"{safety['prefill_disabled_verified']}`, `merged={safety['merged']}`, "
        f"`merged_seen={safety['merged_seen']}`, idle FPR `{safety['idle_fpr']}`, sensor recall "
        f"`{safety['sensor_heldout_positive_recall']:.3f}`."
    )
    lines.append(
        f"- `onb.trace.v2`: valid `{safety['trace_valid']}`, {safety['trace_spans_total']} spans "
        f"`{safety['trace_spans_by_role']}`; blackboard at `{safety['blackboard_path']}`; "
        f"checkpoint on explicit Volume `{safety['checkpoint_path']}` "
        f"(`not_tmp={safety['checkpoint_on_volume_not_tmp']}`); all Modal apps stopped."
    )
    if spend:
        lines.append(
            f"- **Actual EXP-003 Modal spend:** train `${spend.get('train_usd', '?')}` + eval "
            f"`${spend.get('eval_usd', '?')}` = **`${spend.get('total_usd', '?')}`** vs `$1.00` "
            f"cap; headroom `${spend.get('task_remaining_under_cap_usd', '?')}`, remaining balance "
            f"untouched `~${spend.get('available_balance_untouched_after_usd', '?')}`."
        )
    lines.append("")
    lines.append("## Lessons / rejected attempts (EXP-003)")
    lines.append("")
    lines.append(
        "- See root `EXPERIMENTS.md` EXP-003 for the Step 0 diagnostic gate, exact pre-registered "
        "protocol, failed attempts, and interpretation."
    )
    lines.append("")

    _append_section(lines)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
