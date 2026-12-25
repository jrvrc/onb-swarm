#!/usr/bin/env python3
"""EXP-003 Step 0: local diagnostic gate on saved EXP-002 raw validation artifacts.

Reads the frozen EXP-002 artifacts under experiments/folio_loop/artifacts/
(never modifies them) and writes experiments/folio_loop/exp003_diagnostic.json.

Computes:
  * 3-class confusion matrices (True / False / Uncertain) for all 5 arms
  * cleanly-parsed subset accuracy (Vocab did not fall back AND every premise
    + conclusion passed sanity_gate())
  * exact breakdown of all rejected / 580 items (arity vs unbound vs parse vs
    out-of-vocab vs depth)
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from onb_swarm.fol_compiler import FolPolicy, normalize_vocab, sanity_gate  # noqa: E402

ART = REPO_ROOT / "experiments" / "folio_loop" / "artifacts"
OUT = REPO_ROOT / "experiments" / "folio_loop" / "exp003_diagnostic.json"
ORDER = ["True", "False", "Uncertain"]


def main() -> None:
    cases = [json.loads(line) for line in (ART / "cases.jsonl").read_text().splitlines() if line.strip()]
    arm1 = json.loads((ART / "arm1.json").read_text())
    vocab_raw = json.loads((ART / "vocab_extraction.json").read_text())
    fallback = {str(sid): bool(v.get("fallback_used")) for sid, v in vocab_raw["stories"].items()}

    cols = {
        "arm0_direct": "arm0_direct",
        "arm0_cot": "arm0_cot",
        "arm1_single_cartridge": "arm1",
        "arm2_matched_best_of_n": "arm2",
        "arm3_four_role_loop": "arm3",
    }
    confusions: dict[str, dict[str, dict[str, int]]] = {}
    arm_summary: dict[str, dict[str, object]] = {}
    for name, col in cols.items():
        cm = {g: {p: 0 for p in ORDER} for g in ORDER}
        for c in cases:
            cm[c["gold_label"]][c[col]] += 1
        confusions[name] = cm
        corr = sum(cm[g][g] for g in ORDER)
        arm_summary[name] = {
            "n": len(cases),
            "correct": corr,
            "accuracy": corr / len(cases),
            "pred_counts": {p: sum(cm[g][p] for g in ORDER) for p in ORDER},
        }

    # Re-run sanity_gate over every stored premise + conclusion AST. Arm 1's
    # premises_parse_errors entries tagged "sanity_rejected:<code>" had ASTs set
    # to None after rejection, so the code is the only surviving detail.
    item_status = collections.Counter()
    first_code = collections.Counter()
    code_multi = collections.Counter()
    parse_tags = collections.Counter()
    premise_codes = collections.Counter()
    conclusion_codes = collections.Counter()
    row_clean: dict[str, bool] = {}
    story_clean: dict[str, bool] = {}
    clean_items_by_story: dict[str, bool] = {}
    pol = FolPolicy()

    for sid, story in arm1["stories"].items():
        sid = str(sid)
        vocab = normalize_vocab(story["vocab"])
        prem_ok = []
        for ast, perr in zip(story["premises_asts"], story["premises_parse_errors"]):
            if ast is None:
                tag = str(perr) if perr is not None else "missing_ast"
                parse_tags[tag] += 1
                if perr is not None and str(perr).startswith("sanity_rejected:"):
                    code = str(perr).split(":", 1)[1]
                    item_status["sanity:" + code] += 1
                    first_code[code] += 1
                    code_multi[code] += 1
                    premise_codes[code] += 1
                else:
                    item_status["parse_or_missing"] += 1
                    first_code[tag] += 1
                    premise_codes[tag] += 1
                prem_ok.append(False)
                continue
            gate = sanity_gate(ast, vocab, policy=pol)
            if gate["ok"]:
                item_status["ok"] += 1
                prem_ok.append(True)
            else:
                codes = [e["code"] for e in gate["errors"]]
                first_code[codes[0] if codes else "unknown"] += 1
                for cd in codes:
                    code_multi[cd] += 1
                    premise_codes[cd] += 1
                item_status["sanity:" + (codes[0] if codes else "unknown")] += 1
                prem_ok.append(False)
        all_prem_ok = all(prem_ok)
        story_rows_ok = True
        for row in story["rows"]:
            ast = row.get("conclusion_ast")
            cerr = row.get("conclusion_parse_error")
            eid = str(row["example_id"])
            if ast is None:
                tag = str(cerr) if cerr is not None else "missing_ast"
                parse_tags[tag] += 1
                if cerr is not None and str(cerr).startswith("sanity_rejected:"):
                    code = str(cerr).split(":", 1)[1]
                    item_status["sanity:" + code] += 1
                    first_code[code] += 1
                    code_multi[code] += 1
                    conclusion_codes[code] += 1
                else:
                    item_status["parse_or_missing"] += 1
                    first_code[tag] += 1
                    conclusion_codes[tag] += 1
                row_clean[eid] = False
                story_rows_ok = False
                continue
            gate = sanity_gate(ast, vocab, policy=pol)
            if gate["ok"]:
                item_status["ok"] += 1
                good = all_prem_ok and not fallback.get(sid, True)
                row_clean[eid] = good
                if not good:
                    story_rows_ok = False
            else:
                codes = [e["code"] for e in gate["errors"]]
                first_code[codes[0] if codes else "unknown"] += 1
                for cd in codes:
                    code_multi[cd] += 1
                    conclusion_codes[cd] += 1
                item_status["sanity:" + (codes[0] if codes else "unknown")] += 1
                row_clean[eid] = False
                story_rows_ok = False
        clean_items_by_story[sid] = all_prem_ok and story_rows_ok
        story_clean[sid] = clean_items_by_story[sid] and not fallback.get(sid, True)

    clean_rows = [c for c in cases if row_clean.get(str(c["example_id"]), False)]
    clean_summary = {}
    for name, col in cols.items():
        corr = sum(1 for c in clean_rows if c[col] == c["gold_label"])
        clean_summary[name] = {
            "correct": corr,
            "n": len(clean_rows),
            "accuracy": (corr / len(clean_rows)) if clean_rows else None,
        }

    # Auxiliary subsets for interpretation.
    all_items_ok_rows = [
        c for c in cases if clean_items_by_story.get(str(c["story_id"]), False)
    ]
    # story_id in cases.jsonl was serialized as string "None"? check by mapping example_id
    eid_story = {}
    for sid, story in arm1["stories"].items():
        for row in story["rows"]:
            eid_story[str(row["example_id"])] = str(sid)
    all_items_ok_rows = [
        c for c in cases if clean_items_by_story.get(eid_story.get(str(c["example_id"]), ""), False)
    ]
    aux = {}
    for name, col in cols.items():
        corr = sum(1 for c in all_items_ok_rows if c[col] == c["gold_label"])
        aux[name] = {
            "correct": corr,
            "n": len(all_items_ok_rows),
            "accuracy": (corr / len(all_items_ok_rows)) if all_items_ok_rows else None,
        }

    out = {
        "schema": "onb.exp003_diagnostic.v1",
        "source": "EXP-002 artifacts (read-only)",
        "n_rows": len(cases),
        "n_stories": len(arm1["stories"]),
        "vocab_fallback_stories": sum(fallback.values()),
        "confusion_matrices": confusions,
        "arm_summary": arm_summary,
        "items_total": sum(item_status.values()),
        "item_status_counts": dict(item_status),
        "rejected_first_code_counts": dict(first_code),
        "error_code_multi_counts": dict(code_multi),
        "premise_code_counts": dict(premise_codes),
        "conclusion_code_counts": dict(conclusion_codes),
        "parse_tags": dict(parse_tags),
        "cleanly_parsed_subset": {
            "definition": "Vocab did NOT fall back AND every premise + conclusion passed sanity_gate()",
            "n_rows": len(clean_rows),
            "n_stories": sum(1 for v in story_clean.values() if v),
            "example_ids": [c["example_id"] for c in clean_rows],
            "arms": clean_summary,
        },
        "all_items_sanity_ok_subset_aux": {
            "definition": "every premise + conclusion passed sanity_gate() (vocab fallback ignored)",
            "n_rows": len(all_items_ok_rows),
            "arms": aux,
        },
        "arm1_status_counts": dict(collections.Counter(c["arm1_status"] for c in cases)),
        "arm3_status_counts": dict(collections.Counter(c["arm3_status"] for c in cases)),
    }
    OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    for name, s in arm_summary.items():
        print(f"{name}: {s['correct']}/{s['n']} {s['accuracy']*100:.1f}% preds={s['pred_counts']}")
    print("item status:", dict(item_status))
    print("first code:", dict(first_code))
    print("premise:", dict(premise_codes), "conclusion:", dict(conclusion_codes))
    print("clean subset:", len(clean_rows), "rows", clean_summary)
    print("all-items-sanity-ok aux:", len(all_items_ok_rows), "rows", aux)


if __name__ == "__main__":
    main()
