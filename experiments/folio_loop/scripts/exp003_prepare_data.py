#!/usr/bin/env python
"""EXP-003: prepare zero-leakage FOLIO v2 train/dev/synthetic data (exp003_* files).

Local CPU only ($0.00 GPU).  Loads ``tasksource/folio`` (train 1,001 rows /
340 stories; validation 203 rows / 73 stories), parses the gold train FOL
annotations into the safe JSON AST (training-label preparation only), holds out
~120 train rows as story-disjoint internal ``dev_val``, generates deterministic
synthetic FOL examples and balanced verifier pairs, and asserts zero overlap
with the held-out validation split.
"""

from __future__ import annotations

import collections
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
EXP_ROOT = REPO_ROOT / "experiments" / "folio_loop"
DATA_DIR = EXP_ROOT / "data"
POLICY_DB = EXP_ROOT / "policy" / "folio_policy.db"

from onb_swarm.fol_compiler import (  # noqa: E402
    STATUS_CONSISTENT,
    collect_story_vocab,
    ensure_policy_db,
    parse_fol_row,
    sanity_gate,
    solve_fol,
)
from experiments.folio_loop.folio_data import (  # noqa: E402
    FOLIO_DATASET,
    PREPARED_SCHEMA,
    SPLIT_SEED,
    SYNTH_A_SEED,
    SYNTH_B_SEED,
    TRAIN_SEED,
    VERIFIER_SEED,
    generate_synthetic,
    norm_text,
    sample_verifier_pairs,
    sha_text,
    synthetic_stats,
)


def _split_stories(
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    target_dev_rows: int = 120,
) -> tuple[set, set]:
    counts = collections.Counter(int(r["story_id"]) for r in rows)
    stories = sorted(counts)
    rng = random.Random(seed)
    rng.shuffle(stories)
    dev: set = set()
    n = 0
    for sid in stories:
        if n >= target_dev_rows:
            break
        dev.add(sid)
        n += counts[sid]
    train = set(stories) - dev
    return train, dev


def main() -> int:
    t0 = time.time()
    from datasets import load_dataset

    ds = load_dataset(FOLIO_DATASET)
    train_ds = ds["train"]
    val_ds = ds["validation"]
    train_rows = [dict(r) for r in train_ds]
    val_rows = [dict(r) for r in val_ds]
    assert len(train_rows) == 1001, len(train_rows)
    assert len(val_rows) == 203, len(val_rows)

    # ---- label balance + split hygiene ----
    val_stories = {int(r["story_id"]) for r in val_rows}
    train_stories = {int(r["story_id"]) for r in train_rows}
    assert val_stories.isdisjoint(train_stories), "story_id overlap train/val"
    val_premises = {norm_text(r["premises"]) for r in val_rows}
    val_conclusions = {norm_text(r["conclusion"]) for r in val_rows}
    val_premise_lines = {
        norm_text(line)
        for r in val_rows
        for line in str(r["premises"]).splitlines()
        if line.strip()
    }
    val_conclusion_lines = {
        norm_text(r["conclusion"]) for r in val_rows
    }
    val_all_sentences = val_premise_lines | val_conclusion_lines | val_premises | val_conclusions
    exact_prem_overlap = len({str(r["premises"]) for r in train_rows} & {str(r["premises"]) for r in val_rows})
    norm_prem_overlap = len({norm_text(r["premises"]) for r in train_rows} & val_premises)
    exact_concl_overlap = len({str(r["conclusion"]) for r in train_rows} & {str(r["conclusion"]) for r in val_rows})
    norm_concl_overlap = len({norm_text(r["conclusion"]) for r in train_rows} & val_conclusions)
    assert exact_prem_overlap == 0 and exact_concl_overlap == 0
    assert norm_prem_overlap == 0 and norm_concl_overlap == 0

    # ---- parse train gold FOL labels (training labels only) ----
    parsed_by_story: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
    parse_error_rows: collections.Counter = collections.Counter()
    parse_error_lines: collections.Counter = collections.Counter()
    parsed_rows = 0
    skipped_rows = 0
    dropped_val_sentence_overlap_rows = 0
    roundtrip_statuses: collections.Counter = collections.Counter()
    roundtrip_labels: collections.Counter = collections.Counter()
    roundtrip_agree = 0
    roundtrip_consistent = 0
    for row in train_rows:
        pr = parse_fol_row(row)
        if not pr["ok"]:
            skipped_rows += 1
            codes = sorted({str(e.get("code", "?")) for e in pr["errors"]})
            if not codes:
                codes = ["unknown"]
            parse_error_rows[codes[0]] += 1
            for e in pr["errors"]:
                parse_error_lines[str(e.get("code", "?"))] += 1
            continue
        parsed_rows += 1
        res = solve_fol(pr["premises"], pr["conclusion"], pr["vocab"])
        roundtrip_statuses[str(res["status"])] += 1
        roundtrip_labels[str(res.get("label"))] += 1
        if res["status"] == STATUS_CONSISTENT:
            roundtrip_consistent += 1
            if res.get("label") == row["label"]:
                roundtrip_agree += 1
        row_lines = [
            norm_text(line)
            for line in str(row["premises"]).splitlines()
            if line.strip()
        ]
        if (
            norm_text(row["conclusion"]) in val_all_sentences
            or any(line in val_all_sentences for line in row_lines)
        ):
            # Strict sentence-level hygiene: drop any parsed train row sharing
            # even a generic premise line with a validation row.  (Story ids
            # are already disjoint; this removes rare repeated axioms.)
            dropped_val_sentence_overlap_rows += 1
            continue
        sid = int(row["story_id"])
        parsed_by_story[sid].append(
            {
                "example_id": int(row["example_id"]),
                "story_id": sid,
                "premises_lines": [
                    line.strip()
                    for line in str(row["premises"]).splitlines()
                    if line.strip()
                ],
                "conclusion": str(row["conclusion"]).strip(),
                "label": str(row["label"]),
                "ast_premises": pr["premises"],
                "ast_conclusion": pr["conclusion"],
                "row_vocab": pr["vocab"],
                "row_solve_status": str(res["status"]),
                "row_solve_label": res.get("label"),
            }
        )

    # ---- story-grouped train / internal dev_val split ----
    filtered_train_rows = [
        r
        for r in train_rows
        if int(r["story_id"]) in parsed_by_story
    ]
    train_story_set, dev_story_set = _split_stories(
        filtered_train_rows, seed=SPLIT_SEED, target_dev_rows=120
    )
    # Only keep stories that have at least one clean parsed row.
    train_story_set &= set(parsed_by_story)
    dev_story_set &= set(parsed_by_story)
    assert train_story_set.isdisjoint(dev_story_set)
    assert (train_story_set | dev_story_set).isdisjoint(val_stories)

    # Story vocabularies from all clean parsed FOL formulas in each story.
    story_vocabs: Dict[str, Any] = {}
    story_formulas: Dict[int, List[Mapping[str, Any]]] = collections.defaultdict(list)
    for sid, rows in parsed_by_story.items():
        for r in rows:
            story_formulas[sid].extend(r["ast_premises"])
            story_formulas[sid].append(r["ast_conclusion"])
    for sid, formulas in story_formulas.items():
        story_vocabs[str(sid)] = collect_story_vocab(formulas)

    def _build_formalizer_items(story_ids: set) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        items: List[Dict[str, Any]] = []
        rows_flat: List[Dict[str, Any]] = []
        pos_items: List[Dict[str, Any]] = []
        seen_pos: set = set()
        seen_prem: set = set()
        for sid in sorted(story_ids):
            rows = parsed_by_story.get(sid) or []
            if not rows:
                continue
            for r in rows:
                row_clean = {
                    "example_id": r["example_id"],
                    "story_id": sid,
                    "label": r["label"],
                    "premises_lines": r["premises_lines"],
                    "conclusion": r["conclusion"],
                    "ast_premises": r["ast_premises"],
                    "ast_conclusion": r["ast_conclusion"],
                    "row_solve_status": r["row_solve_status"],
                    "row_solve_label": r["row_solve_label"],
                }
                rows_flat.append(row_clean)
                for line, ast in zip(r["premises_lines"], r["ast_premises"]):
                    key = (sid, norm_text(line), json.dumps(ast, sort_keys=True))
                    if key not in seen_prem:
                        seen_prem.add(key)
                        items.append(
                            {
                                "sentence": line,
                                "ast": ast,
                                "story_id": sid,
                                "kind": "premise",
                                "example_id": r["example_id"],
                            }
                        )
                    pkey = (sid, norm_text(line), json.dumps(ast, sort_keys=True))
                    if pkey not in seen_pos:
                        seen_pos.add(pkey)
                        pos_items.append(
                            {
                                "sentence": line,
                                "ast": ast,
                                "story_id": sid,
                                "kind": "premise",
                            }
                        )
                ckey = (sid, norm_text(r["conclusion"]), json.dumps(r["ast_conclusion"], sort_keys=True))
                items.append(
                    {
                        "sentence": r["conclusion"],
                        "ast": r["ast_conclusion"],
                        "story_id": sid,
                        "kind": "conclusion",
                        "example_id": r["example_id"],
                    }
                )
                if ckey not in seen_pos:
                    seen_pos.add(ckey)
                    pos_items.append(
                        {
                            "sentence": r["conclusion"],
                            "ast": r["ast_conclusion"],
                            "story_id": sid,
                            "kind": "conclusion",
                        }
                    )
        return items, rows_flat, pos_items

    train_items, train_rows_clean, train_pos_items = _build_formalizer_items(train_story_set)
    dev_items, dev_rows_clean, dev_pos_items = _build_formalizer_items(dev_story_set)

    # ---- synthetic examples (strictly zero overlap with validation) ----
    synth_a = generate_synthetic(2000, seed=SYNTH_A_SEED, diversity="base")
    synth_b = generate_synthetic(2400, seed=SYNTH_B_SEED, diversity="high")
    val_texts = val_all_sentences
    for name, pool in (("synth_a", synth_a), ("synth_b", synth_b)):
        overlap = sum(1 for ex in pool if norm_text(ex["sentence"]) in val_texts)
        assert overlap == 0, f"{name} sentence overlap with validation: {overlap}"

    # ---- verifier train/dev pairs (story-disjoint from validation) ----
    # Stronger EXP-003 verifier: mix all real train lines with diverse
    # synthetic positives, then 50/50 gold YES + hard-negative NO mutations.
    verifier_pos_pool = list(train_pos_items)
    for ex in synth_a + synth_b:
        verifier_pos_pool.append(
            {
                "sentence": ex["sentence"],
                "ast": ex["ast"],
                "vocab": ex["vocab"],
                "kind": "synthetic",
            }
        )
    # Attach vocab for real items; synthetic items already carry it.
    for p in verifier_pos_pool:
        if "vocab" not in p:
            p["vocab"] = story_vocabs[str(p["story_id"])]
    # Give synthetic items a pseudo story id and expose their vocab lookup.
    synth_lookup = {}
    for i, p in enumerate(verifier_pos_pool):
        if "story_id" not in p:
            p["story_id"] = f"synth_{i}"
        if str(p["story_id"]).startswith("synth_"):
            synth_lookup[str(p["story_id"])] = p["vocab"]
    story_vocabs.update(synth_lookup)
    verifier_train_pairs, verifier_train_stats = sample_verifier_pairs(
        verifier_pos_pool,
        target_pos=3500,
        target_neg=3500,
        seed=VERIFIER_SEED,
    )
    with_vocab_train = []
    for pair in verifier_train_pairs:
        p = dict(pair)
        p["vocab"] = story_vocabs[str(p["story_id"])]
        with_vocab_train.append(p)

    for p in dev_pos_items:
        p["vocab"] = story_vocabs[str(p["story_id"])]
    dev_target_pos = min(500, len(dev_pos_items))
    dev_target_neg = dev_target_pos
    verifier_dev_pairs, verifier_dev_stats = sample_verifier_pairs(
        dev_pos_items,
        target_pos=dev_target_pos,
        target_neg=dev_target_neg,
        seed=VERIFIER_SEED + 1,
    )
    with_vocab_dev = []
    for pair in verifier_dev_pairs:
        p = dict(pair)
        p["vocab"] = story_vocabs[str(p["story_id"])]
        with_vocab_dev.append(p)

    # Assert zero validation leakage for every generated item/pair.
    def _check_leak(name: str, items: Sequence[Mapping[str, Any]]) -> int:
        hits = 0
        for it in items:
            s = norm_text(it.get("sentence", ""))
            if s and (s in val_premise_lines or s in val_conclusion_lines):
                hits += 1
        assert hits == 0, f"{name} overlaps validation sentences: {hits}"
        return hits

    leak_checks = {
        "train_item_val_overlap": _check_leak("train_items", train_items),
        "dev_item_val_overlap": _check_leak("dev_items", dev_items),
        "verifier_train_val_overlap": _check_leak("verifier_train", with_vocab_train),
        "verifier_dev_val_overlap": _check_leak("verifier_dev", with_vocab_dev),
        "synth_a_val_overlap": _check_leak("synth_a", synth_a),
        "synth_b_val_overlap": _check_leak("synth_b", synth_b),
    }
    # Explicit story/premise/conclusion overlap against validation.
    dev_story_overlap_val = len(dev_story_set & val_stories)
    train_story_overlap_val = len(train_story_set & val_stories)
    dev_concl_overlap_val = len(
        {norm_text(r["conclusion"]) for r in dev_rows_clean} & val_conclusions
    )
    dev_line_overlap_val = sum(
        1
        for r in dev_rows_clean
        if norm_text(r["conclusion"]) in val_all_sentences
        or any(norm_text(l) in val_all_sentences for l in r["premises_lines"])
    )
    train_line_overlap_val = sum(
        1
        for r in train_rows_clean
        if norm_text(r["conclusion"]) in val_all_sentences
        or any(norm_text(l) in val_all_sentences for l in r["premises_lines"])
    )
    assert dev_story_overlap_val == 0 and train_story_overlap_val == 0
    assert dev_concl_overlap_val == 0
    assert dev_line_overlap_val == 0 and train_line_overlap_val == 0

    dev_row_count = len(dev_rows_clean)
    train_row_count = len(train_rows_clean)

    # Internal dev_val story inputs for the mandatory EXP-003 training gates
    # (Vocab Extractor fallback <= 10% and Formalizer A sanity pass >= 92%).
    dev_story_inputs = []
    for sid in sorted(dev_story_set):
        rows = [r for r in dev_rows_clean if int(r["story_id"]) == int(sid)]
        if not rows:
            continue
        dev_story_inputs.append(
            {
                "story_id": int(sid),
                "premises_lines": list(rows[0]["premises_lines"]),
                "conclusions": [r["conclusion"] for r in rows],
                "n_rows": len(rows),
            }
        )

    stats = {
        "dataset": FOLIO_DATASET,
        "split_seed": int(SPLIT_SEED),
        "label_balance": {
            "train": dict(collections.Counter(str(r["label"]) for r in train_rows)),
            "validation": dict(collections.Counter(str(r["label"]) for r in val_rows)),
        },
        "story_counts": {
            "train_total": len(train_stories),
            "validation_total": len(val_stories),
            "story_overlap_train_val": len(train_stories & val_stories),
            "train_split_stories": len(train_story_set),
            "dev_val_stories": len(dev_story_set),
            "train_split_rows": int(train_row_count),
            "dev_val_rows": int(dev_row_count),
            "target_dev_val_rows": 120,
        },
        "overlap_vs_validation": {
            "exact_premises": int(exact_prem_overlap),
            "normalized_premises": int(norm_prem_overlap),
            "exact_conclusions": int(exact_concl_overlap),
            "normalized_conclusions": int(norm_concl_overlap),
            "train_story_ids": int(train_story_overlap_val),
            "dev_val_story_ids": int(dev_story_overlap_val),
            "dev_val_conclusions": int(dev_concl_overlap_val),
            "dev_val_rows_any_sentence": int(dev_line_overlap_val),
            "train_rows_any_sentence": int(train_line_overlap_val),
            "dropped_train_rows_due_val_sentence_overlap": int(
                dropped_val_sentence_overlap_rows
            ),
            **leak_checks,
        },
        "parser_train_stats": {
            "rows_total": 1001,
            "rows_parsed_clean": int(parsed_rows),
            "rows_skipped": int(skipped_rows),
            "rows_dropped_val_sentence_overlap": int(dropped_val_sentence_overlap_rows),
            "row_error_first_code": dict(parse_error_rows),
            "line_error_codes": dict(parse_error_lines),
            "z3_statuses": dict(roundtrip_statuses),
            "z3_labels": dict(roundtrip_labels),
            "roundtrip_consistent_rows": int(roundtrip_consistent),
            "roundtrip_label_agreement": int(roundtrip_agree),
            "roundtrip_label_agreement_rate_on_consistent": (
                roundtrip_agree / roundtrip_consistent if roundtrip_consistent else 0.0
            ),
        },
        "formalizer_train_items": len(train_items),
        "formalizer_dev_items": len(dev_items),
        "synth_a": synthetic_stats(synth_a),
        "synth_b": synthetic_stats(synth_b),
        "atom_format": "atom1/atom2 (arity-split, quantifier-scoped)",
        "dev_val_stories_for_gate": len(dev_story_inputs),
        "verifier_train": verifier_train_stats,
        "verifier_dev": verifier_dev_stats,
        "unique_train_story_vocab_predicates": len(
            {p["name"] for sid in train_story_set for p in story_vocabs[str(sid)]["predicates"]}
        ),
        "unique_dev_story_vocab_predicates": len(
            {p["name"] for sid in dev_story_set for p in story_vocabs[str(sid)]["predicates"]}
        ),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (EXP_ROOT / "policy").mkdir(parents=True, exist_ok=True)
    ensure_policy_db(POLICY_DB)

    prepared = {
        "schema": "onb.folio_prepared.v2_exp003",
        "stats": stats,
        "story_vocabs": story_vocabs,
        "dev_story_inputs": dev_story_inputs,
        "train_items": train_items,
        "dev_items": dev_items,
        "synth_a": synth_a,
        "synth_b": synth_b,
        "verifier_train_pairs": with_vocab_train,
        "verifier_dev_pairs": with_vocab_dev,
    }
    (DATA_DIR / "exp003_prepared_v2.json").write_text(
        json.dumps(prepared, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    # Validation inputs contain NO gold FOL fields; labels are a separate file
    # loaded only after predictions are completed.
    val_inputs = [
        {
            "example_id": int(r["example_id"]),
            "story_id": int(r["story_id"]),
            "premises_lines": [
                line.strip()
                for line in str(r["premises"]).splitlines()
                if line.strip()
            ],
            "conclusion": str(r["conclusion"]).strip(),
        }
        for r in val_rows
    ]
    val_labels = {str(int(r["example_id"])): str(r["label"]) for r in val_rows}
    (DATA_DIR / "exp003_validation_inputs.json").write_text(
        json.dumps(val_inputs, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (DATA_DIR / "exp003_validation_labels.json").write_text(
        json.dumps(val_labels, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (DATA_DIR / "exp003_prepare_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
