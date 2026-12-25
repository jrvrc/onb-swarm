"""Scoring/parsing helpers for the EXP-005 Dory2.0 FOLIO evaluation."""

from __future__ import annotations

import collections
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


def parse_ast_text(
    text: str, vocab: Mapping[str, Any]
) -> Tuple[Optional[Dict[str, Any]], Optional[str], List[Dict[str, Any]]]:
    """Parse a Dory2 JSON output through canonical_node + sanity_gate."""
    import json

    from onb_swarm.fol_compiler import canonical_node, sanity_gate

    try:
        obj = json.loads(str(text or ""))
    except Exception as exc:
        return None, f"json_parse_error:{type(exc).__name__}", []
    if not isinstance(obj, Mapping):
        return None, "json_not_object", []
    try:
        node = canonical_node(obj)
    except Exception as exc:
        return None, f"canonical_error:{str(exc)[:100]}", []
    gate = sanity_gate(node, vocab)
    if not gate["ok"]:
        errors = list(gate.get("errors") or [])
        code = str((errors or [{}])[0].get("code", "sanity_rejected"))
        return None, f"sanity_rejected:{code}", errors
    return node, None, []


def metric_block(preds: Mapping[str, str], golds: Mapping[str, str]) -> Dict[str, Any]:
    ids = sorted(golds)
    n = len(ids)
    correct = sum(1 for i in ids if preds.get(i) == golds[i])
    labels = ("True", "False", "Uncertain")
    per_class = {}
    for label in labels:
        tp = sum(1 for i in ids if preds.get(i) == label and golds[i] == label)
        fp = sum(1 for i in ids if preds.get(i) == label and golds[i] != label)
        fn = sum(1 for i in ids if preds.get(i) != label and golds[i] == label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(1 for i in ids if golds[i] == label),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    confusion = {
        g: {p: sum(1 for i in ids if golds[i] == g and preds.get(i) == p) for p in labels}
        for g in labels
    }
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n if n else 0.0,
        "per_class_f1": {k: v["f1"] for k, v in per_class.items()},
        "macro_f1": sum(v["f1"] for v in per_class.values()) / 3.0,
        "per_class": per_class,
        "confusion": confusion,
    }


def z3_precision(preds: Mapping[str, str], golds: Mapping[str, str], statuses: Mapping[str, str]) -> Dict[str, Any]:
    """Precision of Z3-consistent True/False calls vs gold labels."""
    out: Dict[str, Any] = {}
    for label in ("True", "False"):
        cols = [
            eid
            for eid in golds
            if preds.get(eid) == label and statuses.get(eid) == "consistent"
        ]
        correct = sum(1 for eid in cols if golds[eid] == label)
        out[label] = {
            "n_calls": len(cols),
            "correct": correct,
            "precision": correct / len(cols) if cols else 0.0,
        }
    return out


def stratefied_subset_ids(
    labels: Mapping[str, str], n_total: int = 50, seed: int = 20261225
) -> List[str]:
    """Deterministic label-stratified subset for the fallback CoT cap."""
    import random

    by_label: Dict[str, List[str]] = collections.defaultdict(list)
    for eid, lab in sorted(labels.items()):
        by_label[str(lab)].append(str(eid))
    rng = random.Random(int(seed))
    for ids in by_label.values():
        rng.shuffle(ids)
    total = len(labels)
    selected: List[str] = []
    quotas = {
        lab: int(round(n_total * len(ids) / max(1, total)))
        for lab, ids in by_label.items()
    }
    # Adjust quotas to sum to n_total using deterministic largest remainder.
    diff = int(n_total) - sum(quotas.values())
    if diff:
        remainders = sorted(
            by_label,
            key=lambda lab: (-(n_total * len(by_label[lab]) / max(1, total) - quotas[lab]), lab),
        )
        for i in range(abs(diff)):
            lab = remainders[i % len(remainders)]
            quotas[lab] += 1 if diff > 0 else -1
    for lab in sorted(by_label):
        selected.extend(by_label[lab][: max(0, quotas[lab])])
    # Final deterministic trim/fill if rounding left a mismatch.
    selected = sorted(set(selected), key=lambda x: int(x))
    if len(selected) < n_total:
        remaining = sorted(
            (eid for eid in labels if eid not in set(selected)), key=lambda x: int(x)
        )
        selected.extend(remaining[: n_total - len(selected)])
    return sorted(selected[:n_total], key=lambda x: int(x))
