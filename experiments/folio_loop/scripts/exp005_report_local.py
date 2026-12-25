#!/usr/bin/env python
"""Verify/recompute EXP-005 metrics locally from saved raw artifacts (CPU only).

Uses :mod:`onb_swarm.mcnemar.exact_mcnemar` and the same metric helpers as the
Modal eval; writes ``exp005_dory2_scored.json`` with a compact independent
cross-check that can be cited in RESULTS.md / EXPERIMENTS.md.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping

try:
    REPO_ROOT = Path(__file__).resolve().parents[3]
    if not (REPO_ROOT / "experiments").is_dir():
        raise IndexError
except (IndexError, OSError):
    REPO_ROOT = Path.cwd()
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from experiments.folio_loop.dory2_folio import metric_block, z3_precision
from onb_swarm.mcnemar import exact_mcnemar

EXP = REPO_ROOT / "experiments" / "folio_loop"


def jload(name: str) -> Any:
    p = EXP / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def jlload(name: str):
    p = EXP / name
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    labels = {str(k): str(v) for k, v in jload("data/exp003_validation_labels.json").items()}
    ids = sorted(labels, key=lambda x: int(x))
    out: Dict[str, Any] = {"schema": "onb.folio_exp005_dory2_local_score.v1", "arms": {}}
    preds: Dict[str, Dict[str, str]] = {}
    for k in ("2", "4"):
        direct = jload(f"exp005_dory2_direct_k{k}.json")
        if direct:
            preds[f"direct_k{k}"] = direct["predictions"]
            out["arms"][f"direct_k{k}"] = {
                **metric_block(direct["predictions"], labels),
                "generated_tokens": direct.get("generated_tokens"),
                "prompt_tokens": direct.get("prompt_tokens"),
                "unparsed": direct.get("unparsed"),
                "wall_sec": direct.get("wall_sec"),
                "finished_false": direct.get("finished_false"),
            }
        vocab = jload(f"exp005_dory2_vocab_k{k}.json")
        if vocab:
            out["arms"][f"vocab_k{k}"] = {
                "n_stories": vocab.get("n_stories"),
                "fallback_count": vocab.get("fallback_count"),
                "fallback_rate": vocab.get("fallback_rate"),
                "generated_tokens": vocab.get("generated_tokens"),
                "prompt_tokens": vocab.get("prompt_tokens"),
                "wall_sec": vocab.get("wall_sec"),
                "finished_false": vocab.get("finished_false"),
            }
        rows = jload(f"exp005_dory2_formalizer_rows_k{k}.json")
        items = jlload(f"exp005_dory2_formalizer_items_k{k}.jsonl")
        if rows:
            rp = rows["row_predictions"]
            fpred = {eid: str(rec["prediction"]) for eid, rec in rp.items()}
            statuses = {eid: str(rec["status"]) for eid, rec in rp.items()}
            preds[f"formalizer_k{k}"] = fpred
            out["arms"][f"formalizer_k{k}"] = {
                **metric_block(fpred, labels),
                "z3_true_false_precision": z3_precision(fpred, labels, statuses),
                "solver_outcomes": dict(collections.Counter(statuses.values())),
                "items_total": len(items),
                "items_parsed_sanity_ok": sum(1 for it in items if it.get("ast") is not None),
                "parsed_rate": (sum(1 for it in items if it.get("ast") is not None) / len(items))
                if items
                else None,
                "sanity_gate_pass_rate": (sum(1 for it in items if it.get("ast") is not None) / len(items))
                if items
                else None,
                "truncated_finished_false": sum(1 for it in items if not bool(it.get("finished"))),
                "generated_tokens": sum(int(it.get("generated_tokens", 0) or 0) for it in items),
                "prompt_tokens": sum(int(it.get("prompt_tokens", 0) or 0) for it in items),
            }
        cot = jload(f"exp005_dory2_cot_k{k}.json")
        if cot:
            scope_ids = sorted(cot["predictions"], key=lambda x: int(x))
            scope_labels = {eid: labels[eid] for eid in scope_ids}
            preds[f"cot_k{k}"] = cot["predictions"]
            out["arms"][f"cot_k{k}"] = {
                **metric_block(cot["predictions"], scope_labels),
                "scope": cot.get("scope"),
                "n": len(scope_ids),
                "generated_tokens": cot.get("generated_tokens"),
                "prompt_tokens": cot.get("prompt_tokens"),
                "unparsed": cot.get("unparsed"),
                "finished_false": cot.get("finished_false"),
                "wall_sec": cot.get("wall_sec"),
            }

    arm0 = jload("artifacts/arm0.json")
    arm1 = jload("artifacts/exp004_arm1.json")
    qwen_direct = arm0["direct_predictions"]
    qwen_cot = arm0["cot_predictions"]
    qwen_arm1 = {
        str(r["example_id"]): str(r["prediction"])
        for st in arm1["stories"].values()
        for r in st["rows"]
    }

    def cmp(a: str, b: str, subset_ids=None):
        sids = ids if subset_ids is None else list(subset_ids)
        ap = preds.get(a)
        bp = qwen_direct if b == "qwen_direct" else qwen_cot if b == "qwen_cot" else qwen_arm1 if b == "qwen_arm1" else preds.get(b)
        if ap is None or bp is None:
            return None
        return exact_mcnemar(
            [ap.get(e) == labels[e] for e in sids],
            [bp.get(e) == labels[e] for e in sids],
        )

    cot_ids = None
    for k in ("2", "4"):
        c = jload(f"exp005_dory2_cot_k{k}.json")
        if c:
            cot_ids = sorted(c["predictions"], key=lambda x: int(x))
            break
    comps = {
        "direct_k2_vs_direct_k4": cmp("direct_k2", "direct_k4"),
        "direct_k2_vs_qwen_direct": cmp("direct_k2", "qwen_direct"),
        "direct_k4_vs_qwen_direct": cmp("direct_k4", "qwen_direct"),
        "formalizer_k2_vs_formalizer_k4": cmp("formalizer_k2", "formalizer_k4"),
        "formalizer_k2_vs_qwen_arm1": cmp("formalizer_k2", "qwen_arm1"),
        "formalizer_k4_vs_qwen_arm1": cmp("formalizer_k4", "qwen_arm1"),
        "formalizer_k4_vs_direct_k4": cmp("formalizer_k4", "direct_k4"),
        "formalizer_k4_vs_direct_k2": cmp("formalizer_k4", "direct_k2"),
        "cot_k4_vs_qwen_cot_same_scope": cmp("cot_k4", "qwen_cot", cot_ids),
        "cot_k2_vs_qwen_cot_same_scope": cmp("cot_k2", "qwen_cot", cot_ids),
        "cot_k4_vs_direct_k4_same_scope": cmp("cot_k4", "direct_k4", cot_ids),
        "cot_k2_vs_direct_k2_same_scope": cmp("cot_k2", "direct_k2", cot_ids),
        "cot_k2_vs_cot_k4_same_scope": cmp("cot_k2", "cot_k4", cot_ids),
    }
    out["mcnemar"] = {k: v for k, v in comps.items() if v is not None}
    path = EXP / "exp005_dory2_scored.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({
        "written": str(path),
        "arms": {
            k: {"correct": v.get("correct"), "n": v.get("n"), "accuracy": round(float(v["accuracy"]), 4), "macro_f1": round(float(v.get("macro_f1", 0)), 4)}
            for k, v in out["arms"].items() if "accuracy" in v
        },
        "mcnemar": {k: {"p": round(v["exact_two_sided_p"], 6), "net": v["net_gain_A_minus_B"]} for k, v in out["mcnemar"].items()},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
