#!/usr/bin/env python
"""EXP-006 Step 2: CPU-only WordNet bridge / hybrid ablation on saved EXP-005.

Loads the already-saved Dory2.0-4B ``k=4`` FOLIO validation outputs (no model
download, no GPU, ``$0.00`` Modal spend) and scores three variants on all 203
rows:

* **A** — saved Dory2 ``k=4`` ASTs + WordNet bridges + consistency filter -> Z3
* **B** — hybrid: saved Z3 when ``True``/``False``, else Dory2 Direct ``k=4``
* **C** — hybrid + WordNet: Z3+WordNet when ``True``/``False``, else Direct ``k=4``

All outputs are local; prior certified EXP-001..005 artifacts are read-only.
"""

from __future__ import annotations

import collections
import hashlib
import json
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    REPO_ROOT = Path(__file__).resolve().parents[3]
    if not (REPO_ROOT / "experiments").is_dir():
        raise IndexError
except (IndexError, OSError):
    REPO_ROOT = Path.cwd()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from experiments.folio_loop.dory2_folio import metric_block, z3_precision  # noqa: E402
from onb_swarm.fol_compiler import (  # noqa: E402
    STATUS_CONSISTENT,
    STATUS_INCONSISTENT_PREMISES,
    STATUS_SANITY_REJECTED,
    STATUS_SOLVER_UNKNOWN,
    solve_fol,
)
from onb_swarm.knowledge_tool import (  # noqa: E402
    KNOWLEDGE_FILTER_SCHEMA,
    KNOWLEDGE_TOOL_SCHEMA,
    BridgeConsistencyFilter,
    WordNetKnowledgeTool,
    collect_unary_predicates_from_asts,
)
from onb_swarm.mcnemar import exact_mcnemar  # noqa: E402

EXP = REPO_ROOT / "experiments" / "folio_loop"
POLICY_PATH = EXP / "policy" / "folio_policy.db"
OUT_PATH = EXP / "exp006_cpu_ablation.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _source_info(path: Path) -> Dict[str, Any]:
    return {
        "path": str(path.relative_to(REPO_ROOT)),
        "bytes": int(path.stat().st_size),
        "sha256": _sha256(path),
    }


def main() -> int:
    t_start = time.time()
    labels_raw = _load_json(EXP / "data" / "exp003_validation_labels.json")
    labels = {str(k): str(v) for k, v in labels_raw.items()}
    ids = sorted(labels, key=lambda x: int(x))
    assert len(ids) == 203

    val_inputs = _load_json(EXP / "data" / "exp003_validation_inputs.json")
    assert len(val_inputs) == 203
    story_rows: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for row in val_inputs:
        story_rows[str(row["story_id"])].append(row)
    story_ids = sorted(story_rows, key=lambda x: int(x))
    assert len(story_ids) == 73

    vocab_k4 = _load_json(EXP / "exp005_dory2_vocab_k4.json")["per_story"]
    items_k4 = _load_jsonl(EXP / "exp005_dory2_formalizer_items_k4.jsonl")
    rows_k4 = _load_json(EXP / "exp005_dory2_formalizer_rows_k4.json")
    saved_row_predictions = rows_k4["row_predictions"]
    assert len(saved_row_predictions) == 203
    direct = _load_json(EXP / "exp005_dory2_direct_k4.json")
    direct_preds = {str(k): str(v) for k, v in direct["predictions"].items()}
    assert set(direct_preds) == set(ids)

    items_by_story: Dict[str, Dict[str, Any]] = {}
    for sid in story_ids:
        items_by_story[sid] = {"premises": [], "conclusions": {}}
    for item in items_k4:
        sid = str(item["story_id"])
        if item["kind"] == "premise":
            items_by_story[sid]["premises"].append(item)
        elif item["kind"] == "conclusion":
            items_by_story[sid]["conclusions"][str(item["example_id"])] = item
        else:
            raise ValueError(f"unknown kind {item['kind']!r}")
    for sid in story_ids:
        items_by_story[sid]["premises"].sort(key=lambda it: int(it["index"]))
        assert len(items_by_story[sid]["premises"]) == len(story_rows[sid][0]["premises_lines"])

    tool = WordNetKnowledgeTool(
        sqlite_path=None,
        max_bridges_per_story=8,
    )
    # Warm WordNet provider load once; report cold start separately.
    t_cold = time.perf_counter()
    warm_out = tool.invoke({"predicates": {"Cat": 1, "Mammal": 1}})
    cold_start_ms = (time.perf_counter() - t_cold) * 1000.0
    assert warm_out.facts_json["candidate_count"] >= 1

    filter_engine = BridgeConsistencyFilter(max_bridges_per_story=8)
    variant_a_preds: Dict[str, str] = {}
    variant_a_statuses: Dict[str, str] = {}
    variant_a_rows: Dict[str, Dict[str, Any]] = {}
    story_reports: List[Dict[str, Any]] = []
    total_candidates = 0
    total_accepted = 0
    total_rejected = 0
    total_capped = 0
    total_rollbacks = 0
    total_row_bridge_applications = 0
    kind_candidates: collections.Counter = collections.Counter()
    kind_accepted: collections.Counter = collections.Counter()
    tool_story_ms: List[float] = []
    filter_story_ms: List[float] = []
    solve_ms_total = 0.0

    for sid in story_ids:
        story = items_by_story[sid]
        vacab = vocab_k4[sid]["vocab"]
        prem_items = story["premises"]
        concl_items = story["conclusions"]
        all_asts = [it.get("ast") for it in prem_items] + [
            concl_items[str(row["example_id"])].get("ast") for row in story_rows[sid]
        ]
        unary = collect_unary_predicates_from_asts(all_asts)

        t_tool = time.perf_counter()
        tool_out = tool.invoke(
            {"predicates": unary, "story_id": sid, "max_candidates": None}
        )
        tool_elapsed_ms = (time.perf_counter() - t_tool) * 1000.0
        tool_story_ms.append(tool_elapsed_ms)
        candidates = list(tool_out.facts_json["candidates"])
        for cand in candidates:
            kind_candidates[str(cand["kind"])] += 1

        parsed_premises = [
            it["ast"] for it in prem_items if it.get("ast") is not None
        ]
        t_filt = time.perf_counter()
        if candidates and parsed_premises:
            filt = filter_engine.filter(
                story_id=sid,
                premises=parsed_premises,
                vocab=vacab,
                candidates=candidates,
                policy_path=POLICY_PATH,
            )
        else:
            filt = {
                "accepted": [],
                "rejected": [],
                "accepted_count": 0,
                "rejected_count": 0,
                "capped_count": 0,
                "rollback_events": 0,
                "premises_consistent": bool(parsed_premises),
            }
        filter_elapsed_ms = (time.perf_counter() - t_filt) * 1000.0
        filter_story_ms.append(filter_elapsed_ms)
        accepted = list(filt["accepted"])
        rejected = list(filt["rejected"])
        for b in accepted:
            kind_accepted[str(b["kind"])] += 1
        total_candidates += len(candidates)
        total_accepted += len(accepted)
        total_rejected += len(rejected)
        total_capped += int(filt.get("capped_count", 0))
        total_rollbacks += int(filt.get("rollback_events", 0))

        # Solve every row with the accepted bridge formulas appended.
        prem_records = prem_items
        for row in story_rows[sid]:
            eid = str(row["example_id"])
            crec = concl_items[eid]
            c_ast = crec.get("ast")
            prem_asts = [it.get("ast") for it in prem_records]
            if any(a is None for a in prem_asts) or c_ast is None:
                missing = [i + 1 for i, a in enumerate(prem_asts) if a is None]
                if c_ast is None:
                    missing.append(len(prem_asts) + 1)
                result = {
                    "schema": "onb.fol_result.v1",
                    "status": STATUS_SANITY_REJECTED,
                    "label": None,
                    "unsat_core_ids": [],
                    "reason": f"missing_ast_cids:{missing}",
                }
                bridges_applied = 0
            else:
                t_solve = time.perf_counter()
                result = solve_fol(
                    list(prem_asts) + [canonical for canonical in [b["formula"] for b in accepted]],
                    c_ast,
                    vacab,
                    policy_path=POLICY_PATH,
                )
                solve_ms_total += (time.perf_counter() - t_solve) * 1000.0
                bridges_applied = len(accepted)
            status = str(result.get("status"))
            z3_label = result.get("label")
            pred = z3_label if status == STATUS_CONSISTENT else None
            pred = str(pred or "Uncertain")
            variant_a_preds[eid] = pred
            variant_a_statuses[eid] = status
            variant_a_rows[eid] = {
                "example_id": int(eid),
                "story_id": int(sid),
                "status": status,
                "z3_label": z3_label,
                "prediction": pred,
                "bridges_applied": int(bridges_applied),
                "result": result,
            }
            total_row_bridge_applications += int(bridges_applied)

        story_reports.append(
            {
                "story_id": int(sid),
                "n_rows": len(story_rows[sid]),
                "unary_predicates": sorted(unary),
                "candidate_count": len(candidates),
                "accepted_count": len(accepted),
                "rejected_count": len(rejected),
                "capped_count": int(filt.get("capped_count", 0)),
                "rollback_events": int(filt.get("rollback_events", 0)),
                "candidate_signatures": [str(c["signature"]) for c in candidates],
                "accepted_signatures": [str(b["signature"]) for b in accepted],
                "rejected": [
                    {
                        "signature": str(r.get("signature")),
                        "reason": str(r.get("reason")),
                    }
                    for r in rejected
                ],
                "tool_ms": round(tool_elapsed_ms, 4),
                "filter_ms": round(filter_elapsed_ms, 4),
            }
        )

    # ---- Variant B: saved Z3 (True/False) else Direct k=4 ----
    variant_b_preds: Dict[str, str] = {}
    variant_b_statuses: Dict[str, str] = {}
    variant_b_sources: Dict[str, str] = {}
    variant_c_preds: Dict[str, str] = {}
    variant_c_statuses: Dict[str, str] = {}
    variant_c_sources: Dict[str, str] = {}
    for eid in ids:
        saved = saved_row_predictions[eid]
        saved_status = str(saved.get("status"))
        saved_z3_label = saved.get("z3_label")
        if (
            saved_status == STATUS_CONSISTENT
            and saved_z3_label in ("True", "False")
        ):
            variant_b_preds[eid] = str(saved_z3_label)
            variant_b_statuses[eid] = STATUS_CONSISTENT
            variant_b_sources[eid] = "z3_formalizer_k4"
        else:
            variant_b_preds[eid] = direct_preds[eid]
            variant_b_statuses[eid] = "fallback_direct_k4"
            variant_b_sources[eid] = "direct_k4_fallback"

        row_a = variant_a_rows[eid]
        if (
            str(row_a["status"]) == STATUS_CONSISTENT
            and row_a.get("z3_label") in ("True", "False")
        ):
            variant_c_preds[eid] = str(row_a["z3_label"])
            variant_c_statuses[eid] = STATUS_CONSISTENT
            variant_c_sources[eid] = "z3_wordnet"
        else:
            variant_c_preds[eid] = direct_preds[eid]
            variant_c_statuses[eid] = "fallback_direct_k4"
            variant_c_sources[eid] = "direct_k4_fallback"

    saved_formalizer_preds = {
        eid: str(saved_row_predictions[eid]["prediction"]) for eid in ids
    }
    saved_formalizer_statuses = {
        eid: str(saved_row_predictions[eid]["status"]) for eid in ids
    }

    def _arm(
        preds: Mapping[str, str],
        statuses: Mapping[str, str],
        sources: Optional[Mapping[str, str]] = None,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        block: Dict[str, Any] = {
            **metric_block(preds, labels),
            "z3_true_false_precision": z3_precision(preds, labels, statuses),
        }
        if sources is not None:
            block["prediction_sources"] = dict(
                collections.Counter(sources[eid] for eid in ids)
            )
        if extra:
            block.update(dict(extra))
        return block

    arms: Dict[str, Any] = {
        "A_z3_wordnet": _arm(
            variant_a_preds,
            variant_a_statuses,
            extra={
                "description": "Saved Dory2 k=4 ASTs + WordNet bridges + consistency filter -> Z3",
                "solver_outcomes": dict(
                    collections.Counter(
                        variant_a_statuses[eid] for eid in ids
                    )
                ),
                "bridges_added": int(total_accepted),
                "bridges_rejected": int(total_rejected),
                "bridges_capped": int(total_capped),
                "rollback_events": int(total_rollbacks),
                "row_bridge_applications": int(total_row_bridge_applications),
            },
        ),
        "B_hybrid_no_wordnet": _arm(
            variant_b_preds,
            variant_b_statuses,
            variant_b_sources,
            extra={
                "description": "Saved Z3 when True/False else Dory2 Direct k=4",
            },
        ),
        "C_hybrid_wordnet": _arm(
            variant_c_preds,
            variant_c_statuses,
            variant_c_sources,
            extra={
                "description": "Z3+WordNet when True/False else Dory2 Direct k=4",
            },
        ),
        "D_dory2_direct_k4_reference": _arm(
            direct_preds,
            {eid: "direct" for eid in ids},
            extra={"description": "Saved EXP-005 Dory2 Direct k=4 baseline"},
        ),
        "E_saved_formalizer_k4_reference": _arm(
            saved_formalizer_preds,
            saved_formalizer_statuses,
            extra={"description": "Saved EXP-005 Formalizer+Z3 k=4 baseline"},
        ),
    }

    def _cmp(a_preds: Mapping[str, str], b_preds: Mapping[str, str]) -> Dict[str, Any]:
        return exact_mcnemar(
            [a_preds[eid] == labels[eid] for eid in ids],
            [b_preds[eid] == labels[eid] for eid in ids],
        )

    mcnemar = {
        "A_z3_wordnet_vs_dory2_direct_k4": _cmp(variant_a_preds, direct_preds),
        "B_hybrid_no_wordnet_vs_dory2_direct_k4": _cmp(variant_b_preds, direct_preds),
        "C_hybrid_wordnet_vs_dory2_direct_k4": _cmp(variant_c_preds, direct_preds),
        "B_hybrid_vs_saved_formalizer_k4": _cmp(
            variant_b_preds, saved_formalizer_preds
        ),
        "C_hybrid_vs_saved_formalizer_k4": _cmp(
            variant_c_preds, saved_formalizer_preds
        ),
        "C_hybrid_wordnet_vs_B_hybrid_no_wordnet": _cmp(
            variant_c_preds, variant_b_preds
        ),
        "A_z3_wordnet_vs_saved_formalizer_k4": _cmp(
            variant_a_preds, saved_formalizer_preds
        ),
    }

    try:
        import nltk

        nltk_version = str(nltk.__version__)
    except Exception:
        nltk_version = None

    def _ms_stats(values: Sequence[float]) -> Dict[str, float]:
        if not values:
            return {"avg": 0.0, "max": 0.0, "p95": 0.0}
        ordered = sorted(float(v) for v in values)
        p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
        return {
            "avg": round(sum(ordered) / len(ordered), 4),
            "max": round(ordered[-1], 4),
            "p95": round(p95, 4),
        }

    source_files = [
        EXP / "data" / "exp003_validation_inputs.json",
        EXP / "data" / "exp003_validation_labels.json",
        EXP / "exp005_dory2_vocab_k4.json",
        EXP / "exp005_dory2_formalizer_items_k4.jsonl",
        EXP / "exp005_dory2_formalizer_rows_k4.json",
        EXP / "exp005_dory2_direct_k4.json",
    ]
    out = {
        "schema": "onb.folio_exp006_cpu_ablation.v1",
        "exp": "EXP-006",
        "step": "step2_cpu_ablation",
        "modal_spend_usd": 0.0,
        "gpu_used": False,
        "host": socket.gethostname(),
        "benchmark": {
            "dataset": "tasksource/folio",
            "split": "validation",
            "n_rows": len(ids),
            "n_stories": len(story_ids),
            "label_balance": dict(collections.Counter(labels.values())),
        },
        "source_artifacts": {p.name: _source_info(p) for p in source_files},
        "knowledge_tool": {
            "schema": KNOWLEDGE_TOOL_SCHEMA,
            "filter_schema": KNOWLEDGE_FILTER_SCHEMA,
            "provider": "nltk.wordnet",
            "nltk_version": nltk_version,
            "tool_name": tool.name,
            "max_bridges_per_story": 8,
            "cold_start_ms": round(cold_start_ms, 3),
            "warm_story_tool_ms": _ms_stats(tool_story_ms),
            "filter_story_ms": _ms_stats(filter_story_ms),
            "under_5ms_per_story_warm": bool(
                _ms_stats(tool_story_ms)["max"] < 5.0
            ),
        },
        "bridge_totals": {
            "stories_with_unary_pairs_checked": sum(
                1 for r in story_reports if r["candidate_count"] or len(r["unary_predicates"]) >= 2
            ),
            "candidates": int(total_candidates),
            "added": int(total_accepted),
            "rejected": int(total_rejected),
            "capped": int(total_capped),
            "rollback_events": int(total_rollbacks),
            "row_bridge_applications": int(total_row_bridge_applications),
            "candidate_kinds": dict(kind_candidates),
            "accepted_kinds": dict(kind_accepted),
        },
        "arms": arms,
        "mcnemar": {
            "schema": "onb.folio_exp006_mcnemar.v1",
            "source": "onb_swarm.mcnemar.exact_mcnemar",
            "comparisons": mcnemar,
        },
        "timing": {
            "total_wall_sec": round(time.time() - t_start, 3),
            "z3_solve_ms_total": round(solve_ms_total, 3),
        },
        "per_story_bridge_log": story_reports,
        "variant_a_row_predictions": variant_a_rows,
        "variant_b_predictions": variant_b_preds,
        "variant_c_predictions": variant_c_preds,
    }
    OUT_PATH.write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "written": str(OUT_PATH),
                "knowledge_tool": out["knowledge_tool"],
                "bridge_totals": out["bridge_totals"],
                "arms": {
                    name: {
                        "correct": arm["correct"],
                        "n": arm["n"],
                        "accuracy": round(arm["accuracy"], 6),
                        "macro_f1": round(arm["macro_f1"], 6),
                        "z3_precision": arm.get("z3_true_false_precision"),
                    }
                    for name, arm in arms.items()
                },
                "mcnemar": {
                    name: {
                        "p": comp["exact_two_sided_p"],
                        "net": comp["net_gain_A_minus_B"],
                        "discordant": comp["discordant_pairs"],
                    }
                    for name, comp in mcnemar.items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
