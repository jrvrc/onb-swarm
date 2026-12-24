"""Four-role stigmergic FOLIO verification loop over ``onb.blackboard.v1``.

Roles
-----
* **Formalizer A** — initial per-sentence FOL ASTs (caller-supplied, from the
  single-cartridge Arm 1 pass; never re-spent inside the loop).
* **Inverse Verifier** — scores ``YES``/``NO`` faithfulness of each AST for its
  sentence + story vocabulary (ONB frozen-prefill path in the experiment).
* **Canonical Rewriter** — frozen-host, LoRA-OFF short rewrite of suspect
  sentences (``<=40`` tokens, zero regexes).
* **Formalizer B** — diverse unmerged LoRA re-formalizer on rewritten/suspect
  sentences under the same dynamic XGrammar vocabulary schema.

A candidate replaces committed facts only when
:func:`fol_consistency_validator` accepts it: never replace a consistent
premise set with ``inconsistent_premises`` (or ``solver_unknown`` /
``sanity_rejected``), and require strictly higher mean verifier entailment
log-odds unless the candidate repairs a previously inconsistent/unknown state.
All state transitions go through :class:`CluePheromoneBoard` and every step
emits ``onb.trace.v2`` spans with ``role``, ``round``, ``pheromone_delta`` and
``rollback``.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from onb.trace import TraceRecorder

from .fol_compiler import (
    STATUS_CONSISTENT,
    STATUS_INCONSISTENT_PREMISES,
    STATUS_SANITY_REJECTED,
    STATUS_SOLVER_UNKNOWN,
    sanity_gate,
)
from .orchestrator import emit_role_span, sanitize_rewriter_output
from .pheromone import CluePheromoneBoard

FOLIO_SWARM_SCHEMA = "onb.folio_swarm.v1"
DEFAULT_FOL_RHO = 0.2
DEFAULT_FOL_TAU_PHEROMONE = 0.5
DEFAULT_FOL_MAX_ROUNDS = 2

ROLE_VOCAB_EXTRACTOR = "vocab_extractor"
ROLE_FORMALIZER_A = "formalizer_a"
ROLE_FORMALIZER_B = "formalizer_b"
ROLE_VERIFIER = "inverse_verifier"
ROLE_REWRITER = "canonical_rewriter"
ROLE_BLACKBOARD = "blackboard"


def fol_consistency_validator(
    candidate: Mapping[str, Any],
    previous: Mapping[str, Any],
) -> bool:
    """Non-destructive consistency-preserving rollback rule.

    1. If the committed state is ``consistent``, the candidate must also be
       ``consistent`` — a consistent premise solution is never replaced by
       ``inconsistent_premises`` / ``solver_unknown`` / ``sanity_rejected``,
       regardless of higher verifier log-odds.
    2. Repairing a previously non-consistent state with a ``consistent``
       candidate is always accepted.
    3. Otherwise the candidate must have strictly higher mean entailment
       log-odds than the previous state.
    """
    if not previous:
        return True
    prev_status = str(previous.get("status"))
    cand_status = str(candidate.get("status"))
    if prev_status == STATUS_CONSISTENT:
        if cand_status != STATUS_CONSISTENT:
            return False
    elif cand_status == STATUS_CONSISTENT and prev_status != STATUS_CONSISTENT:
        return True
    prev = previous.get("mean_entailment_log_odds")
    if prev is None:
        return True
    cand = candidate.get("mean_entailment_log_odds")
    if cand is None:
        return False
    try:
        return float(cand) > float(prev) + 1e-9
    except (TypeError, ValueError):
        return False


def fol_facts_from_state(
    *,
    texts_by_cid: Mapping[int, str],
    asts_by_cid: Mapping[int, Optional[Mapping[str, Any]]],
    log_odds_by_cid: Mapping[int, float],
    solver_result: Mapping[str, Any],
    round_index: int,
) -> Dict[str, Any]:
    nodes = []
    for cid in sorted(int(c) for c in asts_by_cid):
        ast = asts_by_cid[cid]
        nodes.append(
            {
                "cid": int(cid),
                "text": str(texts_by_cid.get(cid, "")),
                "ast": dict(ast) if isinstance(ast, Mapping) else None,
            }
        )
    log_odds = {
        str(int(cid)): float(val) for cid, val in sorted(log_odds_by_cid.items())
    }
    mean_lo = (
        sum(float(v) for v in log_odds.values()) / len(log_odds) if log_odds else 0.0
    )
    return {
        "constraints": nodes,
        "entailment_log_odds": log_odds,
        "mean_entailment_log_odds": float(mean_lo),
        "status": str(solver_result.get("status")),
        "label": solver_result.get("label"),
        "unsat_core_ids": list(solver_result.get("unsat_core_ids") or []),
        "reason": solver_result.get("reason"),
        "round": int(round_index),
    }


def _select_fol_suspects(
    *,
    status: str,
    asts_by_cid: Mapping[int, Optional[Mapping[str, Any]]],
    p_yes_by_cid: Mapping[int, float],
    tau_flag: float,
    solver_result: Mapping[str, Any],
    pheromone: Mapping[int, float],
    tau_pheromone: float,
    cids: Sequence[int],
) -> List[int]:
    flagged = {int(cid) for cid, p in p_yes_by_cid.items() if float(p) < float(tau_flag)}
    low_pher = {
        int(cid) for cid, p in pheromone.items() if float(p) < float(tau_pheromone)
    }
    suspects: set = set(flagged) | set(low_pher)
    if status == STATUS_INCONSISTENT_PREMISES:
        suspects.update(int(x) for x in (solver_result.get("unsat_core_ids") or []))
    elif status == STATUS_SANITY_REJECTED:
        missing = {int(c) for c in cids if asts_by_cid.get(int(c)) is None}
        suspects.update(missing if missing else set(range(1, len(cids) + 1)))
    elif status == STATUS_SOLVER_UNKNOWN:
        if not suspects:
            suspects.update(int(c) for c in cids)
    return sorted(int(c) for c in suspects if int(c) in set(int(x) for x in cids))


def _solve_row(
    row: Mapping[str, Any],
    asts_by_cid: Mapping[int, Optional[Mapping[str, Any]]],
    solve_fn: Callable[[Sequence[Mapping[str, Any]], Optional[Mapping[str, Any]], Mapping[str, Any]], Mapping[str, Any]],
) -> Dict[str, Any]:
    premise_cids = [int(c) for c in row["premise_cids"]]
    conclusion_cid = int(row["conclusion_cid"])
    premise_asts = []
    for cid in premise_cids:
        ast = asts_by_cid.get(cid)
        if ast is None:
            return {
                "status": STATUS_SANITY_REJECTED,
                "label": None,
                "unsat_core_ids": [],
                "reason": f"missing_ast_cid_{cid}",
            }
        premise_asts.append(ast)
    conc = asts_by_cid.get(conclusion_cid)
    if conc is None:
        return {
            "status": STATUS_SANITY_REJECTED,
            "label": None,
            "unsat_core_ids": [],
            "reason": "missing_conclusion_ast",
        }
    result = dict(solve_fn(premise_asts, conc, row["vocab"]))
    # Map premise indices in unsat_core_ids (1-based) to cids.
    core_ids = []
    for idx in result.get("unsat_core_ids") or []:
        try:
            i = int(idx)
        except (TypeError, ValueError):
            continue
        if 1 <= i <= len(premise_cids):
            core_ids.append(int(premise_cids[i - 1]))
    result["unsat_core_ids"] = sorted(set(core_ids))
    return result


def run_fol_swarm_corpus(
    *,
    rows: Sequence[Mapping[str, Any]],
    solve_fn: Callable[[Sequence[Mapping[str, Any]], Optional[Mapping[str, Any]], Mapping[str, Any]], Mapping[str, Any]],
    verify_batch_fn: Callable[[Sequence[Mapping[str, Any]]], Sequence[Mapping[str, Any]]],
    rewriter_batch_fn: Callable[[Sequence[Mapping[str, Any]]], Sequence[Mapping[str, Any]]],
    formalizer_b_batch_fn: Callable[[Sequence[Mapping[str, Any]]], Sequence[Mapping[str, Any]]],
    tau_flag: float,
    board: CluePheromoneBoard,
    trace: Optional[TraceRecorder] = None,
    max_rounds: int = DEFAULT_FOL_MAX_ROUNDS,
    rho: float = DEFAULT_FOL_RHO,
    tau_pheromone: float = DEFAULT_FOL_TAU_PHEROMONE,
) -> Dict[str, Any]:
    """Run the 4-role FOLIO loop round-synchronized across rows."""
    states: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for row in rows:
        rid = str(row["row_id"])
        order.append(rid)
        cids = [int(c) for c in row["cids"]]
        texts = {int(k): str(v) for k, v in dict(row["texts"]).items()}
        original_texts = {int(k): str(v) for k, v in dict(row["original_texts"]).items()}
        asts = {
            int(k): (dict(v) if isinstance(v, Mapping) else None)
            for k, v in dict(row["asts"]).items()
        }
        scores = {
            int(cid): dict(sc) for cid, sc in dict(row["initial_verifier_scores"]).items()
        }
        initial_phero = {
            int(cid): (
                1.0
                if float(scores.get(int(cid), {}).get("p_yes", 1.0))
                >= float(row.get("tau_flag", tau_flag))
                else 0.0
            )
            for cid in cids
        }
        board.begin_puzzle(
            rid,
            cids,
            initial_values=initial_phero,
            payload={
                "story_id": str(row.get("story_id", "")),
                "premise_cids": list(row["premise_cids"]),
                "conclusion_cid": int(row["conclusion_cid"]),
            },
            kind="folio_swarm",
        )
        emit_role_span(
            trace,
            "fork",
            turn_id=rid,
            role=ROLE_VOCAB_EXTRACTOR,
            round_index=0,
            data={"story_id": str(row.get("story_id", "")), "num_items": len(cids)},
        )
        emit_role_span(
            trace,
            "grounding",
            turn_id=rid,
            role=ROLE_FORMALIZER_A,
            round_index=0,
            data={"num_items": len(cids)},
        )
        initial_result = _solve_row(row, asts, solve_fn)
        initial_facts = fol_facts_from_state(
            texts_by_cid=texts,
            asts_by_cid=asts,
            log_odds_by_cid={
                cid: float(sc.get("entailment_log_odds", 0.0))
                for cid, sc in scores.items()
            },
            solver_result=initial_result,
            round_index=0,
        )
        board.commit(rid, initial_facts, validator=None, status="initial")
        states[rid] = {
            "row": row,
            "rid": rid,
            "cids": cids,
            "texts": texts,
            "original_texts": original_texts,
            "asts": asts,
            "scores": scores,
            "p_yes": {
                cid: float(scores.get(cid, {}).get("p_yes", 0.0)) for cid in cids
            },
            "result": initial_result,
            "status": str(initial_result.get("status")),
            "label": initial_result.get("label"),
            "facts": initial_facts,
            "history": [],
            "rounds": 0,
            "finished": False,
            "extra_tokens": 0,
            "rewriter_tokens": 0,
            "formalizer_b_tokens": 0,
            "role_events": {
                "verifier_calls": 0,
                "rewriter_calls": 0,
                "formalizer_b_calls": 0,
                "accepted_rounds": 0,
                "rollback_rounds": 0,
                "candidate_cids": 0,
                "accepted_cids": 0,
                "skipped_untouched": 0,
            },
            "initial_status": str(initial_result.get("status")),
            "initial_label": initial_result.get("label"),
            "initial_result": dict(initial_result),
        }

    for round_index in range(1, int(max_rounds) + 1):
        active: List[Dict[str, Any]] = []
        suspects_by_rid: Dict[str, List[int]] = {}
        for rid in order:
            st = states[rid]
            if st["finished"]:
                continue
            phero = board.evaporate(rid, rho=float(rho), round_index=round_index)
            suspects = _select_fol_suspects(
                status=st["status"],
                asts_by_cid=st["asts"],
                p_yes_by_cid=st["p_yes"],
                tau_flag=float(tau_flag),
                solver_result=st["result"],
                pheromone=phero,
                tau_pheromone=float(tau_pheromone),
                cids=st["cids"],
            )
            if not suspects:
                if round_index == 1 and st["status"] == STATUS_CONSISTENT:
                    st["role_events"]["skipped_untouched"] += 1
                st["finished"] = True
                continue
            st["rounds"] = int(round_index)
            suspects_by_rid[rid] = suspects
            active.append(st)
        if not active:
            break

        # Role 3: frozen-host canonical rewriter on all suspects.
        rew_items: List[Dict[str, Any]] = []
        for st in active:
            rid = st["rid"]
            for cid in suspects_by_rid[rid]:
                rew_items.append(
                    {
                        "row_id": rid,
                        "cid": int(cid),
                        "sentence": st["original_texts"][int(cid)],
                    }
                )
        rew_results = (
            list(rewriter_batch_fn(rew_items)) if rew_items else []
        )
        rewritten: Dict[Tuple[str, int], str] = {}
        rewritten_changed: Dict[Tuple[str, int], bool] = {}
        for item, res in zip(rew_items, rew_results):
            rid = str(item["row_id"])
            cid = int(item["cid"])
            st = states[rid]
            toks = int(res.get("generated_tokens", 0) or 0)
            st["rewriter_tokens"] += toks
            st["extra_tokens"] += toks
            st["role_events"]["rewriter_calls"] += 1
            original = st["original_texts"][cid]
            text, ok = sanitize_rewriter_output(res.get("text", ""), original)
            if not text:
                text = original
            rewritten[(rid, cid)] = text
            rewritten_changed[(rid, cid)] = bool(text != original)
            emit_role_span(
                trace,
                "constraint",
                turn_id=rid,
                role=ROLE_REWRITER,
                round_index=round_index,
                data={"cid": cid, "changed": bool(text != original), "tokens": toks},
            )

        # Role 4: Formalizer B on suspect (rewritten) sentences.
        form_items: List[Dict[str, Any]] = []
        for st in active:
            rid = st["rid"]
            for cid in suspects_by_rid[rid]:
                rewrite_text = rewritten[(rid, cid)]
                form_items.append(
                    {
                        "row_id": rid,
                        "cid": int(cid),
                        "sentence": rewrite_text,
                        "original_sentence": st["original_texts"][int(cid)],
                        "vocab": st["row"]["vocab"],
                        "prompt": st["row"].get("rewriter_formalizer_prompt_builder")(
                            rewrite_text, st["row"]["vocab"]
                        )
                        if callable(st["row"].get("rewriter_formalizer_prompt_builder"))
                        else None,
                    }
                )
        form_results = (
            list(formalizer_b_batch_fn(form_items)) if form_items else []
        )
        changed_by_rid: Dict[str, Dict[int, Optional[Mapping[str, Any]]]] = {}
        rewritten_by_rid: Dict[str, Dict[int, str]] = {}
        for item, res in zip(form_items, form_results):
            rid = str(item["row_id"])
            cid = int(item["cid"])
            st = states[rid]
            toks = int(res.get("generated_tokens", 0) or 0)
            st["formalizer_b_tokens"] += toks
            st["extra_tokens"] += toks
            st["role_events"]["formalizer_b_calls"] += 1
            rewritten_by_rid.setdefault(rid, {})[cid] = rewritten[(rid, cid)]
            ast = res.get("ast")
            if ast is None:
                raw_text = str(res.get("text", "") or "")
                try:
                    import json as _json

                    obj = _json.loads(raw_text)
                    if isinstance(obj, Mapping):
                        from .fol_compiler import canonical_node

                        ast = canonical_node(obj)
                except Exception:
                    ast = None
            if ast is not None:
                gate = sanity_gate(ast, st["row"]["vocab"])
                if not gate["ok"]:
                    ast = None
            old = st["asts"].get(cid)
            emit_role_span(
                trace,
                "constraint",
                turn_id=rid,
                role=ROLE_FORMALIZER_B,
                round_index=round_index,
                data={
                    "cid": cid,
                    "parsed": ast is not None,
                    "changed": ast is not None and ast != old,
                    "tokens": toks,
                },
            )
            if ast is not None and ast != old:
                changed_by_rid.setdefault(rid, {})[cid] = ast
        for st in active:
            st["role_events"]["candidate_cids"] += len(changed_by_rid.get(st["rid"], {}))

        # Verifier scores for changed ASTs (against ORIGINAL sentence text).
        verify_items: List[Dict[str, Any]] = []
        for st in active:
            rid = st["rid"]
            for cid, ast in sorted(changed_by_rid.get(rid, {}).items()):
                verify_items.append(
                    {
                        "row_id": rid,
                        "cid": int(cid),
                        "sentence": st["original_texts"][int(cid)],
                        "vocab": st["row"]["vocab"],
                        "ast": ast,
                        "prompt": st["row"].get("verifier_prompt_builder")(
                            st["original_texts"][int(cid)],
                            st["row"]["vocab"],
                            ast,
                        )
                        if callable(st["row"].get("verifier_prompt_builder"))
                        else None,
                    }
                )
        verify_results = (
            list(verify_batch_fn(verify_items)) if verify_items else []
        )
        new_scores: Dict[Tuple[str, int], Dict[str, Any]] = {}
        for item, res in zip(verify_items, verify_results):
            rid = str(item["row_id"])
            cid = int(item["cid"])
            states[rid]["role_events"]["verifier_calls"] += 1
            new_scores[(rid, cid)] = dict(res)

        for st in active:
            rid = st["rid"]
            changed = changed_by_rid.get(rid, {})
            if not changed:
                st["history"].append(
                    {
                        "round": int(round_index),
                        "suspects": list(suspects_by_rid[rid]),
                        "changed_cids": [],
                        "accepted": False,
                        "rollback": False,
                        "reason": "no_changed_candidate",
                        "status": st["status"],
                    }
                )
                st["finished"] = True
                continue
            cand_asts = {
                int(cid): (dict(ast) if isinstance(ast, Mapping) else None)
                for cid, ast in st["asts"].items()
            }
            cand_texts = dict(st["texts"])
            for cid, ast in changed.items():
                cand_asts[int(cid)] = dict(ast)
                cand_texts[int(cid)] = rewritten_by_rid.get(rid, {}).get(
                    int(cid), st["texts"][int(cid)]
                )
            cand_scores = {int(c): dict(sc) for c, sc in st["scores"].items()}
            for cid in changed:
                if (rid, int(cid)) in new_scores:
                    cand_scores[int(cid)] = dict(new_scores[(rid, int(cid))])
            cand_result = _solve_row(st["row"], cand_asts, solve_fn)
            cand_facts = fol_facts_from_state(
                texts_by_cid=cand_texts,
                asts_by_cid=cand_asts,
                log_odds_by_cid={
                    cid: float(sc.get("entailment_log_odds", 0.0))
                    for cid, sc in cand_scores.items()
                },
                solver_result=cand_result,
                round_index=round_index,
            )
            changed_cids = sorted(int(c) for c in changed)
            patch = {str(cid): dict(changed[cid]) for cid in changed_cids}
            duplicate = board.has_attempt(rid, patch)
            if duplicate:
                board.record_attempt(
                    rid,
                    hop=round_index,
                    patch=patch,
                    target_ids=changed_cids,
                    accepted=False,
                    status="duplicate_rejected",
                    diagnostic={"reason": "duplicate_patch"},
                )
                st["role_events"]["rollback_rounds"] += 1
                emit_role_span(
                    trace,
                    "rollback",
                    turn_id=rid,
                    role=ROLE_BLACKBOARD,
                    round_index=round_index,
                    rollback=True,
                    data={"reason": "duplicate_patch"},
                )
                st["history"].append(
                    {
                        "round": int(round_index),
                        "suspects": list(suspects_by_rid[rid]),
                        "changed_cids": changed_cids,
                        "accepted": False,
                        "rollback": True,
                        "reason": "duplicate_patch",
                        "status": str(cand_result.get("status")),
                    }
                )
                st["finished"] = True
                continue
            prev_mean_before = st["facts"].get("mean_entailment_log_odds")
            commit = board.commit(
                rid,
                cand_facts,
                validator=fol_consistency_validator,
                status="verified",
            )
            accepted = bool(commit.committed)
            if accepted:
                st["asts"] = cand_asts
                st["texts"] = cand_texts
                st["scores"] = cand_scores
                st["p_yes"] = {
                    cid: float(cand_scores.get(cid, {}).get("p_yes", 0.0))
                    for cid in st["cids"]
                }
                st["result"] = cand_result
                st["status"] = str(cand_result.get("status"))
                st["label"] = cand_result.get("label")
                st["facts"] = cand_facts
                st["role_events"]["accepted_rounds"] += 1
                st["role_events"]["accepted_cids"] += len(changed_cids)
                for cid in changed_cids:
                    board.deposit(
                        rid,
                        cid,
                        0.25,
                        round_index=round_index,
                        role=ROLE_FORMALIZER_B,
                    )
                emit_role_span(
                    trace,
                    "sync",
                    turn_id=rid,
                    role=ROLE_BLACKBOARD,
                    round_index=round_index,
                    pheromone_delta=0.25,
                    rollback=False,
                    data={"accepted_cids": changed_cids},
                )
                board.record_attempt(
                    rid,
                    hop=round_index,
                    patch=patch,
                    target_ids=changed_cids,
                    accepted=True,
                    status="accepted",
                    diagnostic={
                        "candidate_status": st["status"],
                        "mean_entailment_log_odds": cand_facts.get(
                            "mean_entailment_log_odds"
                        ),
                    },
                )
                if st["status"] == STATUS_CONSISTENT:
                    st["finished"] = True
            else:
                st["role_events"]["rollback_rounds"] += 1
                emit_role_span(
                    trace,
                    "rollback",
                    turn_id=rid,
                    role=ROLE_BLACKBOARD,
                    round_index=round_index,
                    pheromone_delta=0.0,
                    rollback=True,
                    data={
                        "reason": commit.reason,
                        "candidate_status": str(cand_result.get("status")),
                        "previous_mean_log_odds": st["facts"].get(
                            "mean_entailment_log_odds"
                        ),
                        "candidate_mean_log_odds": cand_facts.get(
                            "mean_entailment_log_odds"
                        ),
                    },
                )
                board.record_attempt(
                    rid,
                    hop=round_index,
                    patch=patch,
                    target_ids=changed_cids,
                    accepted=False,
                    status="rolled_back",
                    diagnostic={
                        "reason": commit.reason,
                        "candidate_status": str(cand_result.get("status")),
                    },
                )
            st["history"].append(
                {
                    "round": int(round_index),
                    "suspects": list(suspects_by_rid[rid]),
                    "changed_cids": changed_cids,
                    "accepted": accepted,
                    "rollback": not accepted,
                    "reason": None if accepted else commit.reason,
                    "status": str(cand_result.get("status")),
                    "label": cand_result.get("label"),
                    "rewritten": {
                        str(cid): rewritten[(rid, cid)] for cid in changed_cids
                    },
                    "rewritten_changed": {
                        str(cid): bool(rewritten_changed.get((rid, cid), False))
                        for cid in changed_cids
                    },
                    "mean_entailment_log_odds_before": prev_mean_before,
                    "candidate_mean_entailment_log_odds": cand_facts.get(
                        "mean_entailment_log_odds"
                    ),
                }
            )
            if not accepted:
                # Stop after a rolled-back candidate to avoid spending another
                # round on the same suspect set.
                st["finished"] = True
        # rows still unfinished proceed to next round

    results: Dict[str, Any] = {}
    for rid in order:
        st = states[rid]
        try:
            board.governor.finish_job(rid, status=str(st["status"]))
        except Exception:
            pass
        results[rid] = {
            "row_id": rid,
            "story_id": str(st["row"].get("story_id", "")),
            "initial_status": st["initial_status"],
            "initial_label": st["initial_label"],
            "status": st["status"],
            "label": st["label"] if st["label"] is not None else "Uncertain",
            "z3_label": st["label"],
            "rounds": int(st["rounds"]),
            "skipped_untouched": bool(
                st["rounds"] == 0 and st["status"] == STATUS_CONSISTENT
            ),
            "final_asts": {
                str(c): (dict(a) if isinstance(a, Mapping) else None)
                for c, a in st["asts"].items()
            },
            "final_texts": {str(c): t for c, t in st["texts"].items()},
            "final_scores": {str(c): dict(sc) for c, sc in st["scores"].items()},
            "final_result": dict(st["result"]),
            "initial_result": dict(st["initial_result"]),
            "history": list(st["history"]),
            "role_events": dict(st["role_events"]),
            "rewriter_tokens": int(st["rewriter_tokens"]),
            "formalizer_b_tokens": int(st["formalizer_b_tokens"]),
            "extra_decode_tokens": int(st["extra_tokens"]),
            "pheromone_final": board.get(rid),
            "attempts": list(board.governor.list_attempts(rid)),
            "trace_spans": [
                r
                for r in (trace.dump() if trace else [])
                if r.get("event") == "span" and r.get("turn_id") == rid
            ],
        }
    return {"results": results, "order": order}


__all__ = [
    "FOLIO_SWARM_SCHEMA",
    "ROLE_VOCAB_EXTRACTOR",
    "ROLE_FORMALIZER_A",
    "ROLE_FORMALIZER_B",
    "ROLE_VERIFIER",
    "ROLE_REWRITER",
    "ROLE_BLACKBOARD",
    "fol_consistency_validator",
    "fol_facts_from_state",
    "run_fol_swarm_corpus",
]
