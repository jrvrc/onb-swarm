"""Four-role stigmergic orchestrator (Parser A, Verifier, Rewriter, Parser B).

The orchestrator is solver-agnostic: callers inject the deterministic solver
via ``solve_fn`` and the three GPU/text roles via batch callables.  All
inter-role state is committed through :class:`CluePheromoneBoard` and every
step emits ``onb.trace.v2`` spans carrying ``role``, ``round``,
``pheromone_delta`` and ``rollback``.

Role summary
------------
* **Parser A** — initial per-clue constraints and verifier scores supplied by
  the caller (reused from the saved single-cartridge baseline; never re-spent
  inside the swarm loop).
* **Inverse Verifier** — scores ``YES``/``NO`` entailment log-odds for every
  clue/constraint pair and re-scores candidate changes.
* **Canonical Rewriter** — frozen-host, ``<=40`` token plain-string rewrite
  for suspect clues (zero regexes in this module).
* **Parser B** — re-translates flagged/rewritten clues into constraint nodes.

A candidate replaces committed facts only when
:func:`onb_swarm.pheromone.strict_entailment_validator` accepts it: strictly
higher mean entailment log-odds, plus the post-certification rule that an
existing ``unique_sat`` solution may only be replaced by another
``unique_sat`` candidate.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from onb.trace import TraceRecorder

from .pheromone import (
    CluePheromoneBoard,
    DEFAULT_MAX_ROUNDS,
    DEFAULT_REWRITER_MAX_TOKENS,
    DEFAULT_RHO,
    DEFAULT_TAU_PHEROMONE,
    ROLE_BLACKBOARD,
    ROLE_PARSER_A,
    ROLE_PARSER_B,
    ROLE_REWRITER,
    ROLE_VERIFIER,
    STATUS_MULTI_SAT,
    STATUS_UNIQUE_SAT,
    STATUS_UNSAT,
    strict_entailment_validator,
)


@dataclass(frozen=True)
class PuzzleSpec:
    """Minimal solver/prompt-neutral puzzle description."""

    clues: Tuple[str, ...]
    puzzle_id: str = "puzzle"
    num_positions: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def entity_mode(self) -> str:
        return str(self.metadata.get("entity_mode", "value"))

    def cid_for_clue(self, clue: str) -> Optional[int]:
        needle = " ".join(str(clue or "").strip().casefold().split())
        for idx, candidate in enumerate(self.clues, 1):
            if " ".join(str(candidate or "").strip().casefold().split()) == needle:
                return idx
        return None


def header_with_clue(header: PuzzleSpec, cid: int, clue_text: str) -> PuzzleSpec:
    clues = list(header.clues)
    clues[int(cid) - 1] = str(clue_text)
    return replace(header, clues=tuple(clues))


def clean_nodes(nodes: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for node in nodes:
        item = {k: node[k] for k in ("cid", "op", "a", "b", "k") if k in node}
        out.append(item)
    return out


def sanitize_rewriter_output(
    text: Any,
    original_clue: str,
    *,
    max_tokens: int = DEFAULT_REWRITER_MAX_TOKENS,
) -> Tuple[str, bool]:
    """Plain string cleanup only (zero regexes); fallback to original clue."""
    raw = str(text or "").strip()
    if not raw:
        return str(original_clue), False
    line = raw.splitlines()[0].strip() if raw else ""
    if not line:
        return str(original_clue), False
    words = line.split()
    if len(words) > int(max_tokens) * 2:
        return str(original_clue), False
    return line, True


def facts_from_state(
    *,
    constraints_by_cid: Mapping[int, Sequence[Mapping[str, Any]]],
    log_odds_by_cid: Mapping[int, float],
    solver_result: Mapping[str, Any],
    round_index: int,
) -> Dict[str, Any]:
    nodes = []
    for cid in sorted(int(c) for c in constraints_by_cid):
        for node in constraints_by_cid[cid]:
            clean = {k: v for k, v in dict(node).items() if k != "cid"}
            clean["cid"] = int(cid)
            nodes.append(clean)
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
        "solution_table": solver_result.get("solution_table"),
        "unsat_core_clues": list(solver_result.get("unsat_core_clues") or []),
        "round": int(round_index),
    }


def default_suspect_selector(
    *,
    header: PuzzleSpec,
    status: str,
    constraints_by_cid: Mapping[int, Sequence[Mapping[str, Any]]],
    p_yes_by_cid: Mapping[int, float],
    tau_flag: float,
    solver_result: Mapping[str, Any],
    pheromone: Mapping[int, float],
    tau_pheromone: float,
    suspect_repair_cids: Optional[Callable[[PuzzleSpec, Sequence[Mapping[str, Any]]], Sequence[int]]] = None,
) -> List[int]:
    flagged = {
        int(cid) for cid, p in p_yes_by_cid.items() if float(p) < float(tau_flag)
    }
    low_pher = {
        int(cid) for cid, p in pheromone.items() if float(p) < float(tau_pheromone)
    }
    suspects = set(flagged) | set(low_pher)
    if status == STATUS_UNSAT:
        for clue in solver_result.get("unsat_core_clues") or []:
            cid = header.cid_for_clue(str(clue))
            if cid is not None:
                suspects.add(int(cid))
    elif status == STATUS_MULTI_SAT:
        if suspect_repair_cids is not None:
            compact = []
            for cid, nodes in constraints_by_cid.items():
                for node in nodes:
                    compact.append({**dict(node), "cid": int(cid)})
            try:
                suspects.update(int(c) for c in suspect_repair_cids(header, compact))
            except Exception:
                pass
        if not suspects:
            suspects.update(range(1, len(header.clues) + 1))
    elif status == STATUS_UNIQUE_SAT:
        suspects = set(flagged) | set(low_pher)
    return sorted(c for c in suspects if 1 <= int(c) <= len(header.clues))


def emit_role_span(
    trace: Optional[TraceRecorder],
    span_name: str,
    *,
    turn_id: str,
    role: str,
    round_index: int,
    pheromone_delta: float = 0.0,
    rollback: bool = False,
    data: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    if trace is None:
        return None
    payload = {
        "role": str(role),
        "round": int(round_index),
        "pheromone_delta": float(pheromone_delta),
        "rollback": bool(rollback),
    }
    if data:
        payload.update(dict(data))
    return trace.emit_span(
        span_name,
        turn_id=str(turn_id),
        data=payload,
        role=str(role),
        round=int(round_index),
        pheromone_delta=float(pheromone_delta),
        rollback=bool(rollback),
    )


def validate_trace_v2(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Validate swarm trace records against the public ``onb.trace.v2`` shape."""
    from onb.trace import TRACE_SCHEMA_V2, TRACE_V2_SPANS

    span_count = 0
    spans_by_role: Dict[str, int] = {}
    problems: List[str] = []
    for rec in records:
        if rec.get("schema") != TRACE_SCHEMA_V2:
            problems.append(f"unexpected schema {rec.get('schema')!r}")
        if rec.get("event") == "span":
            span = rec.get("span") or {}
            name = span.get("name")
            if name not in TRACE_V2_SPANS:
                problems.append(f"invalid span name {name!r}")
            data = span.get("data") or {}
            missing = {
                "role",
                "round",
                "pheromone_delta",
                "rollback",
            } - set(data)
            if missing:
                problems.append(f"span {name!r} missing keys {sorted(missing)}")
            for key in ("role", "round", "pheromone_delta", "rollback"):
                if key not in span:
                    problems.append(f"span {name!r} missing top-level {key!r}")
            span_count += 1
            role = str(data.get("role", "?"))
            spans_by_role[role] = spans_by_role.get(role, 0) + 1
    return {
        "schema": TRACE_SCHEMA_V2,
        "records": len(records),
        "spans": span_count,
        "spans_by_role": spans_by_role,
        "valid": not problems,
        "problems": problems,
    }


def _solve(
    solve_fn: Callable[
        [PuzzleSpec, Mapping[int, Sequence[Mapping[str, Any]]]],
        Any,
    ],
    header: PuzzleSpec,
    constraints_by_cid: Mapping[int, Sequence[Mapping[str, Any]]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    raw = solve_fn(header, constraints_by_cid)
    if isinstance(raw, tuple):
        result = dict(raw[0]) if raw else {}
        meta = dict(raw[1]) if len(raw) > 1 and isinstance(raw[1], Mapping) else {}
        return result, meta
    return dict(raw or {}), {}


def run_swarm_puzzle(
    *,
    puzzle_id: str,
    header: PuzzleSpec,
    initial_by_cid: Mapping[int, Sequence[Mapping[str, Any]]],
    initial_verifier_scores: Mapping[int, Mapping[str, Any]],
    solve_fn: Callable[
        [PuzzleSpec, Mapping[int, Sequence[Mapping[str, Any]]]], Any
    ],
    verifier_batch_fn: Callable[
        [PuzzleSpec, Sequence[Tuple[int, Sequence[Mapping[str, Any]]]]],
        Sequence[Mapping[str, Any]],
    ],
    rewriter_batch_fn: Callable[
        [PuzzleSpec, Sequence[int]], Sequence[Mapping[str, Any]]
    ],
    parser_b_batch_fn: Callable[
        [PuzzleSpec, Sequence[Tuple[int, str]]], Sequence[Mapping[str, Any]]
    ],
    board: CluePheromoneBoard,
    tau_flag: float,
    rho: float = DEFAULT_RHO,
    tau_pheromone: float = DEFAULT_TAU_PHEROMONE,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    trace: Optional[TraceRecorder] = None,
    rewrites_from_original: bool = True,
    suspect_selector_fn: Optional[Callable[..., Sequence[int]]] = None,
    parse_parser_b_output: Optional[
        Callable[[PuzzleSpec, int, str], Optional[Sequence[Mapping[str, Any]]]]
    ] = None,
) -> Dict[str, Any]:
    """Run one puzzle through <=R pheromone rounds on the SQLite blackboard."""
    job_id = str(puzzle_id)
    cids = list(range(1, len(header.clues) + 1))
    init_by_cid: Dict[int, List[Dict[str, Any]]] = {
        int(cid): [dict(n) for n in initial_by_cid.get(int(cid), [])]
        for cid in cids
    }
    p_yes_by_cid: Dict[int, float] = {
        int(cid): float(initial_verifier_scores[int(cid)]["p_yes"])
        for cid in cids
        if int(cid) in initial_verifier_scores
    }
    lo_by_cid: Dict[int, float] = {
        int(cid): float(initial_verifier_scores[int(cid)]["entailment_log_odds"])
        for cid in cids
        if int(cid) in initial_verifier_scores
    }
    initial_phero = {
        int(cid): (1.0 if p_yes_by_cid.get(int(cid), 1.0) >= float(tau_flag) else 0.0)
        for cid in cids
    }
    board.begin_puzzle(
        job_id,
        cids,
        initial_values=initial_phero,
        payload={"num_clues": len(cids), "entity_mode": header.entity_mode()},
    )
    emit_role_span(
        trace,
        "fork",
        turn_id=job_id,
        role=ROLE_PARSER_A,
        round_index=0,
        data={"initial_status_hint": "initial", "num_clues": len(cids)},
    )
    initial_result, initial_meta = _solve(solve_fn, header, init_by_cid)
    initial_status = str(initial_result.get("status"))
    initial_facts = facts_from_state(
        constraints_by_cid=init_by_cid,
        log_odds_by_cid=lo_by_cid,
        solver_result=initial_result,
        round_index=0,
    )
    board.commit(job_id, initial_facts, validator=None, status="initial")
    emit_role_span(
        trace,
        "grounding",
        turn_id=job_id,
        role=ROLE_VERIFIER,
        round_index=0,
        data={
            "initial_status": initial_status,
            "flagged": int(
                sum(1 for cid in cids if p_yes_by_cid.get(cid, 1.0) < float(tau_flag))
            ),
        },
    )

    all_clear = all(
        p_yes_by_cid.get(int(cid), 0.0) >= float(tau_flag) for cid in cids
    )
    skipped = bool(initial_status == STATUS_UNIQUE_SAT and all_clear)
    if skipped:
        emit_role_span(
            trace,
            "sync",
            turn_id=job_id,
            role=ROLE_BLACKBOARD,
            round_index=0,
            data={"skipped_untouched_unique_sat": True},
        )
        board.governor.finish_job(job_id, status="skipped_unique_sat")
        return {
            "puzzle_id": job_id,
            "initial_status": initial_status,
            "status": initial_status,
            "solution_table": initial_result.get("solution_table"),
            "initial_solution_table": initial_result.get("solution_table"),
            "unsat_core_clues": list(initial_result.get("unsat_core_clues") or []),
            "skipped": True,
            "skip_reason": "unique_sat_all_clues_clear_verifier",
            "rounds": 0,
            "initial_constraints": init_by_cid,
            "final_constraints": init_by_cid,
            "initial_verifier_scores": {
                str(c): {k: v for k, v in initial_verifier_scores[c].items()}
                for c in cids
                if c in initial_verifier_scores
            },
            "final_verifier_scores": {
                str(c): {k: v for k, v in initial_verifier_scores[c].items()}
                for c in cids
                if c in initial_verifier_scores
            },
            "rewriter_generated_tokens": 0,
            "parser_b_generated_tokens": 0,
            "extra_decode_tokens": 0,
            "role_events": {
                "verifier_calls": 0,
                "rewriter_calls": 0,
                "parser_b_calls": 0,
                "rewriter_used": 0,
                "accepted_rounds": 0,
                "rollback_rounds": 0,
                "candidate_cids": 0,
                "accepted_cids": 0,
            },
            "history": [],
            "final_facts": initial_facts,
            "pheromone_final": board.get(job_id),
            "trace_spans": [
                r for r in (trace.dump() if trace else []) if r.get("event") == "span"
            ],
            "trace_record_count": len(trace.dump()) if trace else 0,
            "initial_meta": initial_meta,
        }

    current_by_cid = {cid: [dict(n) for n in init_by_cid[cid]] for cid in cids}
    current_scores = {
        int(cid): dict(initial_verifier_scores[int(cid)])
        for cid in cids
        if int(cid) in initial_verifier_scores
    }
    current_result = initial_result
    current_facts = initial_facts
    current_status = initial_status
    current_p_yes = dict(p_yes_by_cid)
    role_events = {
        "verifier_calls": 0,
        "rewriter_calls": 0,
        "parser_b_calls": 0,
        "rewriter_used": 0,
        "accepted_rounds": 0,
        "rollback_rounds": 0,
        "candidate_cids": 0,
        "accepted_cids": 0,
    }
    history: List[Dict[str, Any]] = []
    rewriter_tokens_total = 0
    parser_b_tokens_total = 0
    rounds_run = 0
    prior_rewritten_clue: Dict[int, str] = {}
    selector = suspect_selector_fn or default_suspect_selector

    for round_index in range(1, int(max_rounds) + 1):
        current_phero = board.evaporate(
            job_id, rho=float(rho), round_index=round_index
        )
        suspects = list(
            selector(
                header=header,
                status=current_status,
                constraints_by_cid=current_by_cid,
                p_yes_by_cid=current_p_yes,
                tau_flag=float(tau_flag),
                solver_result=current_result,
                pheromone=current_phero,
                tau_pheromone=float(tau_pheromone),
            )
        )
        suspects = sorted(
            int(c) for c in suspects if 1 <= int(c) <= len(header.clues)
        )
        if not suspects:
            break
        rounds_run = int(round_index)
        for cid in suspects:
            if current_p_yes.get(cid, 1.0) >= float(tau_flag):
                board.deposit(
                    job_id, cid, -0.25, round_index=round_index, role=ROLE_BLACKBOARD
                )
        current_phero = board.get(job_id)

        # Role 3: frozen-host canonical rewriter (<=40 tokens, zero regexes).
        if bool(rewrites_from_original) or not prior_rewritten_clue:
            rewrite_header = header
        else:
            clues = [
                prior_rewritten_clue.get(cid, header.clues[cid - 1])
                for cid in cids
            ]
            rewrite_header = replace(header, clues=tuple(clues))
        rewrite_results = list(rewriter_batch_fn(rewrite_header, list(suspects)))
        role_events["rewriter_calls"] += len(rewrite_results)
        rewritten_by_cid: Dict[int, str] = {}
        for cid, res in zip(suspects, rewrite_results):
            toks = int(res.get("generated_tokens", 0) or 0)
            rewriter_tokens_total += toks
            original = rewrite_header.clues[int(cid) - 1]
            text, _ok = sanitize_rewriter_output(res.get("text", ""), original)
            if bool(res.get("used", True)) and text:
                role_events["rewriter_used"] += 1
            rewritten_by_cid[int(cid)] = text if text else original
            prior_rewritten_clue[int(cid)] = rewritten_by_cid[int(cid)]
        emit_role_span(
            trace,
            "constraint",
            turn_id=job_id,
            role=ROLE_REWRITER,
            round_index=round_index,
            data={
                "suspects": list(suspects),
                "rewritten": sum(
                    1
                    for cid in suspects
                    if rewritten_by_cid[int(cid)] != header.clues[int(cid) - 1]
                ),
            },
        )

        # Role 4: Parser B only on flagged/rewritten clues.
        flagged_cids = {
            int(cid)
            for cid in suspects
            if current_p_yes.get(int(cid), 1.0) < float(tau_flag)
        }
        parser_cids = [
            int(cid)
            for cid in suspects
            if int(cid) in flagged_cids
            or rewritten_by_cid[int(cid)] != header.clues[int(cid) - 1]
        ]
        parser_inputs = [(cid, rewritten_by_cid[int(cid)]) for cid in parser_cids]
        parser_results = (
            list(parser_b_batch_fn(header, parser_inputs)) if parser_inputs else []
        )
        role_events["parser_b_calls"] += len(parser_results)
        changed_by_cid: Dict[int, List[Dict[str, Any]]] = {}
        parser_meta: List[Dict[str, Any]] = []
        for (cid, rewritten_text), res in zip(parser_inputs, parser_results):
            toks = int(res.get("generated_tokens", 0) or 0)
            parser_b_tokens_total += toks
            nodes = res.get("constraints")
            if nodes is None and parse_parser_b_output is not None:
                nodes = parse_parser_b_output(
                    header, int(cid), str(res.get("text", ""))
                )
            if not nodes:
                parser_meta.append({"cid": int(cid), "parsed": False})
                continue
            new_nodes = clean_nodes(nodes)
            old_nodes = clean_nodes(current_by_cid[int(cid)])
            if new_nodes != old_nodes:
                changed_by_cid[int(cid)] = new_nodes
            parser_meta.append(
                {
                    "cid": int(cid),
                    "parsed": True,
                    "changed": new_nodes != old_nodes,
                    "rewritten": bool(
                        rewritten_text != header.clues[int(cid) - 1]
                    ),
                }
            )
        emit_role_span(
            trace,
            "constraint",
            turn_id=job_id,
            role=ROLE_PARSER_B,
            round_index=round_index,
            data={
                "suspects": list(suspects),
                "parser_cids": list(parser_cids),
                "changed_cids": sorted(changed_by_cid),
                "tokens": parser_b_tokens_total,
            },
        )
        role_events["candidate_cids"] += len(changed_by_cid)
        if not changed_by_cid:
            history.append(
                {
                    "round": int(round_index),
                    "suspects": list(suspects),
                    "status": current_status,
                    "changed_cids": [],
                    "accepted": False,
                    "rollback": False,
                    "reason": "no_changed_candidate",
                    "rewriter_tokens": sum(
                        int(r.get("generated_tokens", 0) or 0)
                        for r in rewrite_results
                    ),
                    "parser_b_tokens": sum(
                        int(r.get("generated_tokens", 0) or 0)
                        for r in parser_results
                    ),
                }
            )
            break

        # Build candidate and score changed clues with the inverse verifier.
        candidate_by_cid = {
            cid: [dict(n) for n in current_by_cid[cid]] for cid in cids
        }
        for cid, nodes in changed_by_cid.items():
            candidate_by_cid[int(cid)] = nodes
        changed_cids = sorted(changed_by_cid)
        verify_items = [
            (int(cid), changed_by_cid[int(cid)]) for cid in changed_cids
        ]
        new_scores_list = list(verifier_batch_fn(header, verify_items))
        role_events["verifier_calls"] += len(new_scores_list)
        candidate_scores = {
            int(cid): dict(current_scores[int(cid)])
            for cid in cids
            if int(cid) in current_scores
        }
        for cid, res in zip(changed_cids, new_scores_list):
            candidate_scores[int(cid)] = dict(res)
        candidate_log_odds = {
            int(cid): float(candidate_scores[int(cid)]["entailment_log_odds"])
            for cid in cids
            if int(cid) in candidate_scores
        }
        candidate_result, _candidate_meta = _solve(
            solve_fn, header, candidate_by_cid
        )
        candidate_facts = facts_from_state(
            constraints_by_cid=candidate_by_cid,
            log_odds_by_cid=candidate_log_odds,
            solver_result=candidate_result,
            round_index=round_index,
        )
        mean_log_odds_before = current_facts.get("mean_entailment_log_odds")
        patch = {
            str(int(cid)): clean_nodes(changed_by_cid[int(cid)])
            for cid in changed_cids
        }
        duplicate = board.has_attempt(job_id, patch)
        if duplicate:
            board.record_attempt(
                job_id,
                hop=round_index,
                patch=patch,
                target_ids=changed_cids,
                accepted=False,
                status="duplicate_rejected",
                diagnostic={"reason": "duplicate_patch"},
            )
            history.append(
                {
                    "round": int(round_index),
                    "suspects": list(suspects),
                    "changed_cids": changed_cids,
                    "status": str(candidate_result.get("status")),
                    "accepted": False,
                    "rollback": True,
                    "reason": "duplicate_patch",
                }
            )
            emit_role_span(
                trace,
                "rollback",
                turn_id=job_id,
                role=ROLE_BLACKBOARD,
                round_index=round_index,
                rollback=True,
                pheromone_delta=0.0,
                data={"reason": "duplicate_patch"},
            )
            break

        commit = board.commit(
            job_id,
            candidate_facts,
            validator=strict_entailment_validator,
            status="verified",
        )
        accepted = bool(commit.committed)
        if accepted:
            role_events["accepted_rounds"] += 1
            role_events["accepted_cids"] += len(changed_cids)
            current_by_cid = candidate_by_cid
            current_scores = candidate_scores
            current_p_yes = {
                int(cid): float(candidate_scores[int(cid)]["p_yes"])
                for cid in cids
                if int(cid) in candidate_scores
            }
            current_result = candidate_result
            current_status = str(candidate_result.get("status"))
            current_facts = candidate_facts
            delta_events = []
            for cid in changed_cids:
                board.deposit(
                    job_id,
                    cid,
                    0.25,
                    round_index=round_index,
                    role=ROLE_PARSER_B,
                )
                delta_events.append({"cid": int(cid), "delta": 0.25})
            emit_role_span(
                trace,
                "sync",
                turn_id=job_id,
                role=ROLE_BLACKBOARD,
                round_index=round_index,
                pheromone_delta=0.25,
                rollback=False,
                data={"accepted_cids": changed_cids, "deposits": delta_events},
            )
            board.record_attempt(
                job_id,
                hop=round_index,
                patch=patch,
                target_ids=changed_cids,
                accepted=True,
                status="accepted",
                diagnostic={
                    "candidate_status": current_status,
                    "mean_entailment_log_odds": candidate_facts.get(
                        "mean_entailment_log_odds"
                    ),
                },
            )
        else:
            role_events["rollback_rounds"] += 1
            emit_role_span(
                trace,
                "rollback",
                turn_id=job_id,
                role=ROLE_BLACKBOARD,
                round_index=round_index,
                pheromone_delta=0.0,
                rollback=True,
                data={
                    "reason": commit.reason,
                    "candidate_status": str(candidate_result.get("status")),
                    "previous_mean_log_odds": current_facts.get(
                        "mean_entailment_log_odds"
                    ),
                    "candidate_mean_log_odds": candidate_facts.get(
                        "mean_entailment_log_odds"
                    ),
                },
            )
            board.record_attempt(
                job_id,
                hop=round_index,
                patch=patch,
                target_ids=changed_cids,
                accepted=False,
                status="rolled_back",
                diagnostic={
                    "reason": commit.reason,
                    "candidate_status": str(candidate_result.get("status")),
                    "candidate_mean_entailment_log_odds": candidate_facts.get(
                        "mean_entailment_log_odds"
                    ),
                },
            )
        history.append(
            {
                "round": int(round_index),
                "suspects": list(suspects),
                "changed_cids": changed_cids,
                "status": str(candidate_result.get("status")),
                "accepted": accepted,
                "rollback": not accepted,
                "reason": None if accepted else commit.reason,
                "mean_entailment_log_odds_before": mean_log_odds_before,
                "candidate_mean_entailment_log_odds": candidate_facts.get(
                    "mean_entailment_log_odds"
                ),
                "rewriter_tokens": sum(
                    int(r.get("generated_tokens", 0) or 0)
                    for r in rewrite_results
                ),
                "parser_b_tokens": sum(
                    int(r.get("generated_tokens", 0) or 0)
                    for r in parser_results
                ),
                "parser_meta": parser_meta,
            }
        )
        if current_status == STATUS_UNIQUE_SAT:
            break

    board.governor.finish_job(job_id, status=str(current_status))
    final_phero = board.get(job_id)
    extra_tokens = int(rewriter_tokens_total + parser_b_tokens_total)
    trace_spans = [
        r for r in (trace.dump() if trace else []) if r.get("event") == "span"
    ]
    return {
        "puzzle_id": job_id,
        "initial_status": initial_status,
        "status": str(current_status),
        "solution_table": current_result.get("solution_table"),
        "initial_solution_table": initial_result.get("solution_table"),
        "unsat_core_clues": list(current_result.get("unsat_core_clues") or []),
        "skipped": False,
        "skip_reason": None,
        "rounds": int(rounds_run),
        "initial_constraints": init_by_cid,
        "final_constraints": current_by_cid,
        "initial_verifier_scores": {
            str(c): dict(initial_verifier_scores[c])
            for c in cids
            if c in initial_verifier_scores
        },
        "final_verifier_scores": {
            str(c): dict(current_scores[c])
            for c in cids
            if c in current_scores
        },
        "rewriter_generated_tokens": int(rewriter_tokens_total),
        "parser_b_generated_tokens": int(parser_b_tokens_total),
        "extra_decode_tokens": int(extra_tokens),
        "role_events": role_events,
        "history": history,
        "final_facts": current_facts,
        "attempts": list(board.governor.list_attempts(job_id)),
        "pheromone_final": final_phero,
        "trace_spans": trace_spans,
        "trace_record_count": len(trace.dump()) if trace else 0,
        "initial_meta": initial_meta,
    }
