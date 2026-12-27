"""Tiny solver-agnostic :class:`Oracle` protocol over ``onb.tool.v1`` shapes.

Existing Z3 / FOL behaviour in :mod:`onb_swarm.fol_compiler` is untouched; this
module simply names the small contract used by non-puzzle oracles and escalation
backends::

    verdict = oracle.check(state)  # Verdict(status, rank, blame_ids, feedback)

``status == "verified"`` is the terminal success signal, ``rank`` is the
monotonic score used by the escalation rollback gate, ``blame_ids`` identifies
the failing paths / rule IDs, and ``feedback`` carries tool diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

from onb.tool import SymbolicTool, ToolOutcome

from .escalation import (
    REASON_AMBIGUOUS,
    REASON_PARSE_FAIL,
    REASON_UNSAT_AFTER_REPAIR,
    TierProposal,
    compute_attempt_hash,
)

ORACLE_SCHEMA = "onb.oracle.v1"

STATUS_VERIFIED = "verified"
STATUS_FAILED = "unsat_after_repair"
STATUS_PARSE_FAIL = "parse_fail"
STATUS_AMBIGUOUS = "ambiguous"


@dataclass(frozen=True)
class Verdict:
    """Uniform non-puzzle verifier/tool verdict."""

    status: str
    rank: float
    blame_ids: Tuple[str, ...] = ()
    feedback: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", str(self.status))
        try:
            object.__setattr__(self, "rank", float(self.rank))
        except (TypeError, ValueError):
            object.__setattr__(self, "rank", 0.0)
        object.__setattr__(
            self, "blame_ids", tuple(str(x) for x in (self.blame_ids or ()))
        )
        object.__setattr__(self, "feedback", dict(self.feedback or {}))

    @property
    def ok(self) -> bool:
        return self.status in ("verified", "ok", "pass", "unique_sat", "consistent", "exec_ok")

    def to_tool_outcome(self) -> ToolOutcome:
        """Adapt to the public ``onb.tool.v1`` outcome shape."""
        return ToolOutcome(
            status=self.status,
            blame_ids=self.blame_ids,
            facts_json={
                "rank": float(self.rank),
                "verified": bool(self.ok),
                "feedback": dict(self.feedback),
            },
            diagnostics=dict(self.feedback),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": ORACLE_SCHEMA,
            "status": self.status,
            "rank": float(self.rank),
            "blame_ids": list(self.blame_ids),
            "feedback": dict(self.feedback),
        }


@runtime_checkable
class Oracle(Protocol):
    """Solver-agnostic oracle contract."""

    name: str

    def check(self, state: Mapping[str, Any]) -> Verdict: ...


class OracleTool(SymbolicTool):
    """Expose any :class:`Oracle` through the ``onb.tool.v1`` tool boundary."""

    schema = "onb.tool.v1"

    def __init__(self, oracle: Oracle, *, name: Optional[str] = None) -> None:
        self.oracle = oracle
        self.name = str(name or getattr(oracle, "name", "oracle"))

    def invoke(
        self,
        payload: Any,
        *,
        context: Optional[Mapping[str, Any]] = None,
    ) -> ToolOutcome:
        if isinstance(payload, Mapping) and "state" in payload:
            state = payload["state"]
        else:
            state = payload
        if not isinstance(state, Mapping):
            return ToolOutcome(
                status=STATUS_PARSE_FAIL,
                blame_ids=("$",),
                diagnostics={"error": "state must be a mapping"},
            )
        verdict = self.oracle.check(state)
        outcome = verdict.to_tool_outcome()
        if context:
            diagnostics = dict(outcome.diagnostics)
            diagnostics["context"] = dict(context)
            outcome = ToolOutcome(
                status=outcome.status,
                blame_ids=outcome.blame_ids,
                facts_json=outcome.facts_json,
                diagnostics=diagnostics,
            )
        return outcome


def _reason_for_status(status: str) -> Optional[str]:
    key = str(status).strip().lower()
    if key in ("verified", "ok", "pass", "unique_sat", "consistent"):
        return None
    if key in ("parse_fail", "parse_error"):
        return REASON_PARSE_FAIL
    if key in ("ambiguous", "multi_sat"):
        return REASON_AMBIGUOUS
    return REASON_UNSAT_AFTER_REPAIR


def proposal_from_oracle(
    item_id: str,
    candidate_state: Mapping[str, Any],
    oracle: Oracle,
    *,
    tokens: float = 0.0,
    attempt_hash: Optional[str] = None,
) -> TierProposal:
    """Evaluate an untrusted candidate state with an oracle and wrap it as a
    :class:`~onb_swarm.escalation.TierProposal`."""
    verdict = oracle.check(candidate_state)
    status = STATUS_VERIFIED if verdict.ok else verdict.status
    return TierProposal(
        item_id=str(item_id),
        state=dict(candidate_state),
        rank=float(verdict.rank),
        status=status,
        blame_ids=verdict.blame_ids,
        escalation_reason=_reason_for_status(verdict.status),
        tool_feedback=dict(verdict.feedback),
        attempt_hash=attempt_hash
        or compute_attempt_hash(state=dict(candidate_state), status=status),
        tokens=float(tokens),
    )


__all__ = [
    "ORACLE_SCHEMA",
    "STATUS_VERIFIED",
    "STATUS_FAILED",
    "STATUS_PARSE_FAIL",
    "STATUS_AMBIGUOUS",
    "Verdict",
    "Oracle",
    "OracleTool",
    "proposal_from_oracle",
]
