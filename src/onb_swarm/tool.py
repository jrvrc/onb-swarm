"""Symbolic solver adapter over the public ``onb.tool.v1`` boundary."""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Tuple

from onb.tool import SymbolicTool, ToolOutcome

from .orchestrator import PuzzleSpec, _solve


class CallableSolverTool(SymbolicTool):
    """Wrap a deterministic ``solve_fn(header, constraints_by_cid)`` tool.

    Returns the standard immutable :class:`onb.tool.ToolOutcome` with
    ``status``, ``blame_ids`` (unsat core clues) and ``facts_json``.
    """

    name = "swarm_constraint_solver"

    def __init__(
        self,
        solve_fn: Callable[
            [PuzzleSpec, Mapping[int, Any]],
            Any,
        ],
    ) -> None:
        self._solve_fn = solve_fn

    def invoke(
        self,
        payload: Any,
        *,
        context: Optional[Mapping[str, Any]] = None,
    ) -> ToolOutcome:
        if not isinstance(payload, Mapping):
            raise TypeError("payload must be a mapping with header and constraints_by_cid")
        header = payload["header"]
        constraints = payload["constraints_by_cid"]
        result, meta = _solve(self._solve_fn, header, constraints)
        blame = tuple(str(c) for c in (result.get("unsat_core_clues") or []))
        return ToolOutcome(
            status=str(result.get("status", "unknown")),
            blame_ids=blame,
            facts_json=result,
            diagnostics=meta,
        )
