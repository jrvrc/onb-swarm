"""Clue grounding adapter over the public ``onb.grounding.v1`` contract."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from onb.grounding import GroundedBatch, GroundingResult, PassThroughGrounding


class ClueGroundingAdapter:
    """Thin pass-through grounding contract for clue-rewrite batches."""

    def __init__(self, contract: Any = None) -> None:
        self.contract = contract or PassThroughGrounding()

    @property
    def schema(self) -> str:
        return str(self.contract.schema)

    def scatter(self, clues: Sequence[str]) -> GroundedBatch:
        return self.contract.scatter_and_extract(tuple(clues))

    def sanity_gate(
        self,
        decoded_outputs: Any,
        raw_clues: Sequence[str],
        batch: GroundedBatch | None = None,
    ) -> GroundingResult:
        grounded = batch or self.scatter(raw_clues)
        return self.contract.sanity_gate(decoded_outputs, tuple(raw_clues), grounded)

    def describe(self) -> Mapping[str, Any]:
        return {
            "schema": self.schema,
            "pass_through": bool(getattr(self.contract, "pass_through", False)),
            "is_noop": bool(getattr(self.contract, "is_noop", False)),
        }
