#!/usr/bin/env python
"""Runnable CPU-only demo: JSON policy/schema repair through the exact same
blackboard + rollback + N-tier EscalationPolicy loop used by puzzle swarms.

Zero network, zero LLM/GPU calls; scripted mock proposals only.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from onb_swarm.escalation import (  # noqa: E402
    EscalationItem,
    EscalationPolicy,
    StageBatchedBackend,
    list_escalation_rows,
    run_escalation,
)
from onb_swarm.oracle import OracleTool, proposal_from_oracle  # noqa: E402
from onb_swarm.pheromone import CluePheromoneBoard  # noqa: E402
from onb_swarm.schema_repair import (  # noqa: E402
    DEFAULT_BROKEN_POLICY,
    DEFAULT_VALID_POLICY,
    PolicyRepairOracle,
    apply_policy_patch,
    path_get,
)

TIER_PATCHES = (
    {"service.replicas": 3, "service.timeout_ms": 1500},
    {"limits.max_batch": 8},
    {"security.require_tls": True, "retry.attempts": 2},
)
TIER_TOKENS = (40.0, 25.0, 15.0)


def _scripted_backend(tier: int, oracle: PolicyRepairOracle) -> StageBatchedBackend:
    patch = dict(TIER_PATCHES[tier])

    def batch_fn(items, batch_tier):
        proposals = []
        for item in items:
            candidate = apply_policy_patch(item.state, patch)
            proposals.append(
                proposal_from_oracle(
                    item.item_id,
                    candidate,
                    oracle,
                    tokens=TIER_TOKENS[tier],
                )
            )
        return proposals

    def unload_fn():
        # Model the "one tier backend resident at a time" VRAM contract.
        return None

    return StageBatchedBackend(
        batch_fn,
        name=f"scripted_tier_{tier}",
        unload_fn=unload_fn,
    )


def main() -> int:
    oracle = PolicyRepairOracle()
    initial_verdict = oracle.check(DEFAULT_BROKEN_POLICY)
    board = CluePheromoneBoard(max_hops=8)
    item = EscalationItem(
        item_id="policy-config-1",
        state=copy.deepcopy(DEFAULT_BROKEN_POLICY),
        tier=0,
        rank=initial_verdict.rank,
        verified=initial_verdict.ok,
        blame_ids=initial_verdict.blame_ids,
        locked_clues=(
            "service.name",
            "limits.max_tokens",
            "security.allowed_origins",
            "retry.backoff_ms",
        ),
        tool_feedback=initial_verdict.feedback,
        budget_left=100.0,
    )
    backends = [_scripted_backend(tier, oracle) for tier in range(len(TIER_PATCHES))]
    result = run_escalation(
        [item],
        backends,
        policy=EscalationPolicy(mode="targeted", default_budget=100.0),
        board=board,
    )
    out = result["items"][item.item_id]
    tool_outcome = OracleTool(oracle).invoke({"state": out["state"]})

    print("JSON Policy / Schema Repair Demo (CPU-only, scripted mock proposals)")
    print(
        f"Initial check: rank={initial_verdict.rank:.0f}/{len(oracle.rules)} "
        f"status={initial_verdict.status} blame_ids={list(initial_verdict.blame_ids)}"
    )
    for entry in out["history"]:
        print(
            f"  Tier {entry['tier']}: accepted={entry['accepted']} "
            f"rank={entry['rank']:.0f}/{len(oracle.rules)} "
            f"tokens={entry['tokens']:.0f} "
            f"budget_left={entry['budget_left']:.0f} "
            f"reason={entry.get('escalation_reason') or entry.get('reason') or 'verified'}"
        )
    print(
        f"Final: status={out['status']} verified={out['verified']} "
        f"tier={out['tier']} rank={out['rank']:.0f}/{len(oracle.rules)} "
        f"blame_ids={out['blame_ids']}"
    )
    print(
        f"Oracle onb.tool.v1 adapter: status={tool_outcome.status} "
        f"ok={tool_outcome.ok} blame_ids={list(tool_outcome.blame_ids)}"
    )
    locked_preserved = all(
        path_get(out["state"], tuple(k.split("."))) == path_get(DEFAULT_VALID_POLICY, tuple(k.split(".")))
        for k in item.locked_clues
    )
    print(
        "Locked clues preserved: "
        f"{locked_preserved} {list(item.locked_clues)}"
    )
    rows = list_escalation_rows(board, item_id=item.item_id)
    print(
        "Persisted escalation rows: "
        f"{[(r['tier'], r['status'], r['escalation_reason']) for r in rows]}"
    )
    print("Final policy config:")
    print(json.dumps(out["state"], indent=2, sort_keys=True))
    assert out["verified"] is True and out["status"] == "verified"
    assert out["tier"] == 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
