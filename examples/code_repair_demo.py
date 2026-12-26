#!/usr/bin/env python
"""CPU mock-proposal demo: repair a buggy Python module across tiers using the
real ``EscalationPolicy`` + monotonic rollback loop and ``CodeTestOracle``.

Zero GPU, zero network, zero LLM calls.  Tier patches are scripted mock
proposals; every proposal is verified by actually running stdlib ``unittest``
inside ``CodeTestOracle``'s isolated temporary sandbox.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any, Dict, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from onb_swarm.code_oracle import CodeTestOracle  # noqa: E402
from onb_swarm.escalation import (  # noqa: E402
    EscalationItem,
    EscalationPolicy,
    StageBatchedBackend,
    list_escalation_rows,
    run_escalation,
)
from onb_swarm.oracle import proposal_from_oracle  # noqa: E402
from onb_swarm.pheromone import CluePheromoneBoard  # noqa: E402

BUGGY_STATS = '''\
def add(a, b):
    return a - b


def multiply(a, b):
    return a * b + 1


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def is_even(n):
    return n % 2 == 0
'''

TESTS_STATS = '''\
import unittest
from stats import add, clamp, is_even, multiply


class StatsTests(unittest.TestCase):
    def test_add(self):
        self.assertEqual(add(2, 3), 5)

    def test_multiply(self):
        self.assertEqual(multiply(3, 4), 12)

    def test_clamp(self):
        self.assertEqual(clamp(15, 0, 10), 10)

    def test_is_even(self):
        self.assertTrue(is_even(4))
        self.assertFalse(is_even(3))
'''

# Tier 0: partial fix (add) -> rank 2/4 to 3/4, accepted.
# Tier 1: fixes multiply but regresses clamp + is_even -> 2/4, rolled back.
# Tier 2: fixes everything while preserving prior gains -> 4/4 verified.
TIER_SOURCES = (
    '''\
def add(a, b):
    return a + b


def multiply(a, b):
    return a * b + 1


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def is_even(n):
    return n % 2 == 0
''',
    '''\
def add(a, b):
    return a + b


def multiply(a, b):
    return a * b


def clamp(x, lo, hi):
    return x


def is_even(n):
    return n % 2 == 1
''',
    '''\
def add(a, b):
    return a + b


def multiply(a, b):
    return a * b


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def is_even(n):
    return n % 2 == 0
''',
)
TIER_TOKENS = (40.0, 30.0, 20.0)


def _scripted_backend(tier: int, oracle: CodeTestOracle) -> StageBatchedBackend:
    source = TIER_SOURCES[tier]

    def batch_fn(items, batch_tier):
        proposals = []
        for item in items:
            candidate: Dict[str, Any] = copy.deepcopy(dict(item.state))
            candidate["files"]["stats"] = source
            proposals.append(
                proposal_from_oracle(
                    item.item_id,
                    candidate,
                    oracle,
                    tokens=TIER_TOKENS[tier],
                )
            )
        return proposals

    return StageBatchedBackend(batch_fn, name=f"scripted_patch_tier_{tier}")


def main() -> int:
    oracle = CodeTestOracle(timeout_s=10.0)
    initial_state: Mapping[str, Any] = {
        "files": {"stats": BUGGY_STATS, "test_stats": TESTS_STATS},
        "runner": "unittest",
    }
    initial_verdict = oracle.check(initial_state)
    board = CluePheromoneBoard(max_hops=8)
    item = EscalationItem(
        item_id="stats-module-1",
        state=copy.deepcopy(dict(initial_state)),
        tier=0,
        rank=initial_verdict.rank,
        verified=initial_verdict.ok,
        blame_ids=initial_verdict.blame_ids,
        locked_clues=("files.test_stats",),
        tool_feedback=initial_verdict.feedback,
        budget_left=200.0,
    )
    backends = [_scripted_backend(tier, oracle) for tier in range(len(TIER_SOURCES))]
    result = run_escalation(
        [item],
        backends,
        # Source patches touch "files.stats" while blame_ids are test IDs.
        policy=EscalationPolicy(
            mode="targeted", default_budget=200.0, blame_only=False
        ),
        board=board,
    )
    out = result["items"][item.item_id]

    print("Code Repair Demo (CPU-only, scripted mock proposals via CodeTestOracle)")
    print(
        f"Initial tests: passed={initial_verdict.feedback.get('passed')}/"
        f"{initial_verdict.feedback.get('total')} rank={initial_verdict.rank:.2f} "
        f"status={initial_verdict.status} blame_ids={list(initial_verdict.blame_ids)}"
    )
    for entry in out["history"]:
        print(
            f"  Tier {entry['tier']}: accepted={entry['accepted']} "
            f"rollback={entry['rollback']} rank={entry['rank']:.2f} "
            f"tokens={entry['tokens']:.0f} "
            f"reason={entry.get('reason') or entry.get('escalation_reason') or 'verified'}"
        )
    final_verdict = oracle.check(out["state"])
    print(
        f"Final: status={out['status']} verified={out['verified']} "
        f"tier={out['tier']} rank={out['rank']:.2f} "
        f"passed={final_verdict.feedback.get('passed')}/"
        f"{final_verdict.feedback.get('total')} blame_ids={list(out['blame_ids'])}"
    )
    locked_preserved = (
        out["state"]["files"]["test_stats"] == TESTS_STATS
    )
    print(f"Locked test file preserved: {locked_preserved} ('files.test_stats')")
    rows = list_escalation_rows(board, item_id=item.item_id)
    print(
        "Persisted escalation rows: "
        f"{[(r['tier'], r['status'], r['escalation_reason']) for r in rows]}"
    )
    assert initial_verdict.rank == 0.5
    assert out["verified"] is True and out["status"] == "verified"
    assert out["rank"] == 1.0 and out["tier"] == 2
    assert locked_preserved
    assert any(h["rollback"] for h in out["history"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
