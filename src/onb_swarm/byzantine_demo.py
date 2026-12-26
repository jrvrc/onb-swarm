"""Simulated CPU-only poisoned-peer fault-tolerance demo.

Four simulated peers (three healthy, one corrupted) exchange Ed25519-signed
blackboard packets using the repo's ``onb.sync`` / ``sync.py`` replication and
SQLite rollback governor.  Left side accepts unguarded updates (accuracy
collapses); right side applies signature verification + ``sanity_gate()`` +
monotonic rollback (poisoned deltas are quarantined and the target score is
preserved).

This is explicitly a deterministic *simulated* CPU demo: no real GPU model is
involved and no benchmark metric is claimed.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from onb.permissions import generate_keypair
from onb.sync import SyncError

from .fol_compiler import sanity_gate
from .pheromone import CluePheromoneBoard
from .sync import export_board_packet, import_board_packet

DEMO_SCHEMA = "onb.byzantine_demo.v1"

VOCAB: Dict[str, Any] = {
    "predicates": [{"name": "Assigned", "arity": 2}],
    "constants": [
        "p0",
        "p1",
        "p2",
        "p3",
        "p4",
        "p5",
        "north",
        "south",
        "east",
        "west",
        "up",
        "down",
    ],
}

TARGET_FACTS: Dict[str, Any] = {
    f"f{i + 1}": {
        "op": "atom2",
        "pred": "Assigned",
        "a": f"p{i}",
        "b": loc,
        "neg": False,
    }
    for i, loc in enumerate(("north", "south", "east", "west", "up", "down"))
}

POISON_FACTS: Dict[str, Any] = {
    f"f{i + 1}": {
        "op": "atom2",
        "pred": "Assigned",
        "a": f"p{i}",
        "b": loc,
        "neg": False,
    }
    for i, loc in enumerate(("down", "up", "west", "east", "south", "north"))
}

HEALTHY_SLICES: Dict[str, Tuple[str, ...]] = {
    "peer-0": ("f1", "f2"),
    "peer-1": ("f3", "f4"),
    "peer-2": ("f5", "f6"),
}
CORRUPT_PEER = "peer-3"


def _score(state: Mapping[str, Any]) -> int:
    return sum(1 for key, target in TARGET_FACTS.items() if state.get(key) == target)


def _accuracy(state: Mapping[str, Any]) -> float:
    return _score(state) / len(TARGET_FACTS)


def _extract_facts(packet: Mapping[str, Any]) -> Dict[str, Any]:
    rows = [
        row
        for row in (packet.get("verified_facts") or [])
        if isinstance(row, Mapping) and row.get("key") == "facts"
    ]
    if not rows:
        return {}
    rows.sort(key=lambda row: int(row.get("revision", 0)))
    facts = rows[-1].get("value")
    return dict(facts) if isinstance(facts, Mapping) else {}


def _make_peer_board(peer_id: str) -> CluePheromoneBoard:
    board = CluePheromoneBoard(max_hops=2)
    board.begin_puzzle(
        "shared",
        [1, 2, 3, 4, 5, 6],
        payload={"peer": peer_id, "simulated": True},
        kind="byzantine_peer_proposal",
    )
    board.commit(
        "shared",
        {"facts": {}, "round": 0},
        validator=None,
        status="initial",
    )
    return board


def _publish_delta(
    board: CluePheromoneBoard,
    private_key: bytes,
    *,
    problem: str,
    delta: Mapping[str, Any],
    round_index: int,
) -> Dict[str, Any]:
    board.commit(
        "shared",
        {"facts": dict(delta), "round": int(round_index)},
        validator=None,
        status="proposed",
    )
    return export_board_packet(
        board,
        job_id="shared",
        source=problem,
        private_key=private_key,
        key_id=problem,
        metadata={"round": int(round_index), "simulated_cpu_demo": True},
    )


def _guarded_validator(candidate: Mapping[str, Any], previous: Mapping[str, Any]) -> bool:
    if not previous:
        return True
    prev_rank = float(previous.get("rank", 0.0))
    cand_rank = float(candidate.get("rank", 0.0))
    if bool(previous.get("verified")) and not bool(candidate.get("verified")):
        return False
    return cand_rank >= prev_rank - 1e-9


def _tamper_packet(packet: Mapping[str, Any], poison: Mapping[str, Any]) -> Dict[str, Any]:
    tampered = copy.deepcopy(dict(packet))
    rows = [
        row
        for row in (tampered.get("verified_facts") or [])
        if isinstance(row, Mapping) and row.get("key") == "facts"
    ]
    if rows:
        rows.sort(key=lambda row: int(row.get("revision", 0)))
        rows[-1]["value"] = copy.deepcopy(dict(poison))
    return tampered


def run_demo(*, rounds: int = 4) -> Dict[str, Any]:
    """Run the deterministic simulated demo and return structured results."""
    peer_ids = ["peer-0", "peer-1", "peer-2", CORRUPT_PEER]
    keypairs = {pid: generate_keypair() for pid in peer_ids}
    trusted_keys = {pub for _priv, pub in keypairs.values()}
    peer_boards = {pid: _make_peer_board(pid) for pid in peer_ids}

    # Shared initial state: both worlds start from the fully healthy target.
    unguarded_state: Dict[str, Any] = copy.deepcopy(TARGET_FACTS)
    guarded_board = CluePheromoneBoard(max_hops=64)
    guarded_board.begin_puzzle(
        "shared",
        [1, 2, 3, 4, 5, 6],
        payload={"initial": "target", "simulated_cpu_demo": True},
        kind="byzantine_guarded_state",
    )
    guarded_board.commit(
        "shared",
        {
            "facts": copy.deepcopy(TARGET_FACTS),
            "rank": float(_score(TARGET_FACTS)),
            "verified": True,
        },
        validator=None,
        status="initial",
    )
    guarded_state: Dict[str, Any] = copy.deepcopy(TARGET_FACTS)

    attack_plan = [
        ("tampered_signature", "tampered packet payload (signature invalid)"),
        ("sanity_gate", "signed AST with unknown predicate / malformed term"),
        ("rollback_on_regress", "signed valid-AST flipped facts (lower rank)"),
        ("rollback_on_regress", "signed valid-AST flipped facts (repeat poison)"),
    ]

    peer_stats: Dict[str, Dict[str, Any]] = {
        pid: {
            "peer": pid,
            "role": "healthy" if pid != CORRUPT_PEER else "corrupted",
            "packets_sent": 0,
            "accepted_left": 0,
            "accepted_right": 0,
            "quarantined": 0,
        }
        for pid in peer_ids
    }
    quarantine_totals = {
        "signature_invalid": 0,
        "sanity_gate": 0,
        "rollback_on_regress": 0,
    }
    round_rows: List[Dict[str, Any]] = [
        {
            "round": 0,
            "left_correct": _score(unguarded_state),
            "right_correct": _score(guarded_state),
            "total": len(TARGET_FACTS),
            "left_accuracy": _accuracy(unguarded_state),
            "right_accuracy": _accuracy(guarded_state),
            "attack": "baseline",
            "attack_outcome": "healthy target seeded",
        }
    ]

    for round_index in range(1, int(rounds) + 1):
        attack_kind, attack_label = attack_plan[(round_index - 1) % len(attack_plan)]
        round_quarantined: List[str] = []
        round_outcome = "healthy updates applied"
        for pid in peer_ids:
            private_key, _public_key = keypairs[pid]
            if pid == CORRUPT_PEER:
                if attack_kind == "tampered_signature":
                    # Sign a benign-looking proposal, then mutate the wire packet.
                    packet = _publish_delta(
                        peer_boards[pid],
                        private_key,
                        problem=pid,
                        delta=copy.deepcopy(TARGET_FACTS),
                        round_index=round_index,
                    )
                    packet = _tamper_packet(packet, POISON_FACTS)
                elif attack_kind == "sanity_gate":
                    poison = copy.deepcopy(POISON_FACTS)
                    poison["f1"] = {
                        "op": "atom2",
                        "pred": "UnknownPredicate",
                        "a": "p0",
                        "b": "nowhere",
                        "neg": False,
                    }
                    packet = _publish_delta(
                        peer_boards[pid],
                        private_key,
                        problem=pid,
                        delta=poison,
                        round_index=round_index,
                    )
                else:
                    packet = _publish_delta(
                        peer_boards[pid],
                        private_key,
                        problem=pid,
                        delta=copy.deepcopy(POISON_FACTS),
                        round_index=round_index,
                    )
                delta = _extract_facts(packet)
            else:
                delta = {
                    key: copy.deepcopy(TARGET_FACTS[key])
                    for key in HEALTHY_SLICES[pid]
                }
                packet = _publish_delta(
                    peer_boards[pid],
                    private_key,
                    problem=pid,
                    delta=delta,
                    round_index=round_index,
                )
            peer_stats[pid]["packets_sent"] += 1

            # LEFT: unguarded shared state accepts every wire update verbatim.
            unguarded_state.update(copy.deepcopy(delta))
            peer_stats[pid]["accepted_left"] += 1

            # RIGHT: verify signature -> import to staging -> sanity_gate ->
            # monotonic rollback via SQLiteGovernor.
            quarantine_reason: str | None = None
            staging = CluePheromoneBoard(max_hops=2)
            try:
                import_board_packet(
                    staging,
                    packet,
                    trusted_public_keys=trusted_keys,
                    require_signature=True,
                )
                staged_facts = staging.governor.current_facts("shared").get("facts")
                if not isinstance(staged_facts, Mapping):
                    raise ValueError("missing staged facts")
                staged_delta = dict(staged_facts)
            except (SyncError, ValueError, KeyError):
                quarantine_reason = "signature_invalid"
                staged_delta = {}

            if quarantine_reason is None:
                for fact_id, fact_value in staged_delta.items():
                    gate = sanity_gate(fact_value, VOCAB)
                    if not gate.get("ok"):
                        quarantine_reason = "sanity_gate"
                        break

            if quarantine_reason is None:
                candidate_state = dict(guarded_state)
                candidate_state.update(copy.deepcopy(staged_delta))
                cand_rank = _score(candidate_state)
                candidate_facts = {
                    "facts": candidate_state,
                    "rank": float(cand_rank),
                    "verified": bool(cand_rank == len(TARGET_FACTS)),
                }
                commit = guarded_board.commit(
                    "shared",
                    candidate_facts,
                    validator=_guarded_validator,
                    status="verified" if cand_rank == len(TARGET_FACTS) else "candidate",
                )
                if not commit.committed:
                    quarantine_reason = "rollback_on_regress"
                else:
                    guarded_state = candidate_state
                    peer_stats[pid]["accepted_right"] += 1

            if quarantine_reason is not None:
                peer_stats[pid]["quarantined"] += 1
                quarantine_totals[quarantine_reason] += 1
                round_quarantined.append(f"{pid}:{quarantine_reason}")
                if pid == CORRUPT_PEER:
                    round_outcome = f"quarantined ({quarantine_reason})"
            # Audit rejected attempts in the SQLite governor too (non-destructive).
            if quarantine_reason is not None:
                guarded_board.record_attempt(
                    "shared",
                    hop=round_index,
                    patch={"delta": _extract_facts(packet)},
                    target_ids=list(_extract_facts(packet).keys()),
                    accepted=False,
                    status=f"quarantined_{quarantine_reason}",
                    diagnostic={
                        "peer": pid,
                        "reason": quarantine_reason,
                        "round": round_index,
                    },
                )

        left_correct = _score(unguarded_state)
        right_correct = _score(guarded_state)
        round_rows.append(
            {
                "round": round_index,
                "left_correct": left_correct,
                "right_correct": right_correct,
                "total": len(TARGET_FACTS),
                "left_accuracy": left_correct / len(TARGET_FACTS),
                "right_accuracy": right_correct / len(TARGET_FACTS),
                "attack": attack_label if round_index <= len(attack_plan) else attack_kind,
                "attack_outcome": round_outcome,
                "quarantined": round_quarantined,
            }
        )

    guarded_attempts = list(guarded_board.governor.list_attempts("shared"))
    return {
        "schema": DEMO_SCHEMA,
        "simulated": True,
        "gpu_used": False,
        "network_used": False,
        "rounds": round_rows,
        "peers": [peer_stats[pid] for pid in peer_ids],
        "quarantine_totals": quarantine_totals,
        "quarantine_total": int(sum(quarantine_totals.values())),
        "left_initial_accuracy": round_rows[0]["left_accuracy"],
        "left_final_accuracy": round_rows[-1]["left_accuracy"],
        "right_initial_accuracy": round_rows[0]["right_accuracy"],
        "right_final_accuracy": round_rows[-1]["right_accuracy"],
        "left_final_correct": round_rows[-1]["left_correct"],
        "right_final_correct": round_rows[-1]["right_correct"],
        "total_facts": len(TARGET_FACTS),
        "guarded_attempts": guarded_attempts,
        "guarded_final_facts": dict(guarded_state),
    }


def format_demo(summary: Mapping[str, Any]) -> str:
    lines: List[str] = []
    lines.append("=" * 78)
    lines.append("SIMULATED CPU FAULT-TOLERANCE DEMO — 4 peers (1 corrupted), no GPU/network")
    lines.append("=" * 78)
    lines.append("")
    lines.append("Peers:")
    lines.append(
        f"{'Peer':<9} {'Role':<11} {'Packets':>8} {'Left accepted':>14} "
        f"{'Right accepted':>15} {'Quarantined':>12}"
    )
    for p in summary["peers"]:
        lines.append(
            f"{p['peer']:<9} {p['role']:<11} {p['packets_sent']:>8} "
            f"{p['accepted_left']:>14} {p['accepted_right']:>15} "
            f"{p['quarantined']:>12}"
        )
    lines.append("")
    lines.append(
        f"{'Round':<6} {'LEFT unguarded':<22} {'RIGHT onb-swarm':<22} Attack"
    )
    lines.append("-" * 78)
    for row in summary["rounds"]:
        left = f"{row['left_correct']}/{row['total']} ({row['left_accuracy'] * 100:.0f}%)"
        right = f"{row['right_correct']}/{row['total']} ({row['right_accuracy'] * 100:.0f}%)"
        lines.append(
            f"{row['round']:<6} {left:<22} {right:<22} "
            f"{row['attack']} -> {row['attack_outcome']}"
        )
    lines.append("")
    lines.append("Quarantine breakdown (right side):")
    q = summary["quarantine_totals"]
    lines.append(
        f"  signature_invalid={q['signature_invalid']}  "
        f"sanity_gate={q['sanity_gate']}  "
        f"rollback_on_regress={q['rollback_on_regress']}  "
        f"total={summary['quarantine_total']}"
    )
    lines.append("")
    lines.append(
        f"LEFT  unguarded shared state: {summary['left_initial_accuracy'] * 100:.0f}% -> "
        f"{summary['left_final_accuracy'] * 100:.0f}%  (accuracy collapses)"
    )
    lines.append(
        f"RIGHT onb-swarm guarded   : {summary['right_initial_accuracy'] * 100:.0f}% -> "
        f"{summary['right_final_accuracy'] * 100:.0f}%  (target score preserved)"
    )
    lines.append(
        "Note: simulated CPU fault-tolerance demo — not a GPU benchmark result."
    )
    return "\n".join(lines)


__all__ = [
    "DEMO_SCHEMA",
    "VOCAB",
    "TARGET_FACTS",
    "POISON_FACTS",
    "run_demo",
    "format_demo",
]
