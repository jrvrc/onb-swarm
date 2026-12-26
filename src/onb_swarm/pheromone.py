"""SQLite clue-pheromone blackboard built on ``onb.blackboard.v1``.

Each puzzle is one :class:`onb.blackboard.SQLiteGovernor` job.  The four
swarm roles communicate only through the pheromone table and revisioned
verified-fact snapshots — never through LLM-to-LLM prose.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from onb.blackboard import CommitResult, SQLiteGovernor, canonical_patch_signature

SWARM_SCHEMA = "onb.logic_swarm.v1"
DEFAULT_RHO = 0.2
DEFAULT_TAU_PHEROMONE = 0.5
DEFAULT_MAX_ROUNDS = 3
DEFAULT_REWRITER_MAX_TOKENS = 40

STATUS_UNIQUE_SAT = "unique_sat"
STATUS_MULTI_SAT = "multi_sat"
STATUS_UNSAT = "unsat"

ROLE_PARSER_A = "parser_a"
ROLE_VERIFIER = "inverse_verifier"
ROLE_REWRITER = "canonical_rewriter"
ROLE_PARSER_B = "parser_b"
ROLE_BLACKBOARD = "blackboard"


def sigmoid(x: float) -> float:
    x = float(x)
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def p_yes_from_logits(logit_yes: float, logit_no: float) -> float:
    """Calibrated two-label YES probability used by the inverse verifier."""
    return sigmoid(float(logit_yes) - float(logit_no))


def calibrate_verifier_threshold(
    positive_p_yes: Sequence[float],
    negative_p_yes: Sequence[float],
    *,
    max_false_alarm: float = 0.05,
) -> Dict[str, Any]:
    """Choose ``tau_flag`` on held-out synthetic validation (flag if ``p_yes < tau``).

    Positive = faithful translation (false alarm if flagged).  Negative =
    subtle hard negative (rejected if flagged).  Maximises hard-negative
    rejection subject to ``false_alarm <= max_false_alarm``.
    """
    pos = [float(x) for x in positive_p_yes]
    neg = [float(x) for x in negative_p_yes]
    if not pos or not neg:
        raise ValueError("calibration requires non-empty positive and negative scores")
    candidates = {0.0, 1.0}
    for x in pos + neg:
        candidates.add(max(0.0, min(1.0, float(x))))
        candidates.add(min(1.0, float(x) + 1e-9))
    best: Optional[tuple[float, float, float]] = None  # (rej, tau, far)
    for tau in sorted(candidates):
        far = sum(1 for x in pos if x < tau) / len(pos)
        if far > float(max_false_alarm) + 1e-12:
            continue
        rej = sum(1 for x in neg if x < tau) / len(neg)
        key = (rej, -far, float(tau))
        if best is None or key > (best[0], -best[2], best[1]):
            best = (rej, float(tau), far)
    if best is None:
        tau = 0.0
        far = 0.0
        rej = sum(1 for x in neg if x < tau) / len(neg)
    else:
        rej, tau, far = best
    return {
        "tau_flag": float(tau),
        "hard_negative_rejection": float(rej),
        "false_alarm_rate": float(far),
        "n_positive": len(pos),
        "n_negative": len(neg),
        "max_false_alarm": float(max_false_alarm),
        "positive_p_yes_mean": sum(pos) / len(pos),
        "negative_p_yes_mean": sum(neg) / len(neg),
        "positive_p_yes_min": min(pos),
        "negative_p_yes_max": max(neg),
    }


def strict_entailment_validator(
    candidate: Mapping[str, Any],
    previous: Mapping[str, Any],
) -> bool:
    """Rollback-on-regress plus ``unique_sat``-only replacement guard.

    Rules:

    1. If the committed facts are ``unique_sat``, a replacement candidate must
       also be ``unique_sat``.  Higher verifier log-odds can never justify
       degrading a solved unique-sat table to ``unsat``/``multi_sat``.  (This
       guard was added post-certification after ``lgp-test-2x5-9``.)
    2. The candidate must have strictly higher mean verifier entailment
       log-odds than the previous committed facts.
    """
    if not previous:
        return True
    if previous.get("status") == STATUS_UNIQUE_SAT:
        if candidate.get("status") != STATUS_UNIQUE_SAT:
            return False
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


class CluePheromoneBoard:
    """SQLite Governor + dispatch pheromone table (strict blackboard comms)."""

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        max_hops: int = DEFAULT_MAX_ROUNDS,
        rollback_on_regress: bool = True,
        rho: float = DEFAULT_RHO,
        tau_pheromone: float = DEFAULT_TAU_PHEROMONE,
    ) -> None:
        self.rho = float(rho)
        self.tau_pheromone = float(tau_pheromone)
        self.governor = SQLiteGovernor(
            path,
            max_hops=int(max_hops),
            rollback_on_regress=bool(rollback_on_regress),
        )
        self.governor.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS clue_pheromone (
                job_id TEXT NOT NULL,
                cid INTEGER NOT NULL,
                pheromone REAL NOT NULL,
                updated_round INTEGER NOT NULL DEFAULT 0,
                last_role TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (job_id, cid)
            )
            """
        )
        self.governor.connection.commit()

    @property
    def connection(self):
        return self.governor.connection

    def begin_puzzle(
        self,
        job_id: str,
        cids: Sequence[int],
        *,
        initial_values: Optional[Mapping[int, float]] = None,
        payload: Optional[Mapping[str, Any]] = None,
        kind: str = "zebra_swarm",
        max_hops: Optional[int] = None,
    ) -> None:
        self.governor.begin_job(
            str(job_id),
            kind=str(kind),
            payload=dict(payload or {}),
            max_hops=int(
                self.governor.config.max_hops if max_hops is None else max_hops
            ),
        )
        rows = []
        for cid in cids:
            val = float((initial_values or {}).get(int(cid), 1.0))
            rows.append(
                (str(job_id), int(cid), max(0.0, min(1.0, val)), 0, ROLE_PARSER_A)
            )
        self.connection.executemany(
            """
            INSERT OR REPLACE INTO clue_pheromone
                (job_id, cid, pheromone, updated_round, last_role)
            VALUES (?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.connection.commit()

    def set_pheromone(
        self,
        job_id: str,
        cid: int,
        value: float,
        *,
        round_index: int = 0,
        role: str = ROLE_BLACKBOARD,
    ) -> float:
        v = max(0.0, min(1.0, float(value)))
        self.connection.execute(
            """
            UPDATE clue_pheromone
               SET pheromone = ?, updated_round = ?, last_role = ?
             WHERE job_id = ? AND cid = ?
            """,
            (v, int(round_index), str(role), str(job_id), int(cid)),
        )
        self.connection.commit()
        return v

    def deposit(
        self,
        job_id: str,
        cid: int,
        delta: float,
        *,
        round_index: int = 0,
        role: str = ROLE_BLACKBOARD,
    ) -> float:
        current = self.get(job_id).get(int(cid), 0.0)
        return self.set_pheromone(
            job_id,
            int(cid),
            max(0.0, min(1.0, float(current) + float(delta))),
            round_index=round_index,
            role=role,
        )

    def evaporate(
        self,
        job_id: str,
        *,
        rho: Optional[float] = None,
        round_index: int = 0,
        role: str = ROLE_BLACKBOARD,
    ) -> Dict[int, float]:
        decay = self.rho if rho is None else float(rho)
        if decay < 0.0 or decay > 1.0:
            raise ValueError(f"rho must be in [0, 1], got {decay}")
        keep = 1.0 - decay
        self.connection.execute(
            """
            UPDATE clue_pheromone
               SET pheromone = pheromone * ?, updated_round = ?, last_role = ?
             WHERE job_id = ?
            """,
            (keep, int(round_index), str(role), str(job_id)),
        )
        self.connection.commit()
        return self.get(job_id)

    def get(self, job_id: str) -> Dict[int, float]:
        rows = self.connection.execute(
            "SELECT cid, pheromone FROM clue_pheromone WHERE job_id = ? ORDER BY cid",
            (str(job_id),),
        ).fetchall()
        return {int(r[0]): float(r[1]) for r in rows}

    def low_pheromone_cids(
        self, job_id: str, *, tau: Optional[float] = None
    ) -> List[int]:
        threshold = self.tau_pheromone if tau is None else float(tau)
        return sorted(
            cid for cid, val in self.get(job_id).items() if float(val) < threshold
        )

    def commit(
        self,
        job_id: str,
        facts: Mapping[str, Any],
        *,
        validator: Optional[
            Callable[[Mapping[str, Any], Mapping[str, Any]], bool]
        ] = None,
        status: str = "verified",
    ) -> CommitResult:
        return self.governor.commit_facts(
            str(job_id),
            facts,
            status=str(status),
            validator=validator,
        )

    def record_attempt(
        self,
        job_id: str,
        *,
        hop: int,
        patch: Any,
        target_ids: Sequence[Any],
        accepted: bool,
        status: str,
        diagnostic: Optional[Mapping[str, Any]] = None,
        scope: str = "clue_patch",
    ):
        return self.governor.record_attempt(
            str(job_id),
            hop=int(hop),
            patch=patch,
            scope=scope,
            status=str(status),
            accepted=bool(accepted),
            diagnostic=dict(diagnostic or {}),
            target_ids=list(target_ids),
        )

    def has_attempt(
        self, job_id: str, patch: Any, *, scope: str = "clue_patch"
    ) -> bool:
        sig = canonical_patch_signature(patch)
        return bool(self.governor.was_attempted(str(job_id), sig, scope=scope))
