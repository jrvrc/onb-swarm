"""N-tier :class:`EscalationPolicy` over the ONB blackboard/rollback contracts.

The policy runs **stage-batched** escalation: every unresolved item is processed
at Tier ``t`` in one batch, escalated rows are persisted to SQLite, and only
then does execution advance to Tier ``t + 1``.  That means at most one tier
backend (one model) needs to be resident at a time.

Every tier output is an untrusted :class:`TierProposal` and is checked by the
same monotonic-rank + non-destructive rollback gate before it can replace the
last accepted blackboard facts.  A proposal may only patch ``blame_ids`` and
may never mutate ``locked_clues``.

For scientific ablations, ``EscalationPolicy(mode="random_escalation", ...)``
passes exactly the same items through randomly selected escalation decisions at
a matched rate (or matched per-tier counts), while keeping the same acceptance
gate.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import random
import urllib.request
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

from .pheromone import CluePheromoneBoard

ESCALATION_SCHEMA = "onb.escalation.v1"

REASON_UNSAT_AFTER_REPAIR = "unsat_after_repair"
REASON_PARSE_FAIL = "parse_fail"
REASON_AMBIGUOUS = "ambiguous"
REASON_AB_DISAGREEMENT = "ab_disagreement"
REASON_VERIFIER_VETO = "verifier_veto"
REASON_THRASH_DETECTED = "thrash_detected"

ESCALATION_REASONS = frozenset(
    {
        REASON_UNSAT_AFTER_REPAIR,
        REASON_PARSE_FAIL,
        REASON_AMBIGUOUS,
        REASON_AB_DISAGREEMENT,
        REASON_VERIFIER_VETO,
        REASON_THRASH_DETECTED,
    }
)

STATUS_PENDING = "pending"
STATUS_PROPOSED = "proposed"
STATUS_ESCALATED = "escalated"
STATUS_VERIFIED = "verified"
STATUS_EXHAUSTED = "exhausted"
STATUS_BUDGET_EXHAUSTED = "budget_exhausted"
STATUS_THRASH_DETECTED = "thrash_detected"
STATUS_STOPPED_NOT_ESCALATED = "stopped_not_escalated"

VERIFIED_STATUSES = frozenset({"verified", "unique_sat", "consistent", "ok", "pass"})
FAILURE_STATUS_TO_REASON = {
    "parse_fail": REASON_PARSE_FAIL,
    "parse_error": REASON_PARSE_FAIL,
    "ambiguous": REASON_AMBIGUOUS,
    "multi_sat": REASON_AMBIGUOUS,
    "ab_disagreement": REASON_AB_DISAGREEMENT,
    "disagreement": REASON_AB_DISAGREEMENT,
    "verifier_veto": REASON_VERIFIER_VETO,
    "rejected": REASON_UNSAT_AFTER_REPAIR,
    "unsat": REASON_UNSAT_AFTER_REPAIR,
    "unsat_after_repair": REASON_UNSAT_AFTER_REPAIR,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _json_loads(text: Any, default: Any) -> Any:
    if text is None:
        return default
    try:
        return json.loads(str(text))
    except Exception:
        return default


def _derive_reason(status: Any, explicit: Optional[str] = None) -> str:
    if explicit is not None:
        if explicit not in ESCALATION_REASONS:
            raise ValueError(
                f"escalation_reason {explicit!r} not in {sorted(ESCALATION_REASONS)}"
            )
        return str(explicit)
    key = str(status or "").strip().lower()
    return FAILURE_STATUS_TO_REASON.get(key, REASON_UNSAT_AFTER_REPAIR)


def compute_attempt_hash(
    *,
    patch: Optional[Mapping[str, Any]] = None,
    state: Optional[Mapping[str, Any]] = None,
    status: Optional[str] = None,
) -> str:
    """Stable hash used to detect duplicate/looping proposals."""
    payload: Dict[str, Any] = {}
    if patch is not None:
        payload["patch"] = dict(patch)
    if state is not None:
        payload["state"] = dict(state)
    if not payload and status is not None:
        payload["status"] = str(status)
    return hashlib.sha256(_json_dumps(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EscalationItem:
    """One blackboard row moving through the escalation cascade."""

    item_id: str
    state: Mapping[str, Any] = field(default_factory=dict)
    tier: int = 0
    status: str = STATUS_PENDING
    escalation_reason: Optional[str] = None
    blame_ids: Tuple[str, ...] = ()
    locked_clues: Tuple[str, ...] = ()
    tool_feedback: Mapping[str, Any] = field(default_factory=dict)
    attempt_hash: str = ""
    budget_left: float = 10.0
    rank: float = 0.0
    verified: bool = False
    seen_attempt_hashes: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "item_id", str(self.item_id))
        object.__setattr__(self, "state", dict(self.state or {}))
        object.__setattr__(self, "tier", int(self.tier))
        object.__setattr__(self, "status", str(self.status))
        if self.escalation_reason is not None:
            if self.escalation_reason not in ESCALATION_REASONS:
                raise ValueError(
                    f"unknown escalation_reason {self.escalation_reason!r}"
                )
        object.__setattr__(
            self, "blame_ids", tuple(str(x) for x in (self.blame_ids or ()))
        )
        object.__setattr__(
            self, "locked_clues", tuple(str(x) for x in (self.locked_clues or ()))
        )
        object.__setattr__(self, "tool_feedback", dict(self.tool_feedback or {}))
        object.__setattr__(self, "budget_left", float(self.budget_left))
        object.__setattr__(self, "rank", float(self.rank))
        object.__setattr__(self, "verified", bool(self.verified))
        object.__setattr__(
            self,
            "seen_attempt_hashes",
            tuple(str(x) for x in (self.seen_attempt_hashes or ())),
        )

    def to_blackboard_payload(self) -> Dict[str, Any]:
        """Minimal serializable escalation row payload."""
        return {
            "item_id": self.item_id,
            "tier": int(self.tier),
            "status": self.status,
            "escalation_reason": self.escalation_reason,
            "blame_ids": list(self.blame_ids),
            "locked_clues": list(self.locked_clues),
            "tool_feedback": dict(self.tool_feedback),
            "attempt_hash": str(self.attempt_hash),
            "budget_left": float(self.budget_left),
            "state": dict(self.state),
            "rank": float(self.rank),
            "verified": bool(self.verified),
        }


@dataclass(frozen=True)
class TierProposal:
    """Untrusted output from a tier backend."""

    item_id: str
    state: Optional[Mapping[str, Any]] = None
    patch: Optional[Mapping[str, Any]] = None
    rank: Optional[float] = None
    status: str = STATUS_PROPOSED
    blame_ids: Tuple[str, ...] = ()
    escalation_reason: Optional[str] = None
    tool_feedback: Mapping[str, Any] = field(default_factory=dict)
    attempt_hash: Optional[str] = None
    tokens: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "item_id", str(self.item_id))
        if self.state is not None:
            object.__setattr__(self, "state", dict(self.state))
        if self.patch is not None:
            object.__setattr__(self, "patch", dict(self.patch))
        if self.rank is not None:
            object.__setattr__(self, "rank", float(self.rank))
        object.__setattr__(self, "status", str(self.status))
        object.__setattr__(
            self, "blame_ids", tuple(str(x) for x in (self.blame_ids or ()))
        )
        if self.escalation_reason is not None:
            if self.escalation_reason not in ESCALATION_REASONS:
                raise ValueError(
                    f"unknown escalation_reason {self.escalation_reason!r}"
                )
        object.__setattr__(self, "tool_feedback", dict(self.tool_feedback or {}))
        if self.attempt_hash is not None:
            object.__setattr__(self, "attempt_hash", str(self.attempt_hash))
        object.__setattr__(self, "tokens", max(0.0, float(self.tokens)))

    @property
    def verified(self) -> bool:
        return str(self.status).strip().lower() in VERIFIED_STATUSES


def coerce_proposal(item_id: str, value: Any) -> TierProposal:
    if isinstance(value, TierProposal):
        if value.item_id != str(item_id):
            return replace(value, item_id=str(item_id))
        return value
    if not isinstance(value, Mapping):
        raise TypeError(f"tier backend must return TierProposal or mapping, got {type(value).__name__}")
    payload = dict(value)
    payload.setdefault("item_id", str(item_id))
    allowed = {
        "item_id",
        "state",
        "patch",
        "rank",
        "status",
        "blame_ids",
        "escalation_reason",
        "tool_feedback",
        "attempt_hash",
        "tokens",
    }
    payload = {k: v for k, v in payload.items() if k in allowed}
    return TierProposal(**payload)


def monotonic_rank_validator(
    candidate: Mapping[str, Any],
    previous: Mapping[str, Any],
) -> bool:
    """Non-destructive monotonic-rank + rollback gate.

    * A lower rank can never replace a committed state.
    * A verified state can never be replaced by an unverified state.
    * Equal-rank changes are only allowed when they promote an unverified state
      to verified (no zero-progress churn).
    """
    if not previous:
        return True
    try:
        prev_rank = float(previous.get("rank", 0.0))
        cand_rank = float(candidate.get("rank", prev_rank))
    except (TypeError, ValueError):
        return False
    prev_verified = bool(previous.get("verified", False))
    cand_verified = bool(candidate.get("verified", False))
    if prev_verified and not cand_verified:
        return False
    if cand_rank < prev_rank - 1e-9:
        return False
    if cand_rank > prev_rank + 1e-9:
        return True
    if cand_verified and not prev_verified:
        return True
    return False


def _call_local(fn: Callable[..., Any], item: EscalationItem, tier: int) -> Any:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(item)
    params = list(sig.parameters.values())
    if "tier" in sig.parameters:
        return fn(item, tier=tier)
    positional = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 2:
        return fn(item, tier)
    return fn(item)


@runtime_checkable
class TierBackend(Protocol):
    """Pluggable tier backend contract."""

    name: str

    def propose_batch(
        self,
        items: Sequence[EscalationItem],
        *,
        tier: int,
    ) -> Sequence[TierProposal | Mapping[str, Any]]: ...


class LocalTierBackend:
    """Run a local callable per item over the tier batch."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        name: str = "local",
        unload_fn: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.fn = fn
        self.name = str(name)
        self._unload_fn = unload_fn
        self.unload_calls = 0

    def propose_batch(
        self,
        items: Sequence[EscalationItem],
        *,
        tier: int,
    ) -> List[TierProposal]:
        return [
            coerce_proposal(item.item_id, _call_local(self.fn, item, int(tier)))
            for item in items
        ]

    def unload(self) -> None:
        self.unload_calls += 1
        if self._unload_fn is not None:
            self._unload_fn()


class StageBatchedBackend:
    """Stage-batched backend: one batch call per tier, with unload hook."""

    def __init__(
        self,
        batch_fn: Callable[[Sequence[EscalationItem], int], Sequence[Any]],
        *,
        name: str = "stage_batched",
        unload_fn: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.batch_fn = batch_fn
        self.name = str(name)
        self._unload_fn = unload_fn
        self.batch_calls: List[int] = []
        self.unload_calls = 0

    def propose_batch(
        self,
        items: Sequence[EscalationItem],
        *,
        tier: int,
    ) -> List[TierProposal]:
        batch = list(items)
        self.batch_calls.append(int(tier))
        proposals = [coerce_proposal(i.item_id, p) for i, p in zip(batch, list(self.batch_fn(batch, int(tier))))]
        if len(proposals) < len(batch):
            known = {p.item_id for p in proposals}
            for item in batch:
                if item.item_id not in known:
                    proposals.append(
                        coerce_proposal(
                            item.item_id,
                            {
                                "status": "parse_fail",
                                "escalation_reason": REASON_PARSE_FAIL,
                                "tool_feedback": {"error": "missing_batch_proposal"},
                            },
                        )
                    )
        return proposals

    def unload(self) -> None:
        self.unload_calls += 1
        if self._unload_fn is not None:
            self._unload_fn()


class RemoteHttpTierBackend:
    """Remote HTTP backend stub (injectable transport for CPU tests).

    ``transport`` receives a request mapping
    ``{"method": "POST", "url": endpoint, "body": ..., "headers": ...}`` and
    must return either a list of proposal mappings or ``{"proposals": [...]}``.
    By default it posts JSON via :mod:`urllib.request`; no network call happens
    unless ``propose_batch`` is actually invoked with no injected transport.
    """

    def __init__(
        self,
        endpoint: str,
        *,
        transport: Optional[Callable[[Mapping[str, Any]], Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
        timeout: float = 5.0,
        name: str = "remote_http_stub",
    ) -> None:
        self.endpoint = str(endpoint)
        self.transport = transport
        self.headers = dict(headers or {})
        self.timeout = float(timeout)
        self.name = str(name)
        self.unload_calls = 0

    def _default_transport(self, request: Mapping[str, Any]) -> Any:
        data = _json_dumps(request.get("body", {})).encode("utf-8")
        headers = {"Content-Type": "application/json", **dict(request.get("headers") or {})}
        http_req = urllib.request.Request(
            str(request["url"]), data=data, headers=headers, method="POST"
        )
        with urllib.request.urlopen(http_req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def propose_batch(
        self,
        items: Sequence[EscalationItem],
        *,
        tier: int,
    ) -> List[TierProposal]:
        body = {
            "schema": ESCALATION_SCHEMA,
            "tier": int(tier),
            "items": [item.to_blackboard_payload() for item in items],
        }
        request = {
            "method": "POST",
            "url": self.endpoint,
            "headers": dict(self.headers),
            "body": body,
        }
        transport = self.transport or self._default_transport
        response = transport(request)
        if isinstance(response, (bytes, bytearray)):
            response = json.loads(response.decode("utf-8"))
        elif isinstance(response, str):
            response = json.loads(response)
        if isinstance(response, Mapping):
            raw = response.get("proposals")
            if raw is None:
                raw = []
        else:
            raw = response
        by_id: Dict[str, TierProposal] = {}
        for idx, value in enumerate(raw or []):
            fallback_id = items[idx].item_id if idx < len(items) else str(idx)
            if isinstance(value, Mapping) and value.get("item_id") is None:
                value = {**dict(value), "item_id": fallback_id}
            proposal = coerce_proposal(fallback_id, value)
            by_id[proposal.item_id] = proposal
        return [
            by_id.get(
                item.item_id,
                coerce_proposal(
                    item.item_id,
                    {
                        "status": "parse_fail",
                        "escalation_reason": REASON_PARSE_FAIL,
                        "tool_feedback": {"error": "missing_remote_proposal"},
                    },
                ),
            )
            for item in items
        ]

    def unload(self) -> None:
        self.unload_calls += 1


@dataclass(frozen=True)
class EscalationPolicy:
    """N-tier escalation policy (targeted or matched-rate random control)."""

    mode: str = "targeted"
    random_rate: Optional[float] = None
    random_seed: int = 0
    matched_escalation_counts: Optional[Tuple[int, ...]] = None
    default_budget: float = 10.0
    initial_tier: int = 0
    blame_only: bool = True
    max_tiers: Optional[int] = None

    def __post_init__(self) -> None:
        mode = str(self.mode)
        if mode not in ("targeted", "random_escalation"):
            raise ValueError("mode must be 'targeted' or 'random_escalation'")
        object.__setattr__(self, "mode", mode)
        if self.random_rate is not None:
            rate = float(self.random_rate)
            if rate < 0.0 or rate > 1.0:
                raise ValueError("random_rate must be in [0, 1]")
            object.__setattr__(self, "random_rate", rate)
        if self.matched_escalation_counts is not None:
            object.__setattr__(
                self,
                "matched_escalation_counts",
                tuple(int(x) for x in self.matched_escalation_counts),
            )
        object.__setattr__(self, "default_budget", float(self.default_budget))
        object.__setattr__(self, "initial_tier", int(self.initial_tier))
        if self.max_tiers is not None:
            object.__setattr__(self, "max_tiers", int(self.max_tiers))


_ESCALATION_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS escalation_rows (
    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id TEXT NOT NULL,
    tier INTEGER NOT NULL,
    status TEXT NOT NULL,
    escalation_reason TEXT,
    blame_ids_json TEXT NOT NULL DEFAULT '[]',
    locked_clues_json TEXT NOT NULL DEFAULT '[]',
    tool_feedback_json TEXT NOT NULL DEFAULT '{}',
    attempt_hash TEXT NOT NULL DEFAULT '',
    budget_left REAL NOT NULL DEFAULT 0.0,
    rank REAL NOT NULL DEFAULT 0.0,
    verified INTEGER NOT NULL DEFAULT 0,
    state_json TEXT NOT NULL DEFAULT '{}',
    attempt_hashes_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
)
"""


def ensure_escalation_table(board: CluePheromoneBoard) -> None:
    board.connection.execute(_ESCALATION_TABLE_SQL)
    board.connection.commit()


def _persist_row(
    board: CluePheromoneBoard,
    item: EscalationItem,
    *,
    status: Optional[str] = None,
) -> Dict[str, Any]:
    ensure_escalation_table(board)
    row = {
        "item_id": item.item_id,
        "tier": int(item.tier),
        "status": str(status if status is not None else item.status),
        "escalation_reason": item.escalation_reason,
        "blame_ids": list(item.blame_ids),
        "locked_clues": list(item.locked_clues),
        "tool_feedback": dict(item.tool_feedback),
        "attempt_hash": str(item.attempt_hash),
        "budget_left": float(item.budget_left),
        "rank": float(item.rank),
        "verified": bool(item.verified),
        "state": dict(item.state),
        "seen_attempt_hashes": list(item.seen_attempt_hashes),
    }
    board.connection.execute(
        """
        INSERT INTO escalation_rows(
            item_id, tier, status, escalation_reason, blame_ids_json,
            locked_clues_json, tool_feedback_json, attempt_hash, budget_left,
            rank, verified, state_json, attempt_hashes_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            row["item_id"],
            row["tier"],
            row["status"],
            row["escalation_reason"],
            _json_dumps(row["blame_ids"]),
            _json_dumps(row["locked_clues"]),
            _json_dumps(row["tool_feedback"]),
            row["attempt_hash"],
            row["budget_left"],
            row["rank"],
            1 if row["verified"] else 0,
            _json_dumps(row["state"]),
            _json_dumps(row["seen_attempt_hashes"]),
            _utc_now(),
        ),
    )
    board.connection.commit()
    return {
        "item_id": row["item_id"],
        "tier": row["tier"],
        "status": row["status"],
        "escalation_reason": row["escalation_reason"],
        "blame_ids": tuple(row["blame_ids"]),
        "locked_clues": tuple(row["locked_clues"]),
        "tool_feedback": dict(row["tool_feedback"]),
        "attempt_hash": row["attempt_hash"],
        "budget_left": row["budget_left"],
        "rank": row["rank"],
        "verified": row["verified"],
        "state": dict(row["state"]),
    }


def list_escalation_rows(
    board: CluePheromoneBoard,
    *,
    item_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Read persisted escalation rows (parsed) from a board connection."""
    ensure_escalation_table(board)
    if item_id is None:
        raw = board.connection.execute(
            "SELECT * FROM escalation_rows ORDER BY row_id"
        ).fetchall()
    else:
        raw = board.connection.execute(
            "SELECT * FROM escalation_rows WHERE item_id = ? ORDER BY row_id",
            (str(item_id),),
        ).fetchall()
    out: List[Dict[str, Any]] = []
    for row in raw:
        keys = row.keys() if hasattr(row, "keys") else []
        get = (lambda key, idx: row[key]) if keys else (lambda key, idx: row[idx])
        out.append(
            {
                "row_id": int(get("row_id", 0)),
                "item_id": str(get("item_id", 1)),
                "tier": int(get("tier", 2)),
                "status": str(get("status", 3)),
                "escalation_reason": get("escalation_reason", 4),
                "blame_ids": tuple(_json_loads(get("blame_ids_json", 5), [])),
                "locked_clues": tuple(_json_loads(get("locked_clues_json", 6), [])),
                "tool_feedback": dict(_json_loads(get("tool_feedback_json", 7), {})),
                "attempt_hash": str(get("attempt_hash", 8)),
                "budget_left": float(get("budget_left", 9)),
                "rank": float(get("rank", 10)),
                "verified": bool(get("verified", 11)),
                "state": dict(_json_loads(get("state_json", 12), {})),
                "seen_attempt_hashes": tuple(
                    _json_loads(get("attempt_hashes_json", 13), [])
                ),
                "created_at": str(get("created_at", 14)),
            }
        )
    return out


def _facts_from_item(item: EscalationItem) -> Dict[str, Any]:
    return {
        "state": dict(item.state),
        "rank": float(item.rank),
        "verified": bool(item.verified),
        "tier": int(item.tier),
        "status": item.status,
        "escalation_reason": item.escalation_reason,
        "blame_ids": list(item.blame_ids),
        "locked_clues": list(item.locked_clues),
        "tool_feedback": dict(item.tool_feedback),
        "attempt_hash": str(item.attempt_hash),
        "budget_left": float(item.budget_left),
    }


def _paths_conflict(a: str, b: str) -> bool:
    return a == b or a.startswith(b + ".") or b.startswith(a + ".")


def _get_path(state: Mapping[str, Any], dotted: str) -> Any:
    cur: Any = state
    for part in str(dotted).split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _set_path(state: Dict[str, Any], dotted: str, value: Any) -> None:
    parts = str(dotted).split(".")
    cur: Any = state
    for part in parts[:-1]:
        if not isinstance(cur.get(part), dict):
            cur[part] = {}
        cur = cur[part]
    if value is None:
        cur.pop(parts[-1], None)
    else:
        cur[parts[-1]] = copy.deepcopy(value)


def _diff_state(prev: Mapping[str, Any], new: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in sorted(set(prev) | set(new), key=str):
        key_s = str(key)
        if key in prev and key in new:
            p_val, n_val = prev[key], new[key]
            if isinstance(p_val, Mapping) and isinstance(n_val, Mapping):
                if p_val == n_val:
                    continue
                sub = _diff_state(p_val, n_val)
                for sub_key, sub_val in sub.items():
                    out[f"{key_s}.{sub_key}"] = sub_val
            elif p_val != n_val:
                out[key_s] = n_val
        elif key in new:
            out[key_s] = new[key]
        else:
            out[key_s] = None
    return out


def _merge_proposal_state(
    item: EscalationItem,
    proposal: TierProposal,
    *,
    blame_only: bool,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any], List[str]]:
    """Return ``(merged_state_or_None, feedback, locked_violations)``."""
    prev = dict(item.state)
    if proposal.patch is not None:
        patch = {str(k): v for k, v in dict(proposal.patch).items()}
    elif proposal.state is not None:
        new_state = dict(proposal.state)
        patch = _diff_state(prev, new_state)
    else:
        patch = {}
    locked = tuple(str(x) for x in item.locked_clues)
    locked_violations = sorted(
        k
        for k in patch
        if any(_paths_conflict(k, lk) for lk in locked)
        and _get_path(prev, k) != patch.get(k)
    )
    feedback: Dict[str, Any] = {"patch_keys": sorted(patch)}
    if locked_violations:
        feedback["locked_clue_violation"] = locked_violations
        return None, feedback, locked_violations
    allowed = tuple(str(x) for x in item.blame_ids)
    if blame_only and allowed:
        ignored = sorted(
            k
            for k in patch
            if not any(_paths_conflict(k, b) for b in allowed)
        )
        if ignored:
            feedback["ignored_unblamed_ids"] = ignored
        patch = {
            k: v
            for k, v in patch.items()
            if any(_paths_conflict(k, b) for b in allowed)
        }
    merged = copy.deepcopy(prev)
    for key, value in patch.items():
        _set_path(merged, key, value)
    if patch:
        feedback["applied_patch_keys"] = sorted(patch)
    return merged, feedback, []


def _normalize_items(
    items: Any,
    policy: EscalationPolicy,
) -> List[EscalationItem]:
    out: List[EscalationItem] = []
    if isinstance(items, Mapping):
        for key, value in items.items():
            if isinstance(value, EscalationItem):
                item = replace(
                    value,
                    item_id=str(key),
                    tier=value.tier if value.tier else policy.initial_tier,
                )
            elif isinstance(value, Mapping) and (
                "state" in value
                or "locked_clues" in value
                or "budget_left" in value
                or "rank" in value
            ):
                payload = {"item_id": str(key), **dict(value)}
                payload.setdefault("state", {})
                payload.setdefault("budget_left", policy.default_budget)
                payload.setdefault("tier", policy.initial_tier)
                item = EscalationItem(**payload)
            else:
                item = EscalationItem(
                    item_id=str(key),
                    state=dict(value) if isinstance(value, Mapping) else {"value": value},
                    tier=policy.initial_tier,
                    budget_left=policy.default_budget,
                )
            out.append(item)
    else:
        for value in items:
            if isinstance(value, EscalationItem):
                item = value
                if item.tier == 0 and policy.initial_tier:
                    item = replace(item, tier=policy.initial_tier)
            elif isinstance(value, Mapping):
                payload = dict(value)
                payload.setdefault("budget_left", policy.default_budget)
                payload.setdefault("tier", policy.initial_tier)
                payload.setdefault("state", {})
                item = EscalationItem(**payload)
            else:
                raise TypeError(
                    "items must contain EscalationItem or mapping entries"
                )
            out.append(item)
    ids = [item.item_id for item in out]
    if len(ids) != len(set(ids)):
        raise ValueError("item_id values must be unique")
    return out


def _emit_span(
    trace: Any,
    item_id: str,
    tier: int,
    *,
    rollback: bool,
    name: str,
    data: Mapping[str, Any],
) -> None:
    if trace is None:
        return
    payload = {
        "role": "escalation_policy",
        "round": int(tier),
        "pheromone_delta": 0.0,
        "rollback": bool(rollback),
        **dict(data),
    }
    trace.emit_span(
        name,
        turn_id=str(item_id),
        data=payload,
        role="escalation_policy",
        round=int(tier),
        pheromone_delta=0.0,
        rollback=bool(rollback),
    )


def run_escalation(
    items: Any,
    backends: Sequence[TierBackend],
    *,
    policy: Optional[EscalationPolicy] = None,
    board: Optional[CluePheromoneBoard] = None,
    trace: Any = None,
) -> Dict[str, Any]:
    """Run all items through the Tier ``0..K`` stage-batched cascade."""
    pol = policy or EscalationPolicy()
    backend_list = list(backends)
    if not backend_list:
        raise ValueError("at least one TierBackend is required")
    if pol.max_tiers is not None:
        backend_list = backend_list[: pol.max_tiers]
    if pol.mode == "random_escalation":
        if pol.random_rate is None and pol.matched_escalation_counts is None:
            raise ValueError(
                "random_escalation mode requires random_rate or matched_escalation_counts"
            )
    initial_items = _normalize_items(items, pol)
    if board is None:
        board = CluePheromoneBoard(max_hops=len(backend_list) + 2)
    ensure_escalation_table(board)
    for item in initial_items:
        board.begin_puzzle(
            item.item_id,
            [],
            payload={
                "escalation_schema": ESCALATION_SCHEMA,
                "tier": item.tier,
                "locked_clues": list(item.locked_clues),
            },
            kind="escalation",
            max_hops=len(backend_list) + 2,
        )
        board.commit(
            item.item_id,
            _facts_from_item(item),
            validator=None,
            status="initial",
        )
        _persist_row(board, item)

    current: Dict[str, EscalationItem] = {
        item.item_id: item for item in initial_items
    }
    order = [item.item_id for item in initial_items]
    histories: Dict[str, List[Dict[str, Any]]] = {iid: [] for iid in order}
    stages: List[Dict[str, Any]] = []
    escalation_counts: Dict[int, int] = {}
    total_rollbacks = 0
    total_escalations = 0
    rng = random.Random(int(pol.random_seed))

    # Track items at each tier. In random control mode only selected items
    # advance, but all items still receive the same tier-0 batch.
    tier_schedule: Dict[int, List[str]] = {pol.initial_tier: list(order)}
    tier = pol.initial_tier
    max_tier = pol.initial_tier + len(backend_list) - 1
    while tier <= max_tier:
        active_ids = [
            iid
            for iid in tier_schedule.get(tier, [])
            if (not current[iid].verified)
            and current[iid].budget_left > 0.0
            and current[iid].status
            not in (
                STATUS_VERIFIED,
                STATUS_THRASH_DETECTED,
                STATUS_BUDGET_EXHAUSTED,
                STATUS_STOPPED_NOT_ESCALATED,
                STATUS_EXHAUSTED,
            )
        ]
        if not active_ids:
            tier += 1
            continue
        backend = backend_list[tier - pol.initial_tier]
        batch = [current[iid] for iid in active_ids]
        proposals_raw = list(backend.propose_batch(batch, tier=tier))
        proposals: Dict[str, TierProposal] = {}
        for idx, raw in enumerate(proposals_raw):
            fallback_id = active_ids[idx] if idx < len(active_ids) else None
            if isinstance(raw, TierProposal):
                pid = raw.item_id
                if not pid and fallback_id is not None:
                    raw = replace(raw, item_id=fallback_id)
                    pid = raw.item_id
            elif isinstance(raw, Mapping):
                if raw.get("item_id") is None and fallback_id is not None:
                    raw = {**dict(raw), "item_id": fallback_id}
                pid = str(raw.get("item_id"))
            else:
                raise TypeError("backend proposals must be TierProposal or mappings")
            proposals[str(pid)] = coerce_proposal(str(pid), raw)
        stages.append(
            {
                "tier": int(tier),
                "item_ids": list(active_ids),
                "backend": str(getattr(backend, "name", type(backend).__name__)),
                "batch_size": len(active_ids),
                "live_models": 1,
            }
        )

        eligible_escalation: List[str] = []
        for iid in active_ids:
            item = current[iid]
            proposal = proposals.get(iid)
            if proposal is None:
                proposal = TierProposal(
                    item_id=iid,
                    status="parse_fail",
                    escalation_reason=REASON_PARSE_FAIL,
                    tool_feedback={"error": "missing_proposal"},
                )
            tokens = float(proposal.tokens)
            new_budget = max(0.0, float(item.budget_left) - tokens)
            attempt_hash = proposal.attempt_hash or compute_attempt_hash(
                patch=proposal.patch,
                state=proposal.state,
                status=proposal.status if proposal.patch is None and proposal.state is None else None,
            )
            proposal_blame = (
                proposal.blame_ids
                if proposal.blame_ids
                else (() if proposal.verified else item.blame_ids)
            )
            proposal_feedback = {
                **dict(item.tool_feedback),
                **dict(proposal.tool_feedback),
                "tokens": tokens,
            }

            # Duplicate attempt-hash loop protection.
            if attempt_hash and attempt_hash in item.seen_attempt_hashes:
                history_entry = {
                    "tier": int(tier),
                    "accepted": False,
                    "rollback": False,
                    "duplicate": True,
                    "reason": REASON_THRASH_DETECTED,
                    "proposal_status": proposal.status,
                    "candidate_rank": item.rank,
                    "rank": item.rank,
                    "attempt_hash": attempt_hash,
                    "tokens": tokens,
                    "budget_left": new_budget,
                }
                histories[iid].append(history_entry)
                board.record_attempt(
                    iid,
                    hop=tier - pol.initial_tier + 1,
                    patch={"attempt_hash": attempt_hash},
                    target_ids=list(proposal_blame),
                    accepted=False,
                    status="duplicate_rejected",
                    diagnostic={
                        "reason": REASON_THRASH_DETECTED,
                        "attempt_hash": attempt_hash,
                    },
                )
                updated = replace(
                    item,
                    status=STATUS_THRASH_DETECTED,
                    escalation_reason=REASON_THRASH_DETECTED,
                    attempt_hash=attempt_hash,
                    budget_left=new_budget,
                    tool_feedback={
                        **proposal_feedback,
                        "loop_protection": "duplicate_attempt_hash",
                    },
                )
                current[iid] = updated
                _persist_row(board, updated)
                _emit_span(
                    trace,
                    iid,
                    tier,
                    rollback=True,
                    name="rollback",
                    data={
                        "reason": REASON_THRASH_DETECTED,
                        "attempt_hash": attempt_hash,
                        "duplicate_attempt_hash": True,
                    },
                )
                continue

            merged_state, merge_feedback, locked_violations = _merge_proposal_state(
                item, proposal, blame_only=pol.blame_only
            )
            merged_feedback = {
                **proposal_feedback,
                **merge_feedback,
            }
            cand_verified = bool(proposal.verified)
            if cand_verified and locked_violations:
                # A locked clue violation always vetoes the proposal.
                cand_verified = False
            candidate_rank = (
                float(proposal.rank) if proposal.rank is not None else float(item.rank)
            )
            candidate_item = replace(
                item,
                state=dict(merged_state) if merged_state is not None else dict(item.state),
                tier=int(tier),
                rank=candidate_rank,
                verified=cand_verified,
                blame_ids=proposal_blame,
                escalation_reason=proposal.escalation_reason,
                tool_feedback=merged_feedback,
                attempt_hash=attempt_hash,
                budget_left=new_budget,
                seen_attempt_hashes=item.seen_attempt_hashes + (attempt_hash,),
            )
            if locked_violations:
                accepted = False
                rollback = True
                commit_reason = REASON_VERIFIER_VETO
            else:
                commit = board.commit(
                    iid,
                    _facts_from_item(candidate_item),
                    validator=monotonic_rank_validator,
                    status="verified" if cand_verified else "proposed",
                )
                accepted = bool(commit.committed)
                rollback = bool(commit.rolled_back) or not accepted
                commit_reason = (
                    None if accepted else (commit.reason or REASON_VERIFIER_VETO)
                )

            if accepted:
                updated = candidate_item
                if cand_verified:
                    updated = replace(
                        updated,
                        status=STATUS_VERIFIED,
                        escalation_reason=proposal.escalation_reason,
                        tool_feedback={
                            **dict(updated.tool_feedback),
                            "accepted": True,
                            "verified": True,
                        },
                    )
                    current[iid] = updated
                    histories[iid].append(
                        {
                            "tier": int(tier),
                            "accepted": True,
                            "rollback": False,
                            "duplicate": False,
                            "reason": None,
                            "proposal_status": proposal.status,
                            "candidate_rank": candidate_rank,
                            "rank": updated.rank,
                            "attempt_hash": attempt_hash,
                            "tokens": tokens,
                            "budget_left": new_budget,
                            "state": dict(updated.state),
                            "verified": True,
                        }
                    )
                    board.record_attempt(
                        iid,
                        hop=tier - pol.initial_tier + 1,
                        patch={
                            "attempt_hash": attempt_hash,
                            "state": dict(updated.state),
                            "rank": updated.rank,
                        },
                        target_ids=list(proposal_blame),
                        accepted=True,
                        status="verified",
                        diagnostic={
                            "tier": int(tier),
                            "rank": updated.rank,
                            "attempt_hash": attempt_hash,
                        },
                    )
                    _persist_row(board, updated, status=STATUS_VERIFIED)
                    _emit_span(
                        trace,
                        iid,
                        tier,
                        rollback=False,
                        name="sync",
                        data={
                            "tier": int(tier),
                            "verified": True,
                            "rank": updated.rank,
                            "attempt_hash": attempt_hash,
                        },
                    )
                    continue

                reason = _derive_reason(proposal.status, proposal.escalation_reason)
                if new_budget <= 0.0:
                    updated = replace(
                        updated,
                        status=STATUS_BUDGET_EXHAUSTED,
                        escalation_reason=reason,
                        tool_feedback={
                            **dict(updated.tool_feedback),
                            "accepted": True,
                            "stop_reason": "budget_exhausted",
                        },
                    )
                    current[iid] = updated
                    histories[iid].append(
                        {
                            "tier": int(tier),
                            "accepted": True,
                            "rollback": False,
                            "duplicate": False,
                            "reason": "budget_exhausted",
                            "proposal_status": proposal.status,
                            "candidate_rank": candidate_rank,
                            "rank": updated.rank,
                            "attempt_hash": attempt_hash,
                            "tokens": tokens,
                            "budget_left": new_budget,
                            "state": dict(updated.state),
                        }
                    )
                    board.record_attempt(
                        iid,
                        hop=tier - pol.initial_tier + 1,
                        patch={
                            "attempt_hash": attempt_hash,
                            "state": dict(updated.state),
                            "rank": updated.rank,
                        },
                        target_ids=list(proposal_blame),
                        accepted=True,
                        status="accepted_budget_exhausted",
                        diagnostic={
                            "tier": int(tier),
                            "rank": updated.rank,
                            "attempt_hash": attempt_hash,
                        },
                    )
                    _persist_row(board, updated, status=STATUS_BUDGET_EXHAUSTED)
                    continue

                updated = replace(
                    updated,
                    status=(
                        STATUS_EXHAUSTED
                        if tier >= max_tier
                        else STATUS_ESCALATED
                    ),
                    escalation_reason=reason,
                    tool_feedback={
                        **dict(updated.tool_feedback),
                        "accepted": True,
                        "escalation_reason": reason,
                    },
                )
                current[iid] = updated
                histories[iid].append(
                    {
                        "tier": int(tier),
                        "accepted": True,
                        "rollback": False,
                        "duplicate": False,
                        "reason": None,
                        "proposal_status": proposal.status,
                        "candidate_rank": candidate_rank,
                        "rank": updated.rank,
                        "escalation_reason": updated.escalation_reason,
                        "attempt_hash": attempt_hash,
                        "tokens": tokens,
                        "budget_left": new_budget,
                        "state": dict(updated.state),
                    }
                )
                board.record_attempt(
                    iid,
                    hop=tier - pol.initial_tier + 1,
                    patch={
                        "attempt_hash": attempt_hash,
                        "state": dict(updated.state),
                        "rank": updated.rank,
                    },
                    target_ids=list(proposal_blame),
                    accepted=True,
                    status="accepted",
                    diagnostic={
                        "tier": int(tier),
                        "rank": updated.rank,
                        "attempt_hash": attempt_hash,
                        "escalation_reason": reason,
                    },
                )
                _persist_row(board, updated)
                if tier < max_tier:
                    eligible_escalation.append(iid)
            else:
                total_rollbacks += 1
                reason = (
                    REASON_VERIFIER_VETO
                    if locked_violations or commit_reason == "rollback_on_regress"
                    else _derive_reason(
                        proposal.status,
                        proposal.escalation_reason or REASON_VERIFIER_VETO,
                    )
                )
                # Keep the previously committed facts/state intact.
                rollback_feedback = {
                    **dict(item.tool_feedback),
                    **dict(proposal.tool_feedback),
                    "rollback": True,
                    "rollback_reason": commit_reason or reason,
                    "candidate_rank": candidate_rank,
                    "candidate_status": proposal.status,
                    "tokens": tokens,
                }
                updated = replace(
                    item,
                    tier=int(tier),
                    escalation_reason=reason,
                    blame_ids=proposal_blame,
                    tool_feedback=rollback_feedback,
                    attempt_hash=attempt_hash,
                    budget_left=new_budget,
                    seen_attempt_hashes=item.seen_attempt_hashes + (attempt_hash,),
                )
                histories[iid].append(
                    {
                        "tier": int(tier),
                        "accepted": False,
                        "rollback": True,
                        "duplicate": False,
                        "reason": commit_reason or reason,
                        "proposal_status": proposal.status,
                        "candidate_rank": candidate_rank,
                        "rank": updated.rank,
                        "attempt_hash": attempt_hash,
                        "tokens": tokens,
                        "budget_left": new_budget,
                        "state": dict(updated.state),
                        "locked_violations": list(locked_violations),
                    }
                )
                board.record_attempt(
                    iid,
                    hop=tier - pol.initial_tier + 1,
                    patch={
                        "attempt_hash": attempt_hash,
                        "state": dict(candidate_item.state),
                        "rank": candidate_rank,
                    },
                    target_ids=list(proposal_blame),
                    accepted=False,
                    status="rolled_back",
                    diagnostic={
                        "reason": commit_reason or reason,
                        "tier": int(tier),
                        "candidate_rank": candidate_rank,
                        "attempt_hash": attempt_hash,
                    },
                )
                if new_budget <= 0.0:
                    updated = replace(
                        updated,
                        status=STATUS_BUDGET_EXHAUSTED,
                        tool_feedback={
                            **dict(updated.tool_feedback),
                            "stop_reason": "budget_exhausted",
                        },
                    )
                elif tier >= max_tier:
                    updated = replace(updated, status=STATUS_EXHAUSTED)
                else:
                    updated = replace(updated, status=STATUS_ESCALATED)
                current[iid] = updated
                _persist_row(board, updated, status=updated.status)
                _emit_span(
                    trace,
                    iid,
                    tier,
                    rollback=True,
                    name="rollback",
                    data={
                        "reason": commit_reason or reason,
                        "candidate_status": proposal.status,
                        "candidate_rank": candidate_rank,
                        "rank": updated.rank,
                        "attempt_hash": attempt_hash,
                        "locked_violations": list(locked_violations),
                    },
                )
                if (
                    tier < max_tier
                    and updated.status == STATUS_ESCALATED
                ):
                    eligible_escalation.append(iid)

        # Advance to next tier only after all rows at this tier are persisted.
        if hasattr(backend, "unload") and callable(getattr(backend, "unload")):
            backend.unload()
        if tier >= max_tier:
            break

        # Decide which items advance to tier + 1.
        if pol.mode == "targeted":
            chosen = list(eligible_escalation)
        else:
            if pol.matched_escalation_counts is not None and tier < len(
                pol.matched_escalation_counts
            ):
                desired = int(pol.matched_escalation_counts[tier])
            else:
                rate = 0.0 if pol.random_rate is None else float(pol.random_rate)
                desired = int(round(len(eligible_escalation) * rate))
            desired = max(0, min(int(desired), len(eligible_escalation)))
            chosen = sorted(rng.sample(eligible_escalation, desired))
            chosen_set = set(chosen)
            for iid in eligible_escalation:
                if iid in chosen_set:
                    continue
                stopped = replace(
                    current[iid],
                    status=STATUS_STOPPED_NOT_ESCALATED,
                    tool_feedback={
                        **dict(current[iid].tool_feedback),
                        "random_control": {
                            "selected": False,
                            "matched_count": desired,
                            "eligible": len(eligible_escalation),
                        },
                    },
                )
                current[iid] = stopped
                _persist_row(board, stopped, status=STATUS_STOPPED_NOT_ESCALATED)
        if chosen:
            escalation_counts[int(tier)] = len(chosen)
            total_escalations += len(chosen)
            for iid in chosen:
                advanced = replace(
                    current[iid],
                    tier=int(tier) + 1,
                    status=(
                        current[iid].status
                        if current[iid].status != STATUS_EXHAUSTED
                        else STATUS_ESCALATED
                    ),
                    tool_feedback={
                        **dict(current[iid].tool_feedback),
                        "escalated_from_tier": int(tier),
                        "escalated_to_tier": int(tier) + 1,
                        **(
                            {
                                "random_control": {
                                    "selected": True,
                                    "matched_count": len(chosen),
                                    "eligible": len(eligible_escalation),
                                }
                            }
                            if pol.mode == "random_escalation"
                            else {}
                        ),
                    },
                )
                current[iid] = advanced
                _persist_row(board, advanced)
                _emit_span(
                    trace,
                    iid,
                    tier + 1,
                    rollback=False,
                    name="tool",
                    data={
                        "tier_from": int(tier),
                        "tier_to": int(tier) + 1,
                        "escalation_reason": advanced.escalation_reason,
                        "blame_ids": list(advanced.blame_ids),
                        "tool_feedback": dict(advanced.tool_feedback),
                        "attempt_hash": advanced.attempt_hash,
                        "budget_left": advanced.budget_left,
                    },
                )
        tier += 1
        if tier <= max_tier:
            tier_schedule[tier] = list(chosen)

    # Any item still pending at a tier beyond the schedule is marked terminal.
    for iid in order:
        item = current[iid]
        if item.status in (STATUS_PENDING, STATUS_PROPOSED, STATUS_ESCALATED):
            terminal = (
                STATUS_BUDGET_EXHAUSTED
                if item.budget_left <= 0.0
                else STATUS_EXHAUSTED
            )
            item = replace(item, status=terminal)
            current[iid] = item
            _persist_row(board, item, status=terminal)

    items_out: Dict[str, Any] = {}
    for iid in order:
        item = current[iid]
        items_out[iid] = {
            "item_id": item.item_id,
            "tier": int(item.tier),
            "status": item.status,
            "verified": bool(item.verified),
            "rank": float(item.rank),
            "state": dict(item.state),
            "escalation_reason": item.escalation_reason,
            "blame_ids": list(item.blame_ids),
            "locked_clues": list(item.locked_clues),
            "tool_feedback": dict(item.tool_feedback),
            "attempt_hash": str(item.attempt_hash),
            "budget_left": float(item.budget_left),
            "history": list(histories[iid]),
            "attempts": list(board.governor.list_attempts(iid)),
            "escalation_rows": list_escalation_rows(board, item_id=iid),
        }
    return {
        "schema": ESCALATION_SCHEMA,
        "policy": {
            "mode": pol.mode,
            "random_rate": pol.random_rate,
            "random_seed": int(pol.random_seed),
            "matched_escalation_counts": (
                list(pol.matched_escalation_counts)
                if pol.matched_escalation_counts is not None
                else None
            ),
            "default_budget": float(pol.default_budget),
        },
        "items": items_out,
        "order": order,
        "stages": stages,
        "tiers_run": len({stage["tier"] for stage in stages}),
        "escalation_counts": {str(k): int(v) for k, v in sorted(escalation_counts.items())},
        "total_escalations": int(total_escalations),
        "total_rollbacks": int(total_rollbacks),
        "trace_spans": [
            r
            for r in (trace.dump() if trace is not None and hasattr(trace, "dump") else [])
            if r.get("event") == "span"
        ],
    }


def matched_random_control(
    items: Any,
    backends: Sequence[TierBackend],
    *,
    target_result: Mapping[str, Any],
    seed: int = 0,
    board: Optional[CluePheromoneBoard] = None,
    trace: Any = None,
) -> Dict[str, Any]:
    """Run a matched-rate random-escalation ablation of a targeted result.

    Per-tier escalation counts are copied from ``target_result`` so the random
    control makes the same number of tier jumps as the targeted policy.
    """
    n_tiers = max(0, len(list(backends)) - 1)
    raw_counts = target_result.get("escalation_counts") or {}
    counts = tuple(int(raw_counts.get(str(t), raw_counts.get(t, 0))) for t in range(n_tiers))
    policy = EscalationPolicy(
        mode="random_escalation",
        matched_escalation_counts=counts,
        random_seed=int(seed),
        default_budget=float(
            (target_result.get("policy") or {}).get("default_budget", 10.0)
        ),
    )
    return run_escalation(
        items,
        backends,
        policy=policy,
        board=board,
        trace=trace,
    )


__all__ = [
    "ESCALATION_SCHEMA",
    "ESCALATION_REASONS",
    "REASON_UNSAT_AFTER_REPAIR",
    "REASON_PARSE_FAIL",
    "REASON_AMBIGUOUS",
    "REASON_AB_DISAGREEMENT",
    "REASON_VERIFIER_VETO",
    "REASON_THRASH_DETECTED",
    "STATUS_PENDING",
    "STATUS_PROPOSED",
    "STATUS_ESCALATED",
    "STATUS_VERIFIED",
    "STATUS_EXHAUSTED",
    "STATUS_BUDGET_EXHAUSTED",
    "STATUS_THRASH_DETECTED",
    "STATUS_STOPPED_NOT_ESCALATED",
    "EscalationItem",
    "TierProposal",
    "EscalationPolicy",
    "TierBackend",
    "LocalTierBackend",
    "StageBatchedBackend",
    "RemoteHttpTierBackend",
    "monotonic_rank_validator",
    "compute_attempt_hash",
    "coerce_proposal",
    "ensure_escalation_table",
    "list_escalation_rows",
    "run_escalation",
    "matched_random_control",
]
