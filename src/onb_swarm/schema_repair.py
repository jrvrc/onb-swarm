"""Self-contained non-puzzle oracle: JSON policy-rule config repair.

No network, LLM or third-party JSON-Schema dependency is required.  The oracle
evaluates a fixed list of policy rules over a nested JSON-like config mapping:

* ``rank`` = number of rules currently passing (monotonic, 0..N);
* ``blame_ids`` = failing JSON paths / rule IDs (for example
  ``"service.replicas"``);
* ``feedback`` = per-rule failures and pass count for the next repair tier.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .oracle import (
    ORACLE_SCHEMA,
    STATUS_FAILED,
    STATUS_PARSE_FAIL,
    STATUS_VERIFIED,
    Verdict,
)

_MISSING = object()


@dataclass(frozen=True)
class PolicyRule:
    """One named policy rule bound to a dotted JSON path."""

    id: str
    path: Tuple[str, ...]
    description: str
    predicate: Callable[[Any, Mapping[str, Any]], bool]
    severity: str = "error"

    def evaluate(self, state: Mapping[str, Any]) -> Tuple[bool, str]:
        value = path_get(state, self.path)
        if value is _MISSING:
            return False, f"missing JSON path {'.'.join(self.path)}"
        try:
            ok = bool(self.predicate(value, state))
        except Exception as exc:  # invalid types are rule failures, never crashes
            return False, f"{type(exc).__name__}: {exc}"
        if ok:
            return True, "ok"
        return False, self.description


def path_get(state: Mapping[str, Any], path: Sequence[str], default: Any = _MISSING) -> Any:
    cur: Any = state
    for key in path:
        if not isinstance(cur, Mapping) or key not in cur:
            return default
        cur = cur[key]
    return cur


def path_set(state: Mapping[str, Any], path: Sequence[str], value: Any) -> Dict[str, Any]:
    """Return a deep copy with ``path`` set (creating missing objects)."""
    out = copy.deepcopy(dict(state))
    cur: Any = out
    for key in path[:-1]:
        if not isinstance(cur.get(key), dict):
            cur[key] = {}
        cur = cur[key]
    cur[path[-1]] = copy.deepcopy(value)
    return out


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _non_empty_str(value: Any, _root: Mapping[str, Any]) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _replicas(value: Any, _root: Mapping[str, Any]) -> bool:
    return _is_int(value) and 2 <= value <= 10


def _timeout(value: Any, _root: Mapping[str, Any]) -> bool:
    return _is_int(value) and 100 <= value <= 5000


def _max_tokens(value: Any, _root: Mapping[str, Any]) -> bool:
    return _is_int(value) and 1024 <= value <= 8192


def _max_batch(value: Any, root: Mapping[str, Any]) -> bool:
    if not (_is_int(value) and 1 <= value <= 64):
        return False
    max_tokens = path_get(root, ("limits", "max_tokens"), 0)
    if not _is_int(max_tokens):
        return False
    return value <= max(1, max_tokens // 256)


def _require_tls(value: Any, _root: Mapping[str, Any]) -> bool:
    return value is True


def _origins(value: Any, _root: Mapping[str, Any]) -> bool:
    if not isinstance(value, list) or not value:
        return False
    return all(isinstance(v, str) and v.startswith("https://") for v in value)


def _attempts(value: Any, _root: Mapping[str, Any]) -> bool:
    return _is_int(value) and 1 <= value <= 5


def _backoff(value: Any, _root: Mapping[str, Any]) -> bool:
    return _is_int(value) and 50 <= value <= 5000


DEFAULT_POLICY_RULES: Tuple[PolicyRule, ...] = (
    PolicyRule(
        id="service.name",
        path=("service", "name"),
        description="service.name must be a non-empty string",
        predicate=_non_empty_str,
    ),
    PolicyRule(
        id="service.replicas",
        path=("service", "replicas"),
        description="service.replicas must be an integer in [2, 10]",
        predicate=_replicas,
    ),
    PolicyRule(
        id="service.timeout_ms",
        path=("service", "timeout_ms"),
        description="service.timeout_ms must be an integer in [100, 5000]",
        predicate=_timeout,
    ),
    PolicyRule(
        id="limits.max_tokens",
        path=("limits", "max_tokens"),
        description="limits.max_tokens must be an integer in [1024, 8192]",
        predicate=_max_tokens,
    ),
    PolicyRule(
        id="limits.max_batch",
        path=("limits", "max_batch"),
        description="limits.max_batch must be in [1, 64] and <= limits.max_tokens // 256",
        predicate=_max_batch,
    ),
    PolicyRule(
        id="security.require_tls",
        path=("security", "require_tls"),
        description="security.require_tls must be true",
        predicate=_require_tls,
    ),
    PolicyRule(
        id="security.allowed_origins",
        path=("security", "allowed_origins"),
        description="security.allowed_origins must be a non-empty list of https:// strings",
        predicate=_origins,
    ),
    PolicyRule(
        id="retry.attempts",
        path=("retry", "attempts"),
        description="retry.attempts must be an integer in [1, 5]",
        predicate=_attempts,
    ),
    PolicyRule(
        id="retry.backoff_ms",
        path=("retry", "backoff_ms"),
        description="retry.backoff_ms must be an integer in [50, 5000]",
        predicate=_backoff,
    ),
)


DEFAULT_VALID_POLICY: Dict[str, Any] = {
    "service": {"name": "onb-swarm", "replicas": 3, "timeout_ms": 1500},
    "limits": {"max_tokens": 4096, "max_batch": 8},
    "security": {
        "require_tls": True,
        "allowed_origins": ["https://swarm.example.org"],
    },
    "retry": {"attempts": 2, "backoff_ms": 200},
}

DEFAULT_BROKEN_POLICY: Dict[str, Any] = {
    "service": {"name": "onb-swarm", "replicas": 0, "timeout_ms": 50},
    "limits": {"max_tokens": 4096, "max_batch": 32},
    "security": {
        "require_tls": False,
        "allowed_origins": ["https://swarm.example.org"],
    },
    "retry": {"attempts": 0, "backoff_ms": 200},
}


@dataclass(frozen=True)
class PolicyRepairOracle:
    """Rule-based JSON config oracle (zero network/LLM dependencies)."""

    rules: Tuple[PolicyRule, ...] = field(default_factory=lambda: DEFAULT_POLICY_RULES)
    name: str = "json_policy_repair_oracle"
    schema: str = ORACLE_SCHEMA

    def __post_init__(self) -> None:
        object.__setattr__(self, "rules", tuple(self.rules))

    def check(self, state: Mapping[str, Any]) -> Verdict:
        if not isinstance(state, Mapping):
            return Verdict(
                status=STATUS_PARSE_FAIL,
                rank=0.0,
                blame_ids=("$",),
                feedback={"error": "policy state must be a JSON object mapping"},
            )
        failures: List[Dict[str, Any]] = []
        for rule in self.rules:
            ok, message = rule.evaluate(state)
            if not ok:
                failures.append(
                    {
                        "rule_id": rule.id,
                        "path": ".".join(rule.path),
                        "severity": rule.severity,
                        "message": message,
                    }
                )
        passed = len(self.rules) - len(failures)
        failing_ids = tuple(str(item["rule_id"]) for item in failures)
        feedback = {
            "schema": self.schema,
            "passed": int(passed),
            "total": int(len(self.rules)),
            "failed_rule_ids": list(failing_ids),
            "failures": failures,
        }
        if not failures:
            return Verdict(
                status=STATUS_VERIFIED,
                rank=float(passed),
                blame_ids=(),
                feedback=feedback,
            )
        return Verdict(
            status=STATUS_FAILED,
            rank=float(passed),
            blame_ids=failing_ids,
            feedback=feedback,
        )

    def score(self, state: Mapping[str, Any]) -> float:
        return float(self.check(state).rank)


# Friendly aliases for discovery/reuse.
SchemaRepairOracle = PolicyRepairOracle
default_policy_state = lambda: copy.deepcopy(DEFAULT_VALID_POLICY)
broken_policy_state = lambda: copy.deepcopy(DEFAULT_BROKEN_POLICY)


def apply_policy_patch(
    state: Mapping[str, Any],
    updates: Mapping[str, Any],
) -> Dict[str, Any]:
    """Apply dotted-path updates (``{"service.replicas": 3}``) to a copy."""
    out = copy.deepcopy(dict(state))
    for dotted, value in updates.items():
        parts = tuple(str(dotted).split("."))
        out = path_set(out, parts, value)
    return out


__all__ = [
    "PolicyRule",
    "PolicyRepairOracle",
    "SchemaRepairOracle",
    "DEFAULT_POLICY_RULES",
    "DEFAULT_VALID_POLICY",
    "DEFAULT_BROKEN_POLICY",
    "path_get",
    "path_set",
    "apply_policy_patch",
    "default_policy_state",
    "broken_policy_state",
]
