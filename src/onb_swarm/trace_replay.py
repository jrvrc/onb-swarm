"""Zero-dependency static HTML trace replay viewer.

Loads ``onb.trace.v2`` JSON/JSONL traces or SQLite blackboard snapshots and
emits one self-contained HTML document (no CDN, no external JS/CSS).  The
viewer scrubs through rounds and items and surfaces role proposals /
disagreements, ``blame_ids`` / tool feedback, verifier vetoes,
``rollback_on_regress`` saves, and tier escalation jumps.
"""

from __future__ import annotations

import html
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .escalation import ESCALATION_REASONS

REPLAY_SCHEMA = "onb.trace_replay.v1"

_KIND_PROPOSAL = "proposal"
_KIND_DISAGREEMENT = "disagreement"
_KIND_VERIFIER_VETO = "verifier_veto"
_KIND_ROLLBACK = "rollback"
_KIND_ESCALATION = "escalation"
_KIND_SYNC = "sync"
_KIND_OTHER = "other"


def _as_dict(value: Any) -> Dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _safe_str_list(value: Any) -> List[str]:
    return [str(v) for v in _as_list(value) if v is not None and str(v) != ""]


def _base_event(
    *,
    turn_id: Any,
    round_index: Any,
    role: Any,
    kind: str,
    summary: str,
    details: Optional[Mapping[str, Any]] = None,
    blame_ids: Any = None,
    tool_feedback: Any = None,
    status: Any = None,
    reason: Any = None,
    rollback: bool = False,
    rollback_on_regress: bool = False,
    verifier_veto: bool = False,
    tier: Any = None,
    tier_from: Any = None,
    tier_to: Any = None,
    escalation_reason: Any = None,
    timestamp: Any = None,
) -> Dict[str, Any]:
    event: Dict[str, Any] = {
        "turn_id": str(turn_id if turn_id is not None else "unknown"),
        "round": _safe_int(round_index, 0),
        "role": str(role if role is not None else "unknown"),
        "kind": str(kind),
        "summary": str(summary),
        "details": dict(details or {}),
        "blame_ids": _safe_str_list(blame_ids),
        "tool_feedback": tool_feedback if tool_feedback is not None else {},
        "status": None if status is None else str(status),
        "reason": None if reason is None else str(reason),
        "rollback": bool(rollback),
        "rollback_on_regress": bool(rollback_on_regress),
        "verifier_veto": bool(verifier_veto),
        "tier": None if tier is None else _safe_int(tier, 0),
        "tier_from": None if tier_from is None else _safe_int(tier_from, 0),
        "tier_to": None if tier_to is None else _safe_int(tier_to, 0),
        "escalation_reason": (
            None if escalation_reason is None else str(escalation_reason)
        ),
        "timestamp": timestamp,
    }
    return event


def _events_from_payload(
    *,
    turn_id: Any,
    round_index: Any,
    role: Any,
    span_name: str,
    data: Mapping[str, Any],
    status: Any = None,
    timestamp: Any = None,
) -> List[Dict[str, Any]]:
    d = dict(data or {})
    events: List[Dict[str, Any]] = []
    reason_text = " ".join(
        str(d.get(k) or "")
        for k in ("reason", "rollback_reason", "escalation_reason", "status")
    ).lower()
    effective_status = d.get("status", status)
    status_text = str(effective_status or "").lower()

    def feedback() -> Any:
        return d.get("tool_feedback", d.get("feedback", {}))

    blame = d.get("blame_ids", d.get("blamed_ids", d.get("target_ids", [])))
    tier = d.get("tier")
    tier_from = d.get("tier_from")
    tier_to = d.get("tier_to")
    esc_reason = d.get("escalation_reason")
    is_escalation = (
        span_name == "escalation"
        or d.get("event") == "escalation"
        or (tier_from is not None and tier_to is not None and _safe_int(tier_to) > _safe_int(tier_from))
        or (esc_reason is not None and tier is not None and bool(d.get("escalated_to_tier")))
        or bool(d.get("escalation_jump"))
    )
    is_verifier_veto = (
        bool(d.get("verifier_veto"))
        or bool(d.get("veto"))
        or "veto" in reason_text
        or "veto" in status_text
    )
    is_rollback = (
        bool(d.get("rollback"))
        or span_name == "rollback"
        or bool(d.get("rollback_on_regress"))
        or "rollback_on_regress" in reason_text
    )
    is_rollback_on_regress = bool(d.get("rollback_on_regress")) or (
        "rollback_on_regress" in reason_text
    )

    base_details = {k: v for k, v in d.items() if k not in ("tool_feedback", "feedback")}

    if is_escalation:
        if tier_from is not None and tier_to is not None:
            jump = f"Tier {tier_from} -> Tier {tier_to}"
        elif tier is not None:
            jump = f"Tier {tier}"
        else:
            jump = "tier escalation"
        summary = f"{jump}"
        if esc_reason:
            summary += f" ({esc_reason})"
        events.append(
            _base_event(
                turn_id=turn_id,
                round_index=round_index,
                role=role,
                kind=_KIND_ESCALATION,
                summary=summary,
                details=base_details,
                blame_ids=blame,
                tool_feedback=feedback(),
                status=effective_status,
                reason=d.get("reason", esc_reason),
                rollback=False,
                tier=tier if tier is not None else tier_to,
                tier_from=tier_from,
                tier_to=tier_to,
                escalation_reason=esc_reason,
                timestamp=timestamp,
            )
        )

    if is_rollback or is_verifier_veto:
        kind = _KIND_VERIFIER_VETO if (is_verifier_veto and not is_rollback_on_regress) else _KIND_ROLLBACK
        label = "Verifier veto"
        if is_rollback_on_regress:
            label = "rollback_on_regress save"
        elif is_rollback:
            label = "Rollback"
        summary = f"{label}: {d.get('reason') or effective_status or span_name}"
        events.append(
            _base_event(
                turn_id=turn_id,
                round_index=round_index,
                role=role,
                kind=kind,
                summary=summary,
                details=base_details,
                blame_ids=blame,
                tool_feedback=feedback(),
                status=effective_status,
                reason=d.get("reason", d.get("rollback_reason")),
                rollback=bool(is_rollback),
                rollback_on_regress=bool(is_rollback_on_regress),
                verifier_veto=bool(is_verifier_veto),
                tier=tier,
                tier_from=tier_from,
                tier_to=tier_to,
                escalation_reason=esc_reason,
                timestamp=timestamp,
            )
        )

    proposals = d.get("proposals", d.get("role_proposals", d.get("proposal")))
    has_proposal = proposals is not None or span_name in (
        "proposal",
        "constraint",
        "grounding",
        "fork",
        "sync",
        "tool",
    ) or any(
        key in d
        for key in (
            "changed_cids",
            "parser_cids",
            "suspects",
            "candidates",
            "rewritten",
            "accepted_cids",
            "patch",
            "proposal_status",
            "accepted",
        )
    )
    disagreements = (
        d.get("disagreements")
        or d.get("disagreement")
        or d.get("ab_disagreement")
        or d.get("role_disagreements")
    )
    disagreement_flag = (
        disagreements is not None
        or bool(d.get("disagreement_flag"))
        or d.get("agreement") is False
        or bool(d.get("ab_disagreement"))
    )
    if not (is_escalation or is_rollback or is_verifier_veto) and has_proposal:
        summary_bits = [span_name or "event"]
        for key in ("changed_cids", "parser_cids", "suspects"):
            if d.get(key):
                summary_bits.append(f"{key}={d.get(key)}")
        if proposals is not None:
            summary_bits.append(f"proposals={proposals}")
        events.append(
            _base_event(
                turn_id=turn_id,
                round_index=round_index,
                role=role,
                kind=_KIND_PROPOSAL,
                summary=" ".join(str(b) for b in summary_bits),
                details=base_details,
                blame_ids=blame,
                tool_feedback=feedback(),
                status=effective_status,
                reason=d.get("reason"),
                rollback=False,
                tier=tier,
                tier_from=tier_from,
                tier_to=tier_to,
                escalation_reason=esc_reason,
                timestamp=timestamp,
            )
        )
    if disagreement_flag:
        details = dict(base_details)
        details["disagreements"] = _as_list(disagreements)
        events.append(
            _base_event(
                turn_id=turn_id,
                round_index=round_index,
                role=role,
                kind=_KIND_DISAGREEMENT,
                summary=f"Role disagreement: {disagreements or d.get('disagreement_flag') or d.get('ab_disagreement')}",
                details=details,
                blame_ids=blame,
                tool_feedback=feedback(),
                status=effective_status,
                reason=d.get("reason"),
                rollback=False,
                tier=tier,
                tier_from=tier_from,
                tier_to=tier_to,
                escalation_reason=esc_reason,
                timestamp=timestamp,
            )
        )

    if not events:
        kind = _KIND_SYNC if span_name == "sync" else _KIND_OTHER
        events.append(
            _base_event(
                turn_id=turn_id,
                round_index=round_index,
                role=role,
                kind=kind,
                summary=f"{span_name}: {d.get('reason') or effective_status or ''}".strip(": "),
                details=base_details,
                blame_ids=blame,
                tool_feedback=feedback(),
                status=effective_status,
                reason=d.get("reason"),
                rollback=bool(d.get("rollback", False)),
                tier=tier,
                tier_from=tier_from,
                tier_to=tier_to,
                escalation_reason=esc_reason,
                timestamp=timestamp,
            )
        )
    return events


def _events_from_trace_record(
    record: Mapping[str, Any],
    *,
    default_turn_id: Any = None,
) -> List[Dict[str, Any]]:
    rec = dict(record or {})
    events: List[Dict[str, Any]] = []
    turn_id = rec.get("turn_id", rec.get("puzzle_id", rec.get("row_id", default_turn_id)))
    if "span" in rec and isinstance(rec.get("span"), Mapping):
        span = dict(rec["span"])
        name = str(span.get("name", rec.get("name", "event")))
        data = dict(span.get("data") or {})
        # Merge selected top-level span fields into data for generic handlers.
        for key in (
            "role",
            "round",
            "pheromone_delta",
            "rollback",
            "blame_ids",
            "tool_feedback",
            "escalation_reason",
            "tier",
            "tier_from",
            "tier_to",
        ):
            if key not in data and key in span:
                data[key] = span[key]
        events.extend(
            _events_from_payload(
                turn_id=turn_id if turn_id is not None else span.get("turn_id"),
                round_index=span.get("round", data.get("round", rec.get("step_index", 0))),
                role=data.get("role", span.get("role", rec.get("role", "unknown"))),
                span_name=name,
                data=data,
                status=span.get("status", rec.get("status")),
                timestamp=span.get("timestamp", rec.get("timestamp")),
            )
        )
        return events
    if isinstance(rec.get("spans"), Mapping):
        spans = rec["spans"]
        for name, values in spans.items():
            for span in _as_list(values):
                if not isinstance(span, Mapping):
                    continue
                data = dict(span.get("data") or {})
                for key in (
                    "role",
                    "round",
                    "pheromone_delta",
                    "rollback",
                    "blame_ids",
                    "tool_feedback",
                    "escalation_reason",
                    "tier",
                    "tier_from",
                    "tier_to",
                ):
                    if key not in data and key in span:
                        data[key] = span[key]
                events.extend(
                    _events_from_payload(
                        turn_id=turn_id,
                        round_index=span.get("round", data.get("round", rec.get("step_index", 0))),
                        role=data.get("role", span.get("role", rec.get("role", "unknown"))),
                        span_name=str(name),
                        data=data,
                        status=span.get("status", rec.get("status")),
                        timestamp=span.get("timestamp", rec.get("timestamp")),
                    )
                )
        return events
    if isinstance(rec.get("trace_spans"), list):
        for span_record in rec["trace_spans"]:
            if isinstance(span_record, Mapping):
                events.extend(
                    _events_from_trace_record(
                        span_record,
                        default_turn_id=turn_id,
                    )
                )
        return events
    # Direct record with event/kind fields.
    span_name = str(rec.get("span_name", rec.get("kind", rec.get("event", "event"))))
    if span_name in ("turn", "span", "record"):
        span_name = str(rec.get("name", "event"))
    data = dict(rec.get("data") or {})
    merged = {**rec, **data}
    merged["event"] = rec.get("event")
    events.extend(
        _events_from_payload(
            turn_id=turn_id,
            round_index=rec.get("round", rec.get("step_index", 0)),
            role=rec.get("role", data.get("role", "unknown")),
            span_name=span_name,
            data=merged,
            status=rec.get("status"),
            timestamp=rec.get("timestamp"),
        )
    )
    return events


def events_from_records(
    payload: Any,
    *,
    default_turn_id: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Normalize arbitrary trace records / lists into viewer events."""
    records = _extract_trace_records(payload)
    events: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records):
        events.extend(
            _events_from_trace_record(
                rec,
                default_turn_id=(
                    f"record-{idx}" if default_turn_id is None else default_turn_id
                ),
            )
        )
    return events


def _extract_trace_records(payload: Any) -> List[Mapping[str, Any]]:
    if isinstance(payload, list):
        out: List[Mapping[str, Any]] = []
        for item in payload:
            if not isinstance(item, Mapping):
                continue
            if "trace_spans" in item and isinstance(item["trace_spans"], list):
                out.extend(r for r in item["trace_spans"] if isinstance(r, Mapping))
            elif "trace" in item and isinstance(item["trace"], list):
                out.extend(r for r in item["trace"] if isinstance(r, Mapping))
            elif "cases" in item and isinstance(item["cases"], list):
                out.extend(_extract_trace_records(item["cases"]))
            else:
                out.append(item)
        return out
    if isinstance(payload, Mapping):
        for key in ("records", "trace", "trace_spans", "events"):
            if isinstance(payload.get(key), list):
                return _extract_trace_records(payload[key])
        if "cases" in payload and isinstance(payload["cases"], list):
            return _extract_trace_records(payload["cases"])
        return [payload]
    return []


def load_trace_file(path: str | Path) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"trace input not found: {p}")
    suffix = p.suffix.lower()
    if suffix in (".sqlite", ".sqlite3", ".db"):
        return load_blackboard_sqlite(p)
    text = p.read_text(encoding="utf-8")
    records: List[Mapping[str, Any]] = []
    stripped = text.strip()
    if not stripped:
        return []
    if suffix == ".jsonl" or (suffix != ".json" and "\n" in stripped):
        try:
            records = _extract_trace_records(
                [json.loads(line) for line in text.splitlines() if line.strip()]
            )
        except json.JSONDecodeError:
            records = _extract_trace_records(json.loads(stripped))
    else:
        records = _extract_trace_records(json.loads(stripped))
    events: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records):
        events.extend(_events_from_trace_record(rec, default_turn_id=f"record-{idx}"))
    return events


def events_from_sample() -> List[Dict[str, Any]]:
    return events_from_records(generate_sample_records())


def _json_or_text(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return value
    return value


def load_blackboard_sqlite(path: str | Path) -> List[Dict[str, Any]]:
    """Load events from a SQLite blackboard (jobs/attempts/escalation tables)
    or from a ``trace_records`` table when present."""
    p = Path(path)
    conn = sqlite3.connect(str(p))
    conn.row_factory = sqlite3.Row
    events: List[Dict[str, Any]] = []
    try:
        tables = {
            str(row[0])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        # Optional trace_records / trace table containing JSON payloads.
        for table in ("trace_records", "trace", "records", "events"):
            if table not in tables:
                continue
            rows = conn.execute(f"SELECT * FROM {table}").fetchall()
            for row in rows:
                rec_dict = dict(row)
                payload = None
                for key in (
                    "record_json",
                    "payload_json",
                    "data_json",
                    "json",
                    "record",
                    "payload",
                ):
                    if key in rec_dict:
                        payload = rec_dict[key]
                        break
                if payload is None:
                    payload = rec_dict
                else:
                    payload = _json_or_text(payload)
                if isinstance(payload, list):
                    records = _extract_trace_records(payload)
                elif isinstance(payload, Mapping):
                    records = _extract_trace_records(payload)
                else:
                    records = []
                for rec in records:
                    events.extend(_events_from_trace_record(rec))
        job_kinds: Dict[str, str] = {}
        if "jobs" in tables:
            for row in conn.execute("SELECT * FROM jobs").fetchall():
                rd = dict(row)
                jid = str(rd.get("job_id", "job"))
                job_kinds[jid] = str(rd.get("kind", "job"))
        if "attempts" in tables:
            rows = conn.execute("SELECT * FROM attempts ORDER BY attempt_id").fetchall()
            for row in rows:
                rd = dict(row)
                jid = str(rd.get("job_id", "job"))
                hop = _safe_int(rd.get("hop", 1), 1)
                status = str(rd.get("status", "proposed"))
                accepted = bool(rd.get("accepted", 0))
                diag = _json_or_text(rd.get("diagnostic_json", "{}"))
                if not isinstance(diag, Mapping):
                    diag = {"diagnostic": diag}
                patch = _json_or_text(rd.get("patch_json", "{}"))
                targets = _json_or_text(rd.get("target_ids_json", "[]"))
                reason = diag.get("reason") or ("none" if accepted else status)
                reason_s = str(reason)
                kind = _KIND_PROPOSAL
                rollback = not accepted
                verifier_veto = False
                rollback_on_regress = False
                if reason_s == "rollback_on_regress":
                    kind = _KIND_ROLLBACK
                    rollback_on_regress = True
                    rollback = True
                elif "veto" in reason_s.lower():
                    kind = _KIND_VERIFIER_VETO
                    verifier_veto = True
                    rollback = True
                elif not accepted or status in (
                    "rolled_back",
                    "duplicate_rejected",
                    "rejected",
                ):
                    kind = _KIND_ROLLBACK
                    rollback = True
                elif status in ("verified", "accepted") and accepted:
                    kind = _KIND_PROPOSAL
                data = {
                    "status": status,
                    "reason": reason_s,
                    "rollback": rollback,
                    "rollback_on_regress": rollback_on_regress,
                    "verifier_veto": verifier_veto,
                    "blame_ids": targets,
                    "tool_feedback": diag,
                    "patch": patch,
                    "proposal_status": status,
                    "accepted": accepted,
                    "tier": max(0, hop - 1),
                }
                events.extend(
                    _events_from_payload(
                        turn_id=jid,
                        round_index=hop,
                        role=job_kinds.get(jid, "blackboard"),
                        span_name=kind,
                        data=data,
                        status=status,
                    )
                )
        if "escalation_rows" in tables:
            rows = conn.execute(
                "SELECT * FROM escalation_rows ORDER BY row_id"
            ).fetchall()
            last_tier: Dict[str, int] = {}
            for row in rows:
                rd = dict(row)
                item_id = str(rd.get("item_id", "item"))
                tier = _safe_int(rd.get("tier", 0), 0)
                prev = last_tier.get(item_id)
                tier_from = prev if prev is not None and tier > prev else None
                tier_to = tier if tier_from is not None else None
                reason = rd.get("escalation_reason")
                data = {
                    "tier": tier,
                    "tier_from": tier_from,
                    "tier_to": tier_to,
                    "escalation_reason": reason,
                    "status": rd.get("status"),
                    "reason": reason,
                    "blame_ids": _json_or_text(rd.get("blame_ids_json", "[]")),
                    "locked_clues": _json_or_text(rd.get("locked_clues_json", "[]")),
                    "tool_feedback": _json_or_text(
                        rd.get("tool_feedback_json", "{}")
                    ),
                    "rank": rd.get("rank"),
                    "budget_left": rd.get("budget_left"),
                    "attempt_hash": rd.get("attempt_hash"),
                    "escalation_jump": tier_from is not None and tier_to is not None,
                }
                events.extend(
                    _events_from_payload(
                        turn_id=item_id,
                        round_index=tier,
                        role="escalation_policy",
                        span_name="escalation",
                        data=data,
                        status=rd.get("status"),
                    )
                )
                last_tier[item_id] = tier
    finally:
        conn.close()
    events.sort(
        key=lambda e: (
            str(e.get("turn_id", "")),
            _safe_int(e.get("round", 0)),
            _safe_int(e.get("tier_to", e.get("tier", 0)) or 0),
        )
    )
    return events


def generate_sample_records() -> List[Dict[str, Any]]:
    """Tiny deterministic ``onb.trace.v2`` sample exercising every panel."""
    def span(turn_id: str, name: str, data: Mapping[str, Any]) -> Dict[str, Any]:
        return {
            "schema": "onb.trace.v2",
            "event": "span",
            "turn_id": turn_id,
            "step_index": int(data.get("round", 0)),
            "span": {
                "name": name,
                "status": "ok",
                "data": {
                    "role": "blackboard",
                    "round": int(data.get("round", 0)),
                    "pheromone_delta": 0.0,
                    "rollback": False,
                    **dict(data),
                },
            },
        }

    return [
        span(
            "item-alpha",
            "constraint",
            {
                "role": "parser_a",
                "round": 0,
                "proposals": {"cid": 1, "op": "at_house_1_based", "k": 2},
                "disagreements": [
                    {"role": "parser_b", "op": "at_house_1_based", "k": 3}
                ],
                "changed_cids": [1],
            },
        ),
        span(
            "item-alpha",
            "tool",
            {
                "role": "inverse_verifier",
                "round": 0,
                "verifier_veto": True,
                "reason": "verifier_veto",
                "blame_ids": ["cid:1", "rule:service.replicas"],
                "tool_feedback": {"clue_1": "unsupported relative clause"},
            },
        ),
        span(
            "item-alpha",
            "rollback",
            {
                "role": "blackboard",
                "round": 0,
                "rollback": True,
                "rollback_on_regress": True,
                "reason": "rollback_on_regress",
                "blame_ids": ["cid:1"],
                "tool_feedback": {"candidate_rank": 0.2, "previous_rank": 1.0},
            },
        ),
        span(
            "item-alpha",
            "tool",
            {
                "role": "escalation_policy",
                "round": 0,
                "tier": 1,
                "tier_from": 0,
                "tier_to": 1,
                "escalation_reason": "unsat_after_repair",
                "blame_ids": ["cid:1"],
                "tool_feedback": {"tokens": 12, "budget_left": 8},
                "escalation_jump": True,
            },
        ),
        span(
            "item-alpha",
            "constraint",
            {
                "role": "canonical_rewriter",
                "round": 1,
                "proposals": {"cid": 1, "text": "The person is in house 2."},
                "disagreements": [
                    {"role": "parser_b", "text": "The person is in house 1."}
                ],
                "changed_cids": [1],
            },
        ),
        span(
            "item-alpha",
            "tool",
            {
                "role": "escalation_policy",
                "round": 1,
                "tier": 2,
                "tier_from": 1,
                "tier_to": 2,
                "escalation_reason": "ab_disagreement",
                "blame_ids": ["cid:1"],
                "tool_feedback": {"tokens": 9, "budget_left": 3},
                "escalation_jump": True,
            },
        ),
        span(
            "item-alpha",
            "sync",
            {
                "role": "blackboard",
                "round": 2,
                "tier": 2,
                "status": "verified",
                "proposals": {"cid": 1, "op": "at_house_1_based", "k": 2},
                "changed_cids": [1],
                "accepted_cids": [1],
            },
        ),
        span(
            "item-beta",
            "sync",
            {
                "role": "blackboard",
                "round": 0,
                "status": "verified",
                "proposals": {"cid": 2, "op": "same_entity", "a": "A", "b": "red"},
                "accepted_cids": [2],
            },
        ),
    ]


def write_sample_trace(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for record in generate_sample_records():
            fh.write(json.dumps(record, sort_keys=True) + "\n")
    return out


def _json_for_script(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=True, sort_keys=True)
    return (
        text.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _event_to_static_card(event: Mapping[str, Any]) -> str:
    turn_id = html.escape(str(event.get("turn_id", "")))
    kind = html.escape(str(event.get("kind", "")))
    role = html.escape(str(event.get("role", "")))
    round_i = html.escape(str(event.get("round", 0)))
    summary = html.escape(str(event.get("summary", "")))
    blame = html.escape(", ".join(str(x) for x in (event.get("blame_ids") or [])))
    feedback_raw = event.get("tool_feedback")
    if isinstance(feedback_raw, (dict, list)):
        feedback = html.escape(json.dumps(feedback_raw, sort_keys=True))
    else:
        feedback = html.escape(str(feedback_raw or ""))
    reason = html.escape(str(event.get("reason") or ""))
    tier_from = event.get("tier_from")
    tier_to = event.get("tier_to")
    tier_text = ""
    if tier_from is not None and tier_to is not None:
        tier_text = html.escape(f"Tier {tier_from} &rarr; Tier {tier_to}".replace("&rarr;", "→"))
    return (
        f'<article class="event-card kind-{kind}" '
        f'data-item="{turn_id}" data-round="{round_i}">'
        f'<header><span class="badge">{kind}</span> '
        f'<strong>{turn_id}</strong> · round {round_i} · role <code>{role}</code>'
        f'{(" · " + tier_text) if tier_text else ""}</header>'
        f'<p>{summary}</p>'
        f'<div class="meta"><span>blame_ids: <code>{blame or "[]"}</code></span>'
        f'<span>tool_feedback: <code>{feedback or "{}"}</code></span>'
        f'{f"<span>reason: <code>{reason}</code></span>" if reason else ""}</div>'
        f'</article>'
    )


def render_replay_html(
    events: Sequence[Mapping[str, Any]],
    *,
    title: str = "onb-swarm Trace Replay Viewer",
) -> str:
    """Render events into a single self-contained, XSS-safe HTML document."""
    clean_events: List[Dict[str, Any]] = []
    for idx, event in enumerate(events):
        item = dict(event)
        item.setdefault("turn_id", f"item-{idx}")
        item.setdefault("round", 0)
        item.setdefault("role", "unknown")
        item.setdefault("kind", _KIND_OTHER)
        item.setdefault("summary", "")
        item.setdefault("details", {})
        item.setdefault("blame_ids", [])
        item.setdefault("tool_feedback", {})
        clean_events.append(item)
    clean_events.sort(
        key=lambda e: (
            str(e.get("turn_id", "")),
            _safe_int(e.get("round", 0)),
        )
    )
    items = sorted({str(e.get("turn_id", "")) for e in clean_events})
    rounds = sorted({_safe_int(e.get("round", 0)) for e in clean_events}) or [0]
    kind_counts: Dict[str, int] = {}
    for event in clean_events:
        k = str(event.get("kind", _KIND_OTHER))
        kind_counts[k] = kind_counts.get(k, 0) + 1
    badges = "".join(
        f'<span class="badge">{html.escape(k)}: {v}</span>'
        for k, v in sorted(kind_counts.items())
    )
    static_cards = "\n".join(_event_to_static_card(e) for e in clean_events)
    items_json = _json_for_script(items)
    rounds_json = _json_for_script(rounds)
    events_json = _json_for_script(clean_events)
    title_escaped = html.escape(title)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title_escaped}</title>
<style>
:root {{ color-scheme: light dark; --bg:#0f172a; --panel:#111c33; --fg:#e6edf7; --muted:#9fb0c8; --accent:#4ea1ff; --warn:#ffb454; --bad:#ff6b6b; --ok:#5bd68f; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif; background:var(--bg); color:var(--fg); }}
header.top {{ padding:1rem 1.25rem; border-bottom:1px solid #24314d; }}
h1 {{ margin:0 0 .35rem; font-size:1.2rem; }}
.sub {{ color:var(--muted); font-size:.85rem; }}
.controls {{ display:flex; flex-wrap:wrap; gap:.75rem; align-items:center; padding:1rem 1.25rem; background:var(--panel); border-bottom:1px solid #24314d; position:sticky; top:0; z-index:2; }}
.controls label {{ font-size:.85rem; color:var(--muted); display:flex; gap:.4rem; align-items:center; }}
select, input[type=range], button {{ font:inherit; }}
select, button {{ background:#1a2947; color:var(--fg); border:1px solid #344568; border-radius:6px; padding:.35rem .55rem; }}
.pill {{ padding:.2rem .55rem; border-radius:999px; background:#1a2947; border:1px solid #344568; font-size:.78rem; color:var(--muted); }}
.ladder {{ display:flex; flex-wrap:wrap; gap:.35rem; align-items:center; font-size:.82rem; }}
.tier {{ padding:.15rem .5rem; border-radius:5px; border:1px solid #344568; background:#17233d; }}
.tier.active {{ border-color:var(--accent); color:var(--accent); }}
main {{ padding:1rem 1.25rem 2.5rem; max-width:1400px; margin:0 auto; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(320px, 1fr)); gap:1rem; }}
.panel {{ background:var(--panel); border:1px solid #24314d; border-radius:10px; padding:.85rem; min-height:120px; }}
.panel h2 {{ margin:0 0 .6rem; font-size:.95rem; }}
.event-card {{ border:1px solid #2b3b5c; border-left:4px solid var(--accent); border-radius:8px; padding:.65rem; margin:.5rem 0; background:#0f1a30; }}
.event-card.kind-rollback {{ border-left-color:var(--warn); }}
.event-card.kind-verifier_veto {{ border-left-color:var(--bad); }}
.event-card.kind-escalation {{ border-left-color:var(--ok); }}
.event-card.kind-disagreement {{ border-left-color:#c084fc; }}
.event-card header {{ font-size:.82rem; color:var(--muted); margin-bottom:.25rem; }}
.event-card p {{ margin:.3rem 0; font-size:.9rem; }}
.meta {{ display:flex; flex-direction:column; gap:.2rem; font-size:.78rem; color:var(--muted); }}
.badge {{ display:inline-block; font-size:.7rem; padding:.1rem .45rem; border-radius:999px; background:#1d2d4d; border:1px solid #344568; color:var(--fg); }}
code {{ color:#b7d4ff; word-break:break-word; }}
.empty {{ color:var(--muted); font-size:.85rem; font-style:italic; }}
details.fallback {{ margin-top:1.25rem; }}
pre.raw {{ background:#0b1426; border:1px solid #24314d; border-radius:8px; padding:.75rem; overflow:auto; font-size:.78rem; max-height:50vh; }}
</style>
</head>
<body>
<header class="top">
  <h1>{title_escaped}</h1>
  <div class="sub">Simulated / CPU trace replay · self-contained static HTML · no CDN or external JS · scrub rounds &amp; items below.</div>
  <div class="sub" style="margin-top:.4rem">{badges or '<span class="badge">no events</span>'}</div>
</header>
<section class="controls" aria-label="Replay controls">
  <label>Item <select id="itemSelect" aria-label="Select item"></select></label>
  <label>Round <input id="roundSlider" type="range" min="0" max="{max(0, len(rounds) - 1)}" value="0" step="1" aria-label="Scrub round"> <span id="roundLabel">round {rounds[0]}</span></label>
  <button id="prevBtn" type="button">← Prev</button>
  <button id="nextBtn" type="button">Next →</button>
  <span class="pill" id="statusPill">{len(clean_events)} events · {len(items)} items · {len(rounds)} rounds</span>
  <div class="ladder" id="tierLadder" aria-label="Tier ladder"></div>
</section>
<main>
  <section class="grid" aria-label="Replay detail panels">
    <div class="panel" id="proposalPanel"><h2>Role proposals &amp; disagreements</h2><div id="proposalBody"></div></div>
    <div class="panel" id="blamePanel"><h2>blame_ids &amp; tool feedback</h2><div id="blameBody"></div></div>
    <div class="panel" id="vetoPanel"><h2>Verifier vetoes</h2><div id="vetoBody"></div></div>
    <div class="panel" id="rollbackPanel"><h2>rollback_on_regress saves</h2><div id="rollbackBody"></div></div>
    <div class="panel" id="escalationPanel"><h2>Tier escalation jumps (Tier 0 → … → Tier K)</h2><div id="escalationBody"></div></div>
    <div class="panel" id="timelinePanel"><h2>Selected window timeline</h2><div id="timelineBody"></div><pre class="raw" id="rawEvent"></pre></div>
  </section>
  <details class="fallback">
    <summary class="pill">Server-rendered escape-safe static timeline ({len(clean_events)} events)</summary>
    <div id="staticTimeline">
{static_cards}
    </div>
  </details>
</main>
<script id="replay-data" type="application/json">{events_json}</script>
<script>
(function () {{
  "use strict";
  var EVENTS = JSON.parse(document.getElementById("replay-data").textContent);
  var ITEMS = {items_json};
  var ROUNDS = {rounds_json};
  var itemSelect = document.getElementById("itemSelect");
  var roundSlider = document.getElementById("roundSlider");
  var roundLabel = document.getElementById("roundLabel");
  var prevBtn = document.getElementById("prevBtn");
  var nextBtn = document.getElementById("nextBtn");
  var statusPill = document.getElementById("statusPill");
  var tierLadder = document.getElementById("tierLadder");

  function isObject(v) {{ return v && typeof v === "object" && !Array.isArray(v); }}
  function stringify(v) {{
    if (typeof v === "string") return v;
    try {{ return JSON.stringify(v); }} catch (e) {{ return String(v); }}
  }}
  function el(tag, text, cls) {{
    var n = document.createElement(tag);
    if (text !== undefined && text !== null) n.textContent = String(text);
    if (cls) n.className = cls;
    return n;
  }}
  function card(ev) {{
    var c = el("article", null, "event-card kind-" + ev.kind);
    var h = el("header");
    h.appendChild(el("span", ev.kind, "badge"));
    h.appendChild(document.createTextNode(" " + ev.turn_id + " · round " + ev.round + " · role " + ev.role));
    c.appendChild(h);
    c.appendChild(el("p", ev.summary));
    var meta = el("div", null, "meta");
    meta.appendChild(el("span", "blame_ids: " + stringify(ev.blame_ids)));
    meta.appendChild(el("span", "tool_feedback: " + stringify(ev.tool_feedback)));
    if (ev.reason) meta.appendChild(el("span", "reason: " + ev.reason));
    if (ev.tier_from !== null && ev.tier_from !== undefined && ev.tier_to !== null && ev.tier_to !== undefined) {{
      meta.appendChild(el("span", "tier jump: Tier " + ev.tier_from + " → Tier " + ev.tier_to));
    }}
    c.appendChild(meta);
    return c;
  }}
  function fill(id, events, emptyText) {{
    var body = document.getElementById(id);
    while (body.firstChild) body.removeChild(body.firstChild);
    if (!events.length) {{
      body.appendChild(el("p", emptyText || "No events in this window.", "empty"));
      return;
    }}
    events.forEach(function (ev) {{ body.appendChild(card(ev)); }});
  }}
  function currentItem() {{ return itemSelect.value; }}
  function currentRound() {{ return ROUNDS[Number(roundSlider.value)] || 0; }}
  function inWindow(ev) {{
    var itemOk = currentItem() === "*" || String(ev.turn_id) === currentItem();
    return itemOk && Number(ev.round) <= currentRound();
  }}
  function render() {{
    var round = currentRound();
    roundLabel.textContent = "through round " + round;
    var visible = EVENTS.filter(inWindow);
    statusPill.textContent = visible.length + " / " + EVENTS.length + " events · " + currentItem() + " · through round " + round;
    fill("proposalBody", visible.filter(function (e) {{ return e.kind === "proposal" || e.kind === "disagreement"; }}));
    fill("blameBody", visible.filter(function (e) {{ return (e.blame_ids && e.blame_ids.length) || (isObject(e.tool_feedback) ? Object.keys(e.tool_feedback).length : !!e.tool_feedback); }}));
    fill("vetoBody", visible.filter(function (e) {{ return e.kind === "verifier_veto" || e.verifier_veto; }}));
    fill("rollbackBody", visible.filter(function (e) {{ return e.rollback_on_regress || e.kind === "rollback"; }}));
    fill("escalationBody", visible.filter(function (e) {{ return e.kind === "escalation"; }}));
    fill("timelineBody", visible);
    var raw = document.getElementById("rawEvent");
    raw.textContent = visible.length ? JSON.stringify(visible[visible.length - 1], null, 2) : "{{}}";
    var maxTier = 0;
    visible.forEach(function (e) {{
      [e.tier, e.tier_to].forEach(function (t) {{ if (typeof t === "number" && t > maxTier) maxTier = t; }});
    }});
    while (tierLadder.firstChild) tierLadder.removeChild(tierLadder.firstChild);
    for (var t = 0; t <= maxTier; t++) {{
      tierLadder.appendChild(el("span", "Tier " + t, "tier" + (t === maxTier ? " active" : "")));
      if (t < maxTier) tierLadder.appendChild(el("span", "→"));
    }}
  }}
  itemSelect.appendChild(el("option", "All items", ""));
  itemSelect.firstChild.value = "*";
  ITEMS.forEach(function (item) {{
    var opt = el("option", item, "");
    opt.value = item;
    itemSelect.appendChild(opt);
  }});
  roundSlider.max = String(Math.max(0, ROUNDS.length - 1));
  roundSlider.addEventListener("input", render);
  itemSelect.addEventListener("change", render);
  prevBtn.addEventListener("click", function () {{ roundSlider.value = String(Math.max(0, Number(roundSlider.value) - 1)); render(); }});
  nextBtn.addEventListener("click", function () {{ roundSlider.value = String(Math.min(ROUNDS.length - 1, Number(roundSlider.value) + 1)); render(); }});
  render();
}})();
</script>
</body>
</html>
"""


def replay_to_html(
    input_path: str | Path,
    output_path: str | Path,
    *,
    title: Optional[str] = None,
) -> Path:
    events = load_trace_file(input_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        render_replay_html(events, title=title or "onb-swarm Trace Replay Viewer"),
        encoding="utf-8",
    )
    return out


__all__ = [
    "REPLAY_SCHEMA",
    "events_from_records",
    "events_from_sample",
    "load_trace_file",
    "load_blackboard_sqlite",
    "generate_sample_records",
    "write_sample_trace",
    "render_replay_html",
    "replay_to_html",
]
