"""Pure-Python ordered GBNF generator for ZebraLogic per-clue translation.

The existing ``onb.logic_translation.v4_per_clue_micro`` XGrammar schema emits
compact single-clue JSON objects with explicit, non-alphabetical property
order ``op``, ``a``, ``b``, ``k`` (``b`` only for binary/distance operators and
``k`` only for position/distance operators).  This module emits an equivalent
raw GBNF grammar with the same dynamic per-puzzle entity enums and integer
``k`` ranges so the zero-fork C++ ``onb-server`` runtime can constrain decoding
without XGrammar.

Only the Python standard library is used.
"""

from __future__ import annotations

import json
from typing import Iterable, List, Optional, Sequence, Tuple

# Mirrors onb.logic_translation.* operator names (kept local so this helper is
# standalone and testable without open-neural-bus installed).
SAME_ENTITY = "same_entity"
NOT_SAME_ENTITY = "not_same_entity"
ADJACENT = "adjacent"
ANYWHERE_LEFT_OF = "anywhere_left_of"
ANYWHERE_RIGHT_OF = "anywhere_right_of"
IMMEDIATELY_LEFT_OF = "immediately_left_of"
IMMEDIATELY_RIGHT_OF = "immediately_right_of"
DISTANCE_EQ = "distance_eq"
AT_HOUSE_1_BASED = "at_house_1_based"
NOT_AT_HOUSE_1_BASED = "not_at_house_1_based"

BINARY_OPS: Tuple[str, ...] = (
    SAME_ENTITY,
    NOT_SAME_ENTITY,
    ADJACENT,
    ANYWHERE_LEFT_OF,
    ANYWHERE_RIGHT_OF,
    IMMEDIATELY_LEFT_OF,
    IMMEDIATELY_RIGHT_OF,
)
POSITION_OPS: Tuple[str, ...] = (AT_HOUSE_1_BASED, NOT_AT_HOUSE_1_BASED)
DISTANCE_OPS: Tuple[str, ...] = (DISTANCE_EQ,)
TRANSLATION_OPS: Tuple[str, ...] = (
    SAME_ENTITY,
    NOT_SAME_ENTITY,
    ADJACENT,
    ANYWHERE_LEFT_OF,
    ANYWHERE_RIGHT_OF,
    IMMEDIATELY_LEFT_OF,
    IMMEDIATELY_RIGHT_OF,
    DISTANCE_EQ,
    AT_HOUSE_1_BASED,
    NOT_AT_HOUSE_1_BASED,
)


def gbnf_escape(text: str) -> str:
    """Escape raw text for inclusion inside a GBNF double-quoted literal."""
    out: List[str] = []
    for ch in str(text):
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\x{ord(ch):02x}")
        else:
            out.append(ch)
    return "".join(out)


def gbnf_literal(text: str) -> str:
    """Return a GBNF literal matching ``text`` byte-for-byte."""
    return '"' + gbnf_escape(text) + '"'


def gbnf_json_string_literal(value: str) -> str:
    """Return a GBNF literal matching the JSON encoding of string ``value``.

    The JSON token (including its surrounding quotes and JSON escapes) is
    escaped again for GBNF, so entities containing quotes, backslashes, or
    control characters still match exactly one JSON string.
    """
    json_token = json.dumps(str(value), ensure_ascii=False, separators=(",", ":"))
    return gbnf_literal(json_token)


def _dedupe(items: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for item in items:
        text = str(item)
        if text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def _rule(name: str, alternatives: Sequence[str]) -> str:
    if not alternatives:
        raise ValueError(f"GBNF rule {name!r} has no alternatives")
    return f"{name} ::= " + " | ".join(alternatives)


def _op_rule_body(op: str, entities_rule: str, k_pos_rule: str, k_dist_rule: str) -> str:
    """Ordered JSON object body for one operator (``op``, ``a``, ``b``, ``k``)."""
    prefix = gbnf_literal('{"op":' + json.dumps(op, ensure_ascii=False) + ',"a":')
    if op in POSITION_OPS:
        return f"{prefix} {entities_rule} {gbnf_literal(',"k":')} {k_pos_rule} {gbnf_literal('}')}"
    if op in DISTANCE_OPS:
        return (
            f"{prefix} {entities_rule} {gbnf_literal(',"b":')} {entities_rule} "
            f"{gbnf_literal(',"k":')} {k_dist_rule} {gbnf_literal('}')}"
        )
    if op in BINARY_OPS:
        return (
            f"{prefix} {entities_rule} {gbnf_literal(',"b":')} {entities_rule} "
            f"{gbnf_literal('}')}"
        )
    raise ValueError(f"unsupported ZebraLogic translation op: {op!r}")


def build_zebralogic_gbnf(
    entities: Sequence[str],
    num_positions: int,
    *,
    ops: Optional[Sequence[str]] = None,
    max_constraints: int = 2,
    include_top_level: bool = True,
) -> str:
    """Build ordered GBNF for the per-clue ZebraLogic translation schema.

    Parameters
    ----------
    entities:
        Exact dynamic entity enum for the puzzle (bare values in value mode or
        ``"Category:value"`` pairs in pair mode), matching
        ``PuzzleHeader.entity_strings()``.
    num_positions:
        Grid width ``N``; position ``k`` is ``1..N`` and distance ``k`` is
        ``1..N-1`` (matching ``_single_clue_op_variant`` in the XGrammar schema).
    ops:
        Optional subset/order of operators; defaults to all translation ops.
    max_constraints:
        ``1`` or ``2`` (the per-clue micro schema permits 1-2 atomic
        constraints).
    include_top_level:
        When True (default), emit ``{"constraints":[...]}`` matching the
        Parser A/B prompt contract. When False, emit a bare constraint object
        with keys ordered ``op``, ``a``, ``b``, ``k``.
    """
    entity_values = _dedupe(entities)
    if not entity_values:
        raise ValueError("entities must be non-empty")
    if any(not str(value) for value in entity_values):
        raise ValueError("entity enum entries must be non-empty strings")
    n_pos = int(num_positions)
    if n_pos < 2:
        raise ValueError("num_positions must be >= 2")
    max_c = int(max_constraints)
    if max_c not in (1, 2):
        raise ValueError("max_constraints must be 1 or 2")

    allowed_ops = [str(op) for op in (ops if ops is not None else TRANSLATION_OPS)]
    if not allowed_ops:
        raise ValueError("ops must be non-empty")
    for op in allowed_ops:
        if op not in TRANSLATION_OPS:
            raise ValueError(f"unsupported ZebraLogic translation op: {op!r}")
    allowed_ops = _dedupe(allowed_ops)

    entity_lits = [gbnf_json_string_literal(value) for value in entity_values]
    pos_ks = [gbnf_literal(str(k)) for k in range(1, n_pos + 1)]
    dist_max = max(1, n_pos - 1)
    dist_ks = [gbnf_literal(str(k)) for k in range(1, dist_max + 1)]

    lines: List[str] = []

    # Entity / k enum rules. NB: llama.cpp GBNF rule names allow only
    # [A-Za-z0-9-] (underscores are rejected by parse_name()).
    lines.append(_rule("entity", entity_lits))
    lines.append(_rule("kpos", pos_ks))
    lines.append(_rule("kdist", dist_ks))

    op_rule_names: List[str] = []
    for op in allowed_ops:
        rule_name = "c-" + op.replace("_", "-")
        op_rule_names.append(rule_name)
        body = _op_rule_body(op, "entity", "kpos", "kdist")
        lines.append(f"{rule_name} ::= {body}")
    lines.append(_rule("constraint", op_rule_names))

    if include_top_level:
        open_lit = gbnf_literal('{"constraints":[')
        sep_lit = gbnf_literal(",")
        close_lit = gbnf_literal("]}")
        if max_c == 1:
            root = f"root ::= {open_lit} constraint {close_lit}"
        else:
            root = (
                f"root ::= {open_lit} constraint "
                f"({sep_lit} constraint)? {close_lit}"
            )
        lines.insert(0, root)
    else:
        lines.insert(0, "root ::= constraint")

    return "\n".join(lines) + "\n"


def build_zebralogic_single_clue_gbnf(
    entities: Sequence[str],
    num_positions: int,
    **kwargs,
) -> str:
    """Alias for :func:`build_zebralogic_gbnf` (per-clue translation grammar)."""
    return build_zebralogic_gbnf(entities, num_positions, **kwargs)


__all__ = [
    "SAME_ENTITY",
    "NOT_SAME_ENTITY",
    "ADJACENT",
    "ANYWHERE_LEFT_OF",
    "ANYWHERE_RIGHT_OF",
    "IMMEDIATELY_LEFT_OF",
    "IMMEDIATELY_RIGHT_OF",
    "DISTANCE_EQ",
    "AT_HOUSE_1_BASED",
    "NOT_AT_HOUSE_1_BASED",
    "BINARY_OPS",
    "POSITION_OPS",
    "DISTANCE_OPS",
    "TRANSLATION_OPS",
    "gbnf_escape",
    "gbnf_literal",
    "gbnf_json_string_literal",
    "build_zebralogic_gbnf",
    "build_zebralogic_single_clue_gbnf",
]
