"""Safe FOL JSON-AST compiler and exact Z3 3-way entailment tool.

This module never calls ``exec()`` on model output.  It defines a compact,
order-preserving JSON AST schema (``onb.schema.v2``, ``op`` first), a strict
post-decode :func:`sanity_gate`, a deterministic Z3 compiler over an uninterpreted
finite-symbol signature, and a deterministic parser used **only** to prepare
training labels from the gold ``premises-FOL`` / ``conclusion-FOL`` fields of
``tasksource/folio``.

Public contracts
----------------
* :func:`build_fol_ast_schema` — recursive ``onb.schema.v2`` JSON Schema for
  constrained decoding with dynamic per-story predicate/constant enums and
  ``op`` as the first object property (never alphabetically sorted).
* :func:`sanity_gate` — validates AST shape, depth cap ``<= 6``, exact
  predicate arity, bound variables, and zero out-of-vocabulary symbols.
* :func:`solve_fol` / :class:`FolZ3Tool` — deterministic Z3 3-way entailment
  (``True`` / ``False`` / ``Uncertain``) with a distinct
  ``inconsistent_premises`` status + minimal ``unsat_core_ids`` and a distinct
  ``solver_unknown`` status (never conflated with ``Uncertain``).
* :func:`parse_fol_formula` / :func:`parse_fol_row` — deterministic recursive
  descent parser for FOLIO gold annotations (training-label preparation only;
  no regex extraction is used at inference).

Hard SQLite policy caps (defaults, also loadable from a SQLite DB):
``max_solver_timeout_ms = 500``, ``max_formulas = 40``,
``max_quantifier_depth = 3``.  The enforcement values are *min(policy, hard
cap)* so an over-permissive database can never raise a hard ceiling.
"""

from __future__ import annotations

import copy
import json
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from onb.tool import SymbolicTool, ToolOutcome

SCHEMA_VERSION = "onb.fol_ast.v2"
RESULT_SCHEMA = "onb.fol_result.v1"
POLICY_SCHEMA = "onb.fol_policy.v1"

STATUS_CONSISTENT = "consistent"
STATUS_INCONSISTENT_PREMISES = "inconsistent_premises"
STATUS_SOLVER_UNKNOWN = "solver_unknown"
STATUS_SANITY_REJECTED = "sanity_rejected"

LABELS: Tuple[str, ...] = ("True", "False", "Uncertain")
VARS: Tuple[str, ...] = ("x", "y", "z")
EQ_PRED = "Eq"

HARD_MAX_DEPTH = 6
HARD_MAX_SOLVER_TIMEOUT_MS = 500
HARD_MAX_FORMULAS = 40
HARD_MAX_QUANTIFIER_DEPTH = 3
MAX_ARITY = 4

ATOM_OPS: Tuple[str, ...] = ("atom1", "atom2", "atom3", "atom4")
LEGACY_ATOM_OP = "atom"
_ATOM_ARG_KEYS: Tuple[str, ...] = ("a", "b", "c", "d")
NODE_OPS: Tuple[str, ...] = (
    "atom",
    "atom1",
    "atom2",
    "atom3",
    "atom4",
    "not",
    "and",
    "or",
    "xor",
    "implies",
    "iff",
    "forall",
    "exists",
)
BINARY_OPS: Tuple[str, ...] = ("and", "or", "xor", "implies", "iff")
QUANTIFIER_OPS: Tuple[str, ...] = ("forall", "exists")


def is_atom_op(op: Any) -> bool:
    return str(op) == LEGACY_ATOM_OP or str(op) in ATOM_OPS


def atom_op_for_arity(arity: int) -> str:
    arity = int(arity)
    if 1 <= arity <= len(_ATOM_ARG_KEYS):
        return f"atom{arity}"
    return LEGACY_ATOM_OP


def atom_op_arity(op: Any) -> Optional[int]:
    op = str(op)
    if op in ATOM_OPS:
        return int(op[4:])
    return None


def atom_parts(node: Mapping[str, Any]) -> Tuple[str, List[Any], bool]:
    """Return ``(pred, args, neg)`` for atom/atom1..atom4 nodes."""
    op = str(node.get("op", ""))
    if op in ATOM_OPS:
        arity = int(op[4:])
        args = [node.get(k) for k in _ATOM_ARG_KEYS[:arity]]
    else:
        args = list(node.get("args") or [])
    return str(node.get("pred")), args, bool(node.get("neg", False))

_PRED_NAME_RE = re.compile(r"^[^\s(){},]+$")


# ---------------------------------------------------------------------------
# Policy caps (SQLite-backed)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FolPolicy:
    max_solver_timeout_ms: int = HARD_MAX_SOLVER_TIMEOUT_MS
    max_formulas: int = HARD_MAX_FORMULAS
    max_quantifier_depth: int = HARD_MAX_QUANTIFIER_DEPTH
    max_depth: int = HARD_MAX_DEPTH
    schema: str = POLICY_SCHEMA

    def clamped(self) -> "FolPolicy":
        return FolPolicy(
            max_solver_timeout_ms=max(
                1, min(int(self.max_solver_timeout_ms), HARD_MAX_SOLVER_TIMEOUT_MS)
            ),
            max_formulas=max(1, min(int(self.max_formulas), HARD_MAX_FORMULAS)),
            max_quantifier_depth=max(
                0, min(int(self.max_quantifier_depth), HARD_MAX_QUANTIFIER_DEPTH)
            ),
            max_depth=max(1, min(int(self.max_depth), HARD_MAX_DEPTH)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "max_solver_timeout_ms": int(self.max_solver_timeout_ms),
            "max_formulas": int(self.max_formulas),
            "max_quantifier_depth": int(self.max_quantifier_depth),
            "max_depth": int(self.max_depth),
        }


def ensure_policy_db(path: str | Path) -> Path:
    """Create/refresh the SQLite policy cap table with hard defaults."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(out))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS policy_caps (
                key TEXT PRIMARY KEY,
                value INTEGER NOT NULL
            )
            """
        )
        defaults = {
            "schema_version": 1,
            "max_solver_timeout_ms": HARD_MAX_SOLVER_TIMEOUT_MS,
            "max_formulas": HARD_MAX_FORMULAS,
            "max_quantifier_depth": HARD_MAX_QUANTIFIER_DEPTH,
            "max_depth": HARD_MAX_DEPTH,
        }
        for key, value in defaults.items():
            conn.execute(
                "INSERT OR REPLACE INTO policy_caps (key, value) VALUES (?, ?)",
                (str(key), int(value)),
            )
        conn.commit()
    finally:
        conn.close()
    return out


def load_policy_db(path: Optional[str | Path] = None) -> FolPolicy:
    """Load policy caps from SQLite (if given) and clamp to hard ceilings."""
    if path is None:
        return FolPolicy().clamped()
    db = Path(path)
    if not db.is_file():
        return FolPolicy().clamped()
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT key, value FROM policy_caps").fetchall()
    except sqlite3.Error:
        rows = []
    finally:
        conn.close()
    caps = {str(k): int(v) for k, v in rows}
    return FolPolicy(
        max_solver_timeout_ms=int(
            caps.get("max_solver_timeout_ms", HARD_MAX_SOLVER_TIMEOUT_MS)
        ),
        max_formulas=int(caps.get("max_formulas", HARD_MAX_FORMULAS)),
        max_quantifier_depth=int(
            caps.get("max_quantifier_depth", HARD_MAX_QUANTIFIER_DEPTH)
        ),
        max_depth=int(caps.get("max_depth", HARD_MAX_DEPTH)),
    ).clamped()


# ---------------------------------------------------------------------------
# Canonical vocabulary and order-preserving AST helpers
# ---------------------------------------------------------------------------


def normalize_vocab(vocab: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a canonical ``{"predicates": [...], "constants": [...]}`` vocab."""
    predicates: Dict[str, int] = {}
    for item in vocab.get("predicates") or []:
        if isinstance(item, Mapping):
            name = str(item.get("name", "")).strip()
            if "arity" not in item:
                raise ValueError(f"predicate {name!r} missing arity")
            arity = int(item.get("arity"))
        else:
            name = str(item).strip()
            arity = 1
        if not name or not _PRED_NAME_RE.match(name):
            raise ValueError(f"invalid predicate name {name!r}")
        if arity < 0 or arity > MAX_ARITY:
            raise ValueError(f"predicate {name!r} arity {arity} out of range")
        if name in predicates and predicates[name] != arity:
            raise ValueError(f"predicate {name!r} has conflicting arities")
        predicates[name] = arity
    constants = sorted({str(c).strip() for c in (vocab.get("constants") or []) if str(c).strip()})
    for c in constants:
        if " " in c or not _PRED_NAME_RE.match(c):
            raise ValueError(f"invalid constant name {c!r}")
    return {
        "predicates": [
            {"name": name, "arity": int(arity)}
            for name, arity in sorted(predicates.items())
        ],
        "constants": constants,
    }


def predicate_arities(vocab: Mapping[str, Any]) -> Dict[str, int]:
    norm = normalize_vocab(vocab)
    return {p["name"]: int(p["arity"]) for p in norm["predicates"]}


def canonical_node(node: Any) -> Dict[str, Any]:
    """Re-key a node in explicit ``op``-first property order (no sorting)."""
    if not isinstance(node, Mapping):
        raise ValueError("AST node must be a mapping")
    op = str(node.get("op", ""))
    if op in ATOM_OPS:
        arity = int(op[4:])
        out: Dict[str, Any] = {"op": op, "pred": node.get("pred")}
        for key in _ATOM_ARG_KEYS[:arity]:
            out[key] = node.get(key)
        out["neg"] = bool(node.get("neg", False))
        return out
    if op == "atom":
        return {
            "op": "atom",
            "pred": node.get("pred"),
            "args": list(node.get("args") or []),
            "neg": bool(node.get("neg", False)),
        }
    if op == "not":
        return {"op": "not", "arg": canonical_node(node.get("arg"))}
    if op in BINARY_OPS:
        return {
            "op": op,
            "left": canonical_node(node.get("left")),
            "right": canonical_node(node.get("right")),
        }
    if op in QUANTIFIER_OPS:
        return {
            "op": op,
            "var": node.get("var"),
            "body": canonical_node(node.get("body")),
        }
    raise ValueError(f"unsupported op {op!r}")


def ast_to_json(node: Mapping[str, Any], *, indent: Optional[int] = None) -> str:
    """Serialize AST with ``sort_keys=False`` (``op`` always first)."""
    canon = canonical_node(node)
    if indent is None:
        return json.dumps(canon, sort_keys=False, separators=(",", ":"))
    return json.dumps(canon, sort_keys=False, indent=indent)


_LINEAR_PREC = {
    "iff": 1,
    "implies": 2,
    "or": 3,
    "xor": 3,
    "and": 4,
}
_LINEAR_SYMBOL = {
    "iff": "↔",
    "implies": "→",
    "or": "∨",
    "xor": "⊕",
    "and": "∧",
}
_LINEAR_QUANT = {"forall": "∀", "exists": "∃"}


def ast_to_linear_fol(node: Mapping[str, Any]) -> str:
    """Deterministically pretty-print an AST as compact symbolic FOL.

    This is a pure formatting helper for the Inverse Verifier prompt: it
    linearizes the decoded ``atom1``/``atom2`` JSON tree into a compact,
    unambiguous formula such as ``∀x (DrinksCoffee(x) → CaffeineDependent(x))``
    (roughly 20-35 tokens) instead of ~150 tokens of JSON punctuation.  It is
    deterministic, never evaluates model output, and supports legacy ``atom``.
    """
    canon = canonical_node(node)

    def render(n: Mapping[str, Any], parent_prec: int = 0) -> str:
        op = str(n.get("op", ""))
        if is_atom_op(op):
            pred, args, neg = atom_parts(n)
            args_s = ", ".join(str(a) for a in args)
            if pred == EQ_PRED and len(args) == 2:
                core = f"{args[0]} = {args[1]}"
                if neg:
                    core = f"¬({core})"
                if parent_prec >= 5:
                    return f"({core})"
                return core
            core = f"{pred}({args_s})"
            if neg:
                core = f"¬{core}"
            if parent_prec > 5:
                return f"({core})"
            return core
        if op == "not":
            inner = render(n.get("arg"), 5)
            return f"¬{inner}"
        if op in _LINEAR_PREC:
            prec = _LINEAR_PREC[op]
            left = render(n.get("left"), prec)
            right = render(n.get("right"), prec)
            core = f"{left} {_LINEAR_SYMBOL[op]} {right}"
            if prec < parent_prec:
                return f"({core})"
            return core
        if op in _LINEAR_QUANT:
            q = _LINEAR_QUANT[op]
            var = str(n.get("var", ""))
            body_node = n.get("body")
            body = render(body_node, 0)
            if isinstance(body_node, Mapping) and str(body_node.get("op")) in _LINEAR_PREC:
                body = f"({body})"
            core = f"{q}{var} {body}"
            if parent_prec > 0:
                return f"({core})"
            return core
        raise ValueError(f"unsupported op {op!r}")

    return render(canon)


def ast_depth(node: Mapping[str, Any]) -> int:
    if not isinstance(node, Mapping):
        return 0
    op = node.get("op")
    if is_atom_op(op):
        return 1
    if op == "not":
        return 1 + ast_depth(node.get("arg"))
    if op in BINARY_OPS:
        return 1 + max(ast_depth(node.get("left")), ast_depth(node.get("right")))
    if op in QUANTIFIER_OPS:
        return 1 + ast_depth(node.get("body"))
    return 0


def ast_max_quantifier_depth(node: Mapping[str, Any], depth: int = 0) -> int:
    if not isinstance(node, Mapping):
        return depth
    op = node.get("op")
    if op in QUANTIFIER_OPS:
        return ast_max_quantifier_depth(node.get("body"), depth + 1)
    if op == "not":
        return ast_max_quantifier_depth(node.get("arg"), depth)
    if op in BINARY_OPS:
        return max(
            ast_max_quantifier_depth(node.get("left"), depth),
            ast_max_quantifier_depth(node.get("right"), depth),
        )
    return depth


# ---------------------------------------------------------------------------
# Dynamic order-preserving JSON schema (onb.schema.v2)
# ---------------------------------------------------------------------------


def build_fol_ast_schema(
    vocab: Mapping[str, Any],
    *,
    max_depth: int = HARD_MAX_DEPTH,
    max_quantifier_depth: int = HARD_MAX_QUANTIFIER_DEPTH,
    predicates: Optional[Sequence[str]] = None,
    constants: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build arity-split, quantifier-scoped ``onb.schema.v2`` schema.

    * Atoms are split strictly by arity (``atom1`` / ``atom2`` / ...), with a
      predicate enum containing only the story predicates of that exact arity.
    * Each atom's term enum contains the story constants plus only the
      variables bound by enclosing ``forall``/``exists`` quantifiers.  At the
      root no variables are allowed.
    * Quantifiers bind canonical names by nesting depth (``x`` then ``y`` then
      ``z``) and recursion is bounded by ``max_depth`` and
      ``max_quantifier_depth``.
    * Every object property order is explicit and ``op`` is always first
      (``sort_keys=False``; never alphabetically sorted).
    """
    if predicates is None or constants is None:
        norm = normalize_vocab(vocab)
    else:
        norm = normalize_vocab(
            {
                "predicates": [
                    {"name": str(p), "arity": 1} for p in predicates
                ],
                "constants": [str(c) for c in constants],
            }
        )
    const_names = list(norm["constants"])
    preds_by_arity: Dict[int, List[str]] = {}
    for p in norm["predicates"]:
        arity = int(p["arity"])
        if 1 <= arity <= len(_ATOM_ARG_KEYS):
            preds_by_arity.setdefault(arity, []).append(str(p["name"]))
    for arity in preds_by_arity:
        preds_by_arity[arity] = sorted(set(preds_by_arity[arity]))
    arities = sorted(preds_by_arity)

    max_d = max(0, min(int(max_depth), HARD_MAX_DEPTH))
    max_q = max(0, min(int(max_quantifier_depth), HARD_MAX_QUANTIFIER_DEPTH))

    defs: Dict[str, Any] = {}
    atom_memo: Dict[Tuple[int, int], Dict[str, Any]] = {}
    node_memo: Dict[Tuple[int, int], Optional[Dict[str, Any]]] = {}

    def term_enum_for(qd: int) -> List[str]:
        return sorted(set(const_names) | set(VARS[:qd]))

    def atom_ref(arity: int, qd: int) -> Optional[Dict[str, Any]]:
        term_enum = term_enum_for(qd)
        if not term_enum:
            return None
        memo_key = (arity, qd)
        if memo_key not in atom_memo:
            name = f"atom{arity}_q{qd}"
            keys = ["op", "pred", *list(_ATOM_ARG_KEYS[:arity]), "neg"]
            props: Dict[str, Any] = {
                "op": {"const": f"atom{arity}"},
                "pred": {"type": "string", "enum": list(preds_by_arity[arity])},
            }
            for key in _ATOM_ARG_KEYS[:arity]:
                props[key] = {"type": "string", "enum": list(term_enum)}
            props["neg"] = {"type": "boolean"}
            defs[name] = {
                "type": "object",
                "additionalProperties": False,
                "required": keys,
                "properties": props,
            }
            atom_memo[memo_key] = {"$ref": f"#/$defs/{name}"}
        return atom_memo[memo_key]

    def node_ref(r: int, qd: int) -> Optional[Dict[str, Any]]:
        memo_key = (r, qd)
        if memo_key in node_memo:
            return node_memo[memo_key]
        key = f"node_r{r}_q{qd}"
        variants: List[Dict[str, Any]] = []
        for arity in arities:
            aref = atom_ref(arity, qd)
            if aref is not None:
                variants.append(aref)
        if r >= 1:
            child = node_ref(r - 1, qd)
            if child is not None:
                variants.append(
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["op", "arg"],
                        "properties": {
                            "op": {"const": "not"},
                            "arg": copy.deepcopy(child),
                        },
                    }
                )
                variants.append(
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["op", "left", "right"],
                        "properties": {
                            "op": {"type": "string", "enum": list(BINARY_OPS)},
                            "left": copy.deepcopy(child),
                            "right": copy.deepcopy(child),
                        },
                    }
                )
            if qd < max_q and qd < len(VARS):
                qchild = node_ref(r - 1, qd + 1)
                if qchild is not None:
                    variants.append(
                        {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["op", "var", "body"],
                            "properties": {
                                "op": {
                                    "type": "string",
                                    "enum": list(QUANTIFIER_OPS),
                                },
                                "var": {"const": str(VARS[qd])},
                                "body": copy.deepcopy(qchild),
                            },
                        }
                    )
        if not variants:
            node_memo[memo_key] = None
            return None
        defs[key] = {"anyOf": variants}
        ref = {"$ref": f"#/$defs/{key}"}
        node_memo[memo_key] = ref
        return ref

    root_ref = node_ref(max_d, 0)
    if root_ref is None:
        raise ValueError(
            "vocabulary cannot form any schema-valid formula within depth/scope caps"
        )
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "onb.fol_ast.v2.scoped",
        "description": (
            "Arity-split quantifier-scoped First-Order Logic AST "
            f"(op first, max depth {max_d}, max quantifiers {max_q})."
        ),
        "anyOf": [root_ref],
        "$defs": defs,
    }

def schema_property_order(schema: Mapping[str, Any]) -> Dict[str, List[str]]:
    """Return property-key order for every object schema (for order tests)."""
    out: Dict[str, List[str]] = {}

    def walk(node: Any, path: str) -> None:
        if isinstance(node, Mapping):
            props = node.get("properties")
            if isinstance(props, Mapping):
                out[path] = [str(k) for k in props.keys()]
            for key, value in node.items():
                walk(value, f"{path}.{key}")
        elif isinstance(node, (list, tuple)):
            for i, value in enumerate(node):
                walk(value, f"{path}[{i}]")

    walk(schema, "$")
    return out


# ---------------------------------------------------------------------------
# Post-decode sanity gate
# ---------------------------------------------------------------------------


def sanity_gate(
    node: Any,
    vocab: Mapping[str, Any],
    *,
    policy: Optional[FolPolicy] = None,
    _depth: int = 0,
    _bound: Sequence[str] = (),
    _qdepth: int = 0,
    _errors: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Validate AST shape, variables, exact arity and vocabulary membership."""
    pol = (policy or FolPolicy()).clamped()
    errors = _errors if _errors is not None else []
    try:
        preds = predicate_arities(vocab)
        constants = set(normalize_vocab(vocab)["constants"])
    except Exception as exc:
        return {
            "ok": False,
            "errors": [{"code": "invalid_vocab", "message": str(exc)}],
            "depth": 0,
            "max_quantifier_depth": 0,
        }

    if _depth > pol.max_depth:
        errors.append(
            {
                "code": "depth_exceeded",
                "message": f"depth {_depth} > max_depth {pol.max_depth}",
            }
        )
        return {"ok": False, "errors": errors, "depth": _depth, "max_quantifier_depth": _qdepth}
    if not isinstance(node, Mapping):
        errors.append({"code": "not_object", "message": "AST node must be an object"})
        return {"ok": False, "errors": errors, "depth": _depth, "max_quantifier_depth": _qdepth}
    op = node.get("op")
    if op not in NODE_OPS:
        errors.append({"code": "unsupported_op", "message": f"unsupported op {op!r}"})
        return {"ok": False, "errors": errors, "depth": _depth, "max_quantifier_depth": _qdepth}

    if is_atom_op(op):
        if op == "atom":
            expected_keys = {"op", "pred", "args", "neg"}
        else:
            arity_op = int(str(op)[4:])
            expected_keys = {
                "op",
                "pred",
                *list(_ATOM_ARG_KEYS[:arity_op]),
                "neg",
            }
    elif op in ("not",):
        expected_keys = {"op", "arg"}
    elif op in QUANTIFIER_OPS:
        expected_keys = {"op", "var", "body"}
    else:
        expected_keys = {"op", "left", "right"}
    extra = set(node.keys()) - expected_keys
    missing = expected_keys - set(node.keys())
    if extra:
        errors.append({"code": "unknown_keys", "message": f"extra keys {sorted(extra)}"})
    if missing:
        errors.append({"code": "missing_keys", "message": f"missing keys {sorted(missing)}"})
    if errors and (extra or missing):
        # Continue only if structurally usable; otherwise stop.
        if is_atom_op(op) and missing:
            return {"ok": False, "errors": errors, "depth": _depth, "max_quantifier_depth": _qdepth}
        if not is_atom_op(op) and (missing & {"left", "right", "arg", "body"}):
            return {"ok": False, "errors": errors, "depth": _depth, "max_quantifier_depth": _qdepth}

    if is_atom_op(op):
        pred = node.get("pred")
        if not isinstance(pred, str) or (pred != EQ_PRED and pred not in preds):
            errors.append(
                {"code": "unknown_predicate", "message": f"predicate {pred!r} not in vocab"}
            )
            return {"ok": False, "errors": errors, "depth": _depth, "max_quantifier_depth": _qdepth}
        neg = node.get("neg")
        if not isinstance(neg, bool):
            errors.append({"code": "invalid_neg", "message": "atom.neg must be bool"})
        if op == "atom":
            args = node.get("args")
            if not isinstance(args, list):
                errors.append({"code": "invalid_args", "message": "atom.args must be a list"})
                return {"ok": False, "errors": errors, "depth": _depth, "max_quantifier_depth": _qdepth}
            arity = 2 if pred == EQ_PRED else int(preds[pred])
            got_arity = len(args)
        else:
            arity_op = int(str(op)[4:])
            args = [node.get(k) for k in _ATOM_ARG_KEYS[:arity_op]]
            arity = 2 if pred == EQ_PRED else int(preds[pred])
            got_arity = arity_op
        if got_arity != arity:
            errors.append(
                {
                    "code": "arity_mismatch",
                    "message": f"{pred}: got {got_arity} args, expected {arity}",
                    "details": {"pred": pred, "got": got_arity, "expected": arity},
                }
            )
        for i, arg in enumerate(args):
            if not isinstance(arg, str):
                errors.append(
                    {"code": "invalid_arg", "message": f"arg[{i}] must be string"}
                )
            elif arg in VARS:
                if arg not in _bound:
                    errors.append(
                        {
                            "code": "unbound_variable",
                            "message": f"variable {arg!r} not quantified",
                            "details": {"arg": arg, "index": i},
                        }
                    )
            elif arg not in constants:
                errors.append(
                    {
                        "code": "out_of_vocab",
                        "message": f"symbol {arg!r} not in vocab",
                        "details": {"arg": arg, "index": i},
                    }
                )
        return {
            "ok": not errors,
            "errors": errors,
            "depth": _depth + 1,
            "max_quantifier_depth": _qdepth,
        }

    if op == "not":
        sub = sanity_gate(
            node.get("arg"),
            vocab,
            policy=pol,
            _depth=_depth + 1,
            _bound=_bound,
            _qdepth=_qdepth,
            _errors=errors,
        )
        return sub

    if op in BINARY_OPS:
        left = sanity_gate(
            node.get("left"),
            vocab,
            policy=pol,
            _depth=_depth + 1,
            _bound=_bound,
            _qdepth=_qdepth,
            _errors=errors,
        )
        right = sanity_gate(
            node.get("right"),
            vocab,
            policy=pol,
            _depth=_depth + 1,
            _bound=_bound,
            _qdepth=_qdepth,
            _errors=errors,
        )
        return {
            "ok": not errors,
            "errors": errors,
            "depth": max(left.get("depth", 0), right.get("depth", 0)),
            "max_quantifier_depth": max(
                left.get("max_quantifier_depth", 0),
                right.get("max_quantifier_depth", 0),
            ),
        }

    # quantifier
    var = node.get("var")
    if var not in VARS:
        errors.append(
            {"code": "invalid_var", "message": f"quantifier var {var!r} not in {VARS}"}
        )
        return {"ok": False, "errors": errors, "depth": _depth, "max_quantifier_depth": _qdepth}
    if var in _bound:
        errors.append(
            {"code": "shadowed_variable", "message": f"variable {var!r} is already bound"}
        )
    qdepth = _qdepth + 1
    if qdepth > pol.max_quantifier_depth:
        errors.append(
            {
                "code": "quantifier_depth_exceeded",
                "message": f"quantifier depth {qdepth} > {pol.max_quantifier_depth}",
            }
        )
    sub = sanity_gate(
        node.get("body"),
        vocab,
        policy=pol,
        _depth=_depth + 1,
        _bound=tuple(_bound) + (str(var),),
        _qdepth=qdepth,
        _errors=errors,
    )
    return {
        "ok": not errors,
        "errors": errors,
        "depth": sub.get("depth", _depth + 1),
        "max_quantifier_depth": max(qdepth, sub.get("max_quantifier_depth", 0)),
    }


# ---------------------------------------------------------------------------
# Z3 compilation and exact 3-way entailment
# ---------------------------------------------------------------------------


def _z3_build(
    node: Mapping[str, Any],
    *,
    pred_fns: Mapping[str, Any],
    const_exprs: Mapping[str, Any],
    var_exprs: Dict[str, Any],
    z3_mod: Any,
) -> Any:
    op = node.get("op")
    if is_atom_op(op):
        pred, raw_args, neg = atom_parts(node)
        args = []
        for a in raw_args:
            key = str(a)
            if key in var_exprs and key != "__sort__":
                args.append(var_exprs[key])
            else:
                args.append(const_exprs[key])
        if pred == EQ_PRED:
            if len(args) != 2:
                raise ValueError("Eq requires arity 2")
            expr = args[0] == args[1]
        else:
            expr = pred_fns[pred](*args)
        if neg:
            expr = z3_mod.Not(expr)
        return expr
    if op == "not":
        return z3_mod.Not(
            _z3_build(
                node["arg"],
                pred_fns=pred_fns,
                const_exprs=const_exprs,
                var_exprs=var_exprs,
                z3_mod=z3_mod,
            )
        )
    if op == "and":
        return z3_mod.And(
            _z3_build(node["left"], pred_fns=pred_fns, const_exprs=const_exprs, var_exprs=var_exprs, z3_mod=z3_mod),
            _z3_build(node["right"], pred_fns=pred_fns, const_exprs=const_exprs, var_exprs=var_exprs, z3_mod=z3_mod),
        )
    if op == "or":
        return z3_mod.Or(
            _z3_build(node["left"], pred_fns=pred_fns, const_exprs=const_exprs, var_exprs=var_exprs, z3_mod=z3_mod),
            _z3_build(node["right"], pred_fns=pred_fns, const_exprs=const_exprs, var_exprs=var_exprs, z3_mod=z3_mod),
        )
    if op == "xor":
        return z3_mod.Xor(
            _z3_build(node["left"], pred_fns=pred_fns, const_exprs=const_exprs, var_exprs=var_exprs, z3_mod=z3_mod),
            _z3_build(node["right"], pred_fns=pred_fns, const_exprs=const_exprs, var_exprs=var_exprs, z3_mod=z3_mod),
        )
    if op == "implies":
        return z3_mod.Implies(
            _z3_build(node["left"], pred_fns=pred_fns, const_exprs=const_exprs, var_exprs=var_exprs, z3_mod=z3_mod),
            _z3_build(node["right"], pred_fns=pred_fns, const_exprs=const_exprs, var_exprs=var_exprs, z3_mod=z3_mod),
        )
    if op == "iff":
        return _z3_build(node["left"], pred_fns=pred_fns, const_exprs=const_exprs, var_exprs=var_exprs, z3_mod=z3_mod) == _z3_build(
            node["right"], pred_fns=pred_fns, const_exprs=const_exprs, var_exprs=var_exprs, z3_mod=z3_mod
        )
    if op in QUANTIFIER_OPS:
        var = str(node["var"])
        if var in var_exprs:
            raise ValueError(f"variable {var!r} shadowed")
        entity = z3_mod.Const(f"e_{var}", var_exprs["__sort__"])
        inner_vars = dict(var_exprs)
        inner_vars[var] = entity
        body = _z3_build(
            node["body"],
            pred_fns=pred_fns,
            const_exprs=const_exprs,
            var_exprs=inner_vars,
            z3_mod=z3_mod,
        )
        if op == "forall":
            return z3_mod.ForAll([entity], body)
        return z3_mod.Exists([entity], body)
    raise ValueError(f"unsupported op {op!r}")


def solve_fol(
    premises: Sequence[Mapping[str, Any]],
    conclusion: Mapping[str, Any],
    vocab: Mapping[str, Any],
    *,
    policy: Optional[FolPolicy] = None,
    policy_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Run exact 3-way entailment over Z3 with hard SQLite policy caps."""
    t0 = time.time()
    pol = policy.clamped() if policy is not None else load_policy_db(policy_path)
    base: Dict[str, Any] = {
        "schema": RESULT_SCHEMA,
        "policy": pol.to_dict(),
        "formula_count": len(list(premises)),
        "label": None,
        "unsat_core_ids": [],
        "consistency_status": None,
        "entailment_status": None,
        "contradiction_status": None,
    }
    premises = list(premises)
    if len(premises) > pol.max_formulas:
        base.update(
            {
                "status": STATUS_SANITY_REJECTED,
                "errors": [
                    {
                        "code": "max_formulas_exceeded",
                        "message": f"{len(premises)} premises > max_formulas {pol.max_formulas}",
                    }
                ],
                "solve_ms": round((time.time() - t0) * 1000.0, 3),
            }
        )
        return base
    if not premises:
        base.update(
            {
                "status": STATUS_SANITY_REJECTED,
                "errors": [{"code": "no_premises", "message": "premises must be non-empty"}],
                "solve_ms": round((time.time() - t0) * 1000.0, 3),
            }
        )
        return base

    gate_errors: List[Dict[str, Any]] = []
    for i, node in enumerate(premises):
        gate = sanity_gate(node, vocab, policy=pol)
        if not gate["ok"]:
            gate_errors.extend(
                {"formula": "premise", "id": i + 1, **e} for e in gate["errors"]
            )
    cgate = sanity_gate(conclusion, vocab, policy=pol)
    if not cgate["ok"]:
        gate_errors.extend(
            {"formula": "conclusion", "id": "C", **e} for e in cgate["errors"]
        )
    max_q = max(
        [ast_max_quantifier_depth(n) for n in premises]
        + [ast_max_quantifier_depth(conclusion), 0]
    )
    base["max_quantifier_depth"] = int(max_q)
    base["max_ast_depth"] = int(
        max([ast_depth(n) for n in premises] + [ast_depth(conclusion), 0])
    )
    if max_q > pol.max_quantifier_depth:
        gate_errors.append(
            {
                "code": "quantifier_depth_exceeded",
                "message": f"max quantifier depth {max_q} > {pol.max_quantifier_depth}",
            }
        )
    if gate_errors:
        base.update(
            {
                "status": STATUS_SANITY_REJECTED,
                "errors": gate_errors,
                "solve_ms": round((time.time() - t0) * 1000.0, 3),
            }
        )
        return base

    import z3 as z3_mod

    norm = normalize_vocab(vocab)
    Entity = z3_mod.DeclareSort("Entity")
    pred_fns: Dict[str, Any] = {}
    for p in norm["predicates"]:
        name = str(p["name"])
        arity = int(p["arity"])
        if name == EQ_PRED:
            continue
        pred_fns[name] = z3_mod.Function(
            f"p_{len(pred_fns)}_{name}", *([Entity] * arity), z3_mod.BoolSort()
        )
    const_exprs = {
        str(c): z3_mod.Const(f"c_{i}", Entity)
        for i, c in enumerate(norm["constants"])
    }
    var_exprs: Dict[str, Any] = {"__sort__": Entity}

    try:
        prem_exprs = [
            _z3_build(
                canonical_node(n),
                pred_fns=pred_fns,
                const_exprs=const_exprs,
                var_exprs=var_exprs,
                z3_mod=z3_mod,
            )
            for n in premises
        ]
        conc_expr = _z3_build(
            canonical_node(conclusion),
            pred_fns=pred_fns,
            const_exprs=const_exprs,
            var_exprs=var_exprs,
            z3_mod=z3_mod,
        )
    except Exception as exc:
        base.update(
            {
                "status": STATUS_SANITY_REJECTED,
                "errors": [{"code": "compile_error", "message": str(exc)}],
                "solve_ms": round((time.time() - t0) * 1000.0, 3),
            }
        )
        return base

    timeout = int(pol.max_solver_timeout_ms)

    def _new_solver() -> Any:
        s = z3_mod.Solver()
        s.set("timeout", timeout)
        return s

    # 1) Consistency check check(P) with tracked assertions for unsat core.
    solver = _new_solver()
    trackers = []
    for i, expr in enumerate(prem_exprs):
        tag = z3_mod.Bool(f"premise_{i + 1}")
        solver.assert_and_track(expr, tag)
        trackers.append((i + 1, tag))
    r_cons = solver.check()
    cons_status = str(r_cons)
    base["consistency_status"] = cons_status
    if r_cons == z3_mod.unsat:
        core_names = {str(x) for x in (solver.unsat_core() or [])}
        core_ids = [
            int(str(tag).split("_")[1])
            for idx, tag in trackers
            if str(tag) in core_names
        ]
        base.update(
            {
                "status": STATUS_INCONSISTENT_PREMISES,
                "label": None,
                "unsat_core_ids": sorted(core_ids),
                "solve_ms": round((time.time() - t0) * 1000.0, 3),
            }
        )
        return base
    if r_cons == z3_mod.unknown:
        base.update(
            {
                "status": STATUS_SOLVER_UNKNOWN,
                "label": None,
                "reason": f"consistency_unknown: {solver.reason_unknown()}",
                "solve_ms": round((time.time() - t0) * 1000.0, 3),
            }
        )
        return base

    # 2) Entailment check: P ∧ ¬C.
    s_ent = _new_solver()
    for expr in prem_exprs:
        s_ent.add(expr)
    s_ent.add(z3_mod.Not(conc_expr))
    r_ent = s_ent.check()
    base["entailment_status"] = str(r_ent)
    if r_ent == z3_mod.unknown:
        base.update(
            {
                "status": STATUS_SOLVER_UNKNOWN,
                "label": None,
                "reason": f"entailment_unknown: {s_ent.reason_unknown()}",
                "solve_ms": round((time.time() - t0) * 1000.0, 3),
            }
        )
        return base
    if r_ent == z3_mod.unsat:
        base.update(
            {
                "status": STATUS_CONSISTENT,
                "label": "True",
                "reason": "P_entails_C",
                "solve_ms": round((time.time() - t0) * 1000.0, 3),
            }
        )
        return base

    # 3) Contradiction check: P ∧ C.
    s_con = _new_solver()
    for expr in prem_exprs:
        s_con.add(expr)
    s_con.add(conc_expr)
    r_con = s_con.check()
    base["contradiction_status"] = str(r_con)
    if r_con == z3_mod.unknown:
        base.update(
            {
                "status": STATUS_SOLVER_UNKNOWN,
                "label": None,
                "reason": f"contradiction_unknown: {s_con.reason_unknown()}",
                "solve_ms": round((time.time() - t0) * 1000.0, 3),
            }
        )
        return base
    if r_con == z3_mod.unsat:
        base.update(
            {
                "status": STATUS_CONSISTENT,
                "label": "False",
                "reason": "P_contradicts_C",
                "solve_ms": round((time.time() - t0) * 1000.0, 3),
            }
        )
        return base
    base.update(
        {
            "status": STATUS_CONSISTENT,
            "label": "Uncertain",
            "reason": "P_neither_entails_nor_contradicts_C",
            "solve_ms": round((time.time() - t0) * 1000.0, 3),
        }
    )
    return base


class FolZ3Tool(SymbolicTool):
    """``onb.tool.v1`` adapter around :func:`solve_fol`."""

    name = "folio_z3_entailment"

    def __init__(self, *, policy_path: Optional[str | Path] = None) -> None:
        self.policy_path = policy_path

    def invoke(
        self,
        payload: Any,
        *,
        context: Optional[Mapping[str, Any]] = None,
    ) -> ToolOutcome:
        if not isinstance(payload, Mapping):
            raise TypeError("payload must be a mapping")
        premises = list(payload.get("premises") or [])
        conclusion = payload.get("conclusion")
        vocab = payload.get("vocab") or {}
        result = solve_fol(
            premises,
            conclusion,
            vocab,
            policy_path=payload.get("policy_path", self.policy_path),
        )
        blame = tuple(str(i) for i in (result.get("unsat_core_ids") or []))
        return ToolOutcome(
            status=str(result.get("status")),
            blame_ids=blame,
            facts_json=result,
            diagnostics={
                "policy": result.get("policy"),
                "label": result.get("label"),
            },
        )


# ---------------------------------------------------------------------------
# Deterministic FOLIO gold-annotation parser (training labels only)
# ---------------------------------------------------------------------------


class FolParseError(ValueError):
    def __init__(self, code: str, message: str, pos: int = 0) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.pos = int(pos)


_SYM_MAP = {
    "∀": "FORALL",
    "∃": "EXISTS",
    "¬": "NOT",
    "~": "NOT",
    "∧": "AND",
    "&": "AND",
    "∨": "OR",
    "|": "OR",
    "⊕": "XOR",
    "→": "IMPLIES",
    "↔": "IFF",
    "⟷": "IFF",
    "=": "EQ",
    "≠": "NEQ",
    "(": "LPAREN",
    ")": "RPAREN",
    ",": "COMMA",
}
_VAR_NAMES = {"x", "y", "z", "w", "t", "u", "v"}
_OP_CHARS = set(_SYM_MAP.keys())


def _tokenize(text: str) -> List[Tuple[str, str, int]]:
    tokens: List[Tuple[str, str, int]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "-" and i + 1 < n and text[i + 1] == ">":
            tokens.append(("IMPLIES", "->", i))
            i += 2
            continue
        if ch == "<" and text[i : i + 3] == "<->":
            tokens.append(("IFF", "<->", i))
            i += 3
            continue
        if ch == "=" and i + 1 < n and text[i + 1] == ">":
            tokens.append(("IMPLIES", "=>", i))
            i += 2
            continue
        if ch == "<" and text[i : i + 3] == "<=>":
            tokens.append(("IFF", "<=>", i))
            i += 3
            continue
        if ch in _SYM_MAP:
            if ch == "~" and i + 1 < n and text[i + 1].isdigit():
                # numeric range like ~1990; treat as identifier text for error
                start = i
                i += 1
                while i < n and not text[i].isspace() and text[i] not in _OP_CHARS:
                    i += 1
                tokens.append(("ID", text[start:i], start))
                continue
            tokens.append((_SYM_MAP[ch], ch, i))
            i += 1
            continue
        if ch in {":", ">"}:
            raise FolParseError("unexpected_char", f"unsupported character {ch!r}", i)
        start = i
        while i < n and not text[i].isspace() and text[i] not in _OP_CHARS:
            # '->' terminates an identifier only if '-' followed by '>'
            if text[i] == "-" and i + 1 < n and text[i + 1] == ">":
                break
            i += 1
        ident = text[start:i]
        if not ident:
            raise FolParseError("unexpected_char", f"unexpected character {ch!r}", start)
        tokens.append(("ID", ident, start))
    return tokens


class _Parser:
    def __init__(self, tokens: Sequence[Tuple[str, str, int]], pos: int = 0) -> None:
        self.tokens = list(tokens) + [("EOF", "", -1)]
        self.pos = pos
        self.bound: List[Tuple[str, str]] = []  # (source_name, canonical_var)
        self.used_canonical: List[str] = []

    def peek(self) -> Tuple[str, str, int]:
        return self.tokens[self.pos]

    def take(self, kind: Optional[str] = None) -> Tuple[str, str, int]:
        tok = self.peek()
        if kind is not None and tok[0] != kind:
            raise FolParseError(
                "syntax_error",
                f"expected {kind} but found {tok[0]} {tok[1]!r}",
                tok[2],
            )
        self.pos += 1
        return tok

    def parse(self) -> Dict[str, Any]:
        node = self.parse_formula()
        if self.peek()[0] != "EOF":
            tok = self.peek()
            raise FolParseError(
                "trailing_tokens",
                f"trailing token {tok[0]} {tok[1]!r}",
                tok[2],
            )
        return node

    def parse_formula(self) -> Dict[str, Any]:
        return self.parse_iff()

    def parse_iff(self) -> Dict[str, Any]:
        left = self.parse_implies()
        while self.peek()[0] == "IFF":
            self.take()
            right = self.parse_implies()
            left = canonical_node({"op": "iff", "left": left, "right": right})
        return left

    def parse_implies(self) -> Dict[str, Any]:
        left = self.parse_or()
        if self.peek()[0] == "IMPLIES":
            self.take()
            right = self.parse_implies()  # right-associative
            return canonical_node({"op": "implies", "left": left, "right": right})
        return left

    @staticmethod
    def _balanced(op: str, items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if len(items) == 1:
            return items[0]
        mid = len(items) // 2
        return canonical_node(
            {
                "op": op,
                "left": _Parser._balanced(op, items[:mid]),
                "right": _Parser._balanced(op, items[mid:]),
            }
        )

    def parse_or(self) -> Dict[str, Any]:
        # Balance runs of the same associative operator (or / xor).  A mixture
        # is combined left-to-right because it has no single associative op.
        operands: List[Dict[str, Any]] = [self.parse_and()]
        kinds: List[str] = []
        while self.peek()[0] in ("OR", "XOR"):
            kinds.append(self.take()[0])
            operands.append(self.parse_and())
        if not kinds:
            return operands[0]
        groups: List[Tuple[str, List[Dict[str, Any]]]] = []
        idx = 0
        while idx < len(kinds):
            kind = kinds[idx]
            items = [operands[idx]]
            while idx < len(kinds) and kinds[idx] == kind:
                items.append(operands[idx + 1])
                idx += 1
            groups.append((kind, items))
        first_kind, first_items = groups[0]
        left = self._balanced("or" if first_kind == "OR" else "xor", first_items)
        for kind, items in groups[1:]:
            op = "or" if kind == "OR" else "xor"
            left = canonical_node(
                {
                    "op": op,
                    "left": left,
                    "right": self._balanced(op, items),
                }
            )
        return left

    def parse_and(self) -> Dict[str, Any]:
        items = [self.parse_unary()]
        while self.peek()[0] == "AND":
            self.take()
            items.append(self.parse_unary())
        return self._balanced("and", items)

    def parse_unary(self) -> Dict[str, Any]:
        kind, val, pos = self.peek()
        if kind == "NOT":
            self.take()
            arg = self.parse_unary()
            return canonical_node({"op": "not", "arg": arg})
        if kind in ("FORALL", "EXISTS"):
            self.take()
            name_tok = self.take("ID")
            src = name_tok[1]
            if src not in _VAR_NAMES:
                raise FolParseError(
                    "invalid_binder", f"binder {src!r} is not a variable", name_tok[2]
                )
            if any(src == b for b, _ in self.bound):
                raise FolParseError(
                    "shadowed_binder", f"binder {src!r} shadows outer binder", name_tok[2]
                )
            if len(self.bound) >= len(VARS):
                raise FolParseError(
                    "too_many_binders",
                    f"more than {len(VARS)} nested binders",
                    name_tok[2],
                )
            canonical = VARS[len(self.bound)]
            self.bound.append((src, canonical))
            try:
                body = self.parse_unary()
            finally:
                self.bound.pop()
            op = "forall" if kind == "FORALL" else "exists"
            return canonical_node({"op": op, "var": canonical, "body": body})
        return self.parse_primary()

    def _resolve_arg(self, name: str, pos: int) -> str:
        for src, canonical in reversed(self.bound):
            if name == src:
                return canonical
        if name in _VAR_NAMES:
            raise FolParseError(
                "free_variable",
                f"free/unbound variable {name!r}",
                pos,
            )
        if not name or " " in name:
            raise FolParseError("invalid_constant", f"invalid arg {name!r}", pos)
        return name

    def parse_primary(self) -> Dict[str, Any]:
        kind, val, pos = self.peek()
        if kind == "LPAREN":
            self.take()
            inner = self.parse_formula()
            self.take("RPAREN")
            return inner
        if kind != "ID":
            raise FolParseError(
                "expected_atom", f"expected identifier/atom, found {kind} {val!r}", pos
            )
        name = self.take()[1]
        # Equals infix: x = y / x ≠ y
        if self.peek()[0] in ("EQ", "NEQ"):
            op_tok = self.take()[0]
            rhs_tok = self.take("ID")
            left = self._resolve_arg(name, pos)
            right = self._resolve_arg(rhs_tok[1], rhs_tok[2])
            eq = canonical_node(
                {
                    "op": atom_op_for_arity(2),
                    "pred": EQ_PRED,
                    "a": left,
                    "b": right,
                    "neg": False,
                }
            )
            if op_tok == "NEQ":
                return canonical_node({"op": "not", "arg": eq})
            return eq
        if self.peek()[0] == "LPAREN":
            self.take()
            args: List[str] = []
            if self.peek()[0] != "RPAREN":
                while True:
                    arg_tok = self.take("ID")
                    if arg_tok[1] in ("x", "y", "z", "w", "t", "u", "v"):
                        # Could be variable or constant named like var; resolve.
                        pass
                    args.append(self._resolve_arg(arg_tok[1], arg_tok[2]))
                    if self.peek()[0] == "COMMA":
                        self.take()
                        continue
                    break
            self.take("RPAREN")
            if not args:
                return canonical_node(
                    {"op": "atom", "pred": name, "args": [], "neg": False}
                )
            return canonical_node(
                {
                    "op": atom_op_for_arity(len(args)),
                    "pred": name,
                    **{
                        key: arg
                        for key, arg in zip(_ATOM_ARG_KEYS, args)
                    },
                    "neg": False,
                }
            )
        raise FolParseError(
            "expected_parenthesis",
            f"predicate {name!r} missing argument list",
            pos,
        )


def parse_fol_formula(text: str) -> Dict[str, Any]:
    """Parse one FOLIO gold FOL line into the canonical JSON AST."""
    raw = str(text or "").strip()
    if not raw:
        raise FolParseError("empty", "empty FOL formula")
    tokens = _tokenize(raw)
    if not tokens:
        raise FolParseError("empty", "no tokens in FOL formula")
    return _Parser(tokens).parse()


def _collect_symbols(
    node: Mapping[str, Any],
    predicates: Dict[str, int],
    constants: set,
    bound: Sequence[str] = (),
) -> None:
    op = node.get("op")
    if is_atom_op(op):
        pred, raw_args, _neg = atom_parts(node)
        pred = str(pred)
        args = [str(a) for a in raw_args]
        arity = len(args)
        if pred == EQ_PRED:
            if arity != 2:
                raise FolParseError("arity_conflict", "Eq requires arity 2")
            predicates[EQ_PRED] = 2
        else:
            if pred in predicates and predicates[pred] != arity:
                raise FolParseError(
                    "arity_conflict",
                    f"predicate {pred!r} used with {predicates[pred]} and {arity} args",
                )
            predicates[pred] = arity
        for a in args:
            if a not in bound and a not in VARS:
                constants.add(a)
        return
    if op == "not":
        _collect_symbols(node["arg"], predicates, constants, bound)
        return
    if op in BINARY_OPS:
        _collect_symbols(node["left"], predicates, constants, bound)
        _collect_symbols(node["right"], predicates, constants, bound)
        return
    if op in QUANTIFIER_OPS:
        _collect_symbols(node["body"], predicates, constants, bound + (str(node["var"]),))
        return


def parse_fol_row(
    row: Mapping[str, Any],
    *,
    parse_conclusion: bool = True,
) -> Dict[str, Any]:
    """Parse a FOLIO row's gold FOL strings + build row vocabulary.

    Returns ``{"ok", "errors", "premises", "conclusion", "vocab", ...}``.
    """
    errors: List[Dict[str, Any]] = []
    premise_lines = [
        line.strip()
        for line in str(row.get("premises-FOL", "")).splitlines()
        if line.strip()
    ]
    nl_premises = [
        line.strip()
        for line in str(row.get("premises", "")).splitlines()
        if line.strip()
    ]
    if len(premise_lines) != len(nl_premises):
        errors.append(
            {
                "code": "premise_line_count_mismatch",
                "message": f"{len(premise_lines)} FOL lines vs {len(nl_premises)} NL lines",
            }
        )
    premises: List[Dict[str, Any]] = []
    for idx, line in enumerate(premise_lines):
        try:
            premises.append(parse_fol_formula(line))
        except FolParseError as exc:
            errors.append(
                {
                    "code": exc.code,
                    "message": exc.message,
                    "line": idx + 1,
                    "kind": "premise",
                }
            )
    conclusion: Optional[Dict[str, Any]] = None
    if parse_conclusion:
        ctext = str(row.get("conclusion-FOL", "")).strip()
        clines = [x.strip() for x in ctext.splitlines() if x.strip()]
        if len(clines) != 1:
            errors.append(
                {
                    "code": "conclusion_line_count",
                    "message": f"conclusion-FOL has {len(clines)} lines",
                }
            )
        if clines:
            try:
                conclusion = parse_fol_formula(clines[0])
            except FolParseError as exc:
                errors.append(
                    {
                        "code": exc.code,
                        "message": exc.message,
                        "line": 1,
                        "kind": "conclusion",
                    }
                )
    if errors:
        return {"ok": False, "errors": errors, "premises": premises, "conclusion": conclusion}

    preds: Dict[str, int] = {}
    constants: set = set()
    try:
        for node in premises:
            _collect_symbols(node, preds, constants)
        if conclusion is not None:
            _collect_symbols(conclusion, preds, constants)
    except FolParseError as exc:
        return {
            "ok": False,
            "errors": [{"code": exc.code, "message": exc.message}],
            "premises": premises,
            "conclusion": conclusion,
        }
    vocab = normalize_vocab(
        {
            "predicates": [{"name": k, "arity": v} for k, v in preds.items()],
            "constants": sorted(constants),
        }
    )
    # Validate every AST against its own collected vocabulary.
    gate_errors: List[Dict[str, Any]] = []
    for i, node in enumerate(premises):
        g = sanity_gate(node, vocab)
        if not g["ok"]:
            gate_errors.extend(
                {"formula": "premise", "id": i + 1, **e} for e in g["errors"]
            )
    if conclusion is not None:
        g = sanity_gate(conclusion, vocab)
        if not g["ok"]:
            gate_errors.extend(
                {"formula": "conclusion", "id": "C", **e} for e in g["errors"]
            )
    if gate_errors:
        return {
            "ok": False,
            "errors": gate_errors,
            "premises": premises,
            "conclusion": conclusion,
            "vocab": vocab,
        }
    return {
        "ok": True,
        "errors": [],
        "premises": premises,
        "conclusion": conclusion,
        "vocab": vocab,
    }


def collect_story_vocab(
    formulas: Iterable[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Collect canonical predicate/constant vocab from a set of gold ASTs."""
    preds: Dict[str, int] = {}
    constants: set = set()
    for node in formulas:
        _collect_symbols(node, preds, constants)
    return normalize_vocab(
        {
            "predicates": [{"name": k, "arity": v} for k, v in preds.items()],
            "constants": sorted(constants),
        }
    )


__all__ = [
    "SCHEMA_VERSION",
    "ATOM_OPS",
    "LEGACY_ATOM_OP",
    "atom_op_for_arity",
    "atom_parts",
    "atom_op_arity",
    "is_atom_op",
    "RESULT_SCHEMA",
    "STATUS_CONSISTENT",
    "STATUS_INCONSISTENT_PREMISES",
    "STATUS_SOLVER_UNKNOWN",
    "STATUS_SANITY_REJECTED",
    "LABELS",
    "VARS",
    "EQ_PRED",
    "HARD_MAX_DEPTH",
    "HARD_MAX_SOLVER_TIMEOUT_MS",
    "HARD_MAX_FORMULAS",
    "HARD_MAX_QUANTIFIER_DEPTH",
    "FolPolicy",
    "FolParseError",
    "FolZ3Tool",
    "ast_depth",
    "ast_max_quantifier_depth",
    "ast_to_json",
    "ast_to_linear_fol",
    "build_fol_ast_schema",
    "canonical_node",
    "collect_story_vocab",
    "ensure_policy_db",
    "load_policy_db",
    "normalize_vocab",
    "parse_fol_formula",
    "parse_fol_row",
    "predicate_arities",
    "sanity_gate",
    "schema_property_order",
    "solve_fol",
]
