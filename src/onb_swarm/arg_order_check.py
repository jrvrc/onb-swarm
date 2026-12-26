"""Lightweight pure-Python lexical argument-order checker for FOL AST atoms.

Prototype for the EXP-007 ``swapped_args`` miss mode: compares each binary
predicate atom's argument order against where the two argument mentions appear
in the natural-language sentence.  Common passive-voice cues (``by``, or
``is <verb>ed by`` / ``was <verb>en by``) invert the expected lexical order.

This is intentionally a conservative heuristic, not a parser: atoms whose
arguments cannot be located unambiguously in the sentence are skipped, and
symmetric predicates (``Eq``, ``SameAs``, ...) are ignored.  Synthetic tests
live in ``tests/``; no FOLIO rows are bundled or redistributed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
_CAMEL_1_RE = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_2_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_SIMPLE_CALL_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(([^()]*)\)")
_PASSIVE_AUX_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|being|am)\s+"
    r"(?:[a-z0-9']+\s+){0,2}?"
    r"(?:[a-z0-9']+(?:ed|en)|made|built|written|done|held|seen|known|given|taken|driven|owned|killed|liked|loved|located|developed|operated)"
    r"\s+by\b",
    re.IGNORECASE,
)
_PASSIVE_DIRECT_RE = re.compile(
    r"\b(?:[a-z0-9']+(?:ed|en)|made|built|written|done|held|seen|known|given|taken|driven|owned|killed|liked|loved|located|developed|operated)"
    r"\s+by\b",
    re.IGNORECASE,
)

_SYMMETRIC_PREDICATES = frozenset(
    {
        "eq",
        "equal",
        "equals",
        "equaltp",
        "equalto",
        "same",
        "sameas",
        "sameentity",
        "identical",
        "different",
        "differentfrom",
        "differsfrom",
        "distinct",
        "neq",
        "notsame",
    }
)


@dataclass(frozen=True)
class BinaryAtom:
    predicate: str
    arg_a: str
    arg_b: str
    path: str = "$"
    neg: bool = False


@dataclass(frozen=True)
class ArgOrderFinding:
    atom: BinaryAtom
    pos_a: int
    pos_b: int
    passive: bool
    suspicious: bool
    expected: str
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.atom.path,
            "predicate": self.atom.predicate,
            "arg_a": self.atom.arg_a,
            "arg_b": self.atom.arg_b,
            "pos_a": int(self.pos_a),
            "pos_b": int(self.pos_b),
            "passive": bool(self.passive),
            "suspicious": bool(self.suspicious),
            "expected": self.expected,
            "reason": self.reason,
        }


def tokenize_sentence(sentence: str) -> List[str]:
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(str(sentence or ""))]


def _identifier_phrase(value: Any) -> Tuple[str, ...]:
    text = str(value or "").strip()
    if not text:
        return ()
    text = _CAMEL_2_RE.sub(r"\1 \2", text)
    text = _CAMEL_1_RE.sub(r"\1 \2", text)
    return tuple(part.lower() for part in re.findall(r"[A-Za-z0-9]+", text))


def _find_phrase(tokens: Sequence[str], phrase: Sequence[str]) -> Optional[int]:
    if not phrase or len(phrase) > len(tokens):
        return None
    n = len(phrase)
    for idx in range(0, len(tokens) - n + 1):
        if tuple(tokens[idx : idx + n]) == tuple(phrase):
            return idx
    return None


def _predicate_key(predicate: str) -> str:
    return "".join(ch for ch in str(predicate).lower() if ch.isalnum())


def is_symmetric_predicate(predicate: str) -> bool:
    return _predicate_key(predicate) in _SYMMETRIC_PREDICATES


def _atoms_from_node(
    node: Any,
    *,
    path: str = "$",
    out: List[BinaryAtom],
) -> None:
    if isinstance(node, Mapping):
        op = str(node.get("op", "")).strip().lower()
        pred = node.get("pred", node.get("predicate", node.get("name")))
        args: Optional[Sequence[Any]] = None
        if "args" in node and isinstance(node.get("args"), (list, tuple)):
            args = node.get("args")
        elif "arguments" in node and isinstance(node.get("arguments"), (list, tuple)):
            args = node.get("arguments")
        elif "a" in node and "b" in node:
            args = (node.get("a"), node.get("b"))
        is_binary_op = op in ("atom2", "atom_2", "atom-2", "binary_atom", "binary")
        is_generic_atom = op in ("atom", "") and args is not None
        if pred is not None and args is not None and len(args) == 2 and (is_binary_op or is_generic_atom):
            out.append(
                BinaryAtom(
                    predicate=str(pred),
                    arg_a=str(args[0]),
                    arg_b=str(args[1]),
                    path=path,
                    neg=bool(node.get("neg", False)),
                )
            )
            return
        for key, value in node.items():
            if key in ("vocab", "metadata", "meta"):
                continue
            _atoms_from_node(value, path=f"{path}.{key}", out=out)
        return
    if isinstance(node, (list, tuple)):
        for idx, value in enumerate(node):
            _atoms_from_node(value, path=f"{path}[{idx}]", out=out)


def parse_formula_ast(value: Any) -> Any:
    """Accept an AST mapping/list, a JSON string, or a tiny ``Pred(a, b)`` DSL."""
    if isinstance(value, (Mapping, list, tuple)):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        parsed = None
    if isinstance(parsed, (Mapping, list)):
        return parsed
    atoms: List[Dict[str, Any]] = []
    for match in _SIMPLE_CALL_RE.finditer(text):
        pred = match.group(1)
        raw_args = [part.strip() for part in match.group(2).split(",") if part.strip()]
        if len(raw_args) == 2:
            atoms.append(
                {"op": "atom2", "pred": pred, "a": raw_args[0], "b": raw_args[1]}
            )
    if not atoms:
        return None
    if len(atoms) == 1:
        return atoms[0]
    return {"op": "and", "children": atoms}


def extract_binary_atoms(ast: Any) -> List[BinaryAtom]:
    parsed = parse_formula_ast(ast)
    out: List[BinaryAtom] = []
    if parsed is not None:
        _atoms_from_node(parsed, out=out)
    return out


def has_passive_cue(sentence: str) -> bool:
    text = str(sentence or "")
    return bool(_PASSIVE_AUX_RE.search(text) or _PASSIVE_DIRECT_RE.search(text))


def check_argument_order(sentence: str, ast: Any) -> Dict[str, Any]:
    """Return flagged/checked binary atoms for one sentence + formula AST."""
    tokens = tokenize_sentence(sentence)
    passive = has_passive_cue(sentence)
    expected = "b_before_a" if passive else "a_before_b"
    findings: List[Dict[str, Any]] = []
    flagged: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    atoms = extract_binary_atoms(ast)
    for atom in atoms:
        base = {
            "path": atom.path,
            "predicate": atom.predicate,
            "arg_a": atom.arg_a,
            "arg_b": atom.arg_b,
        }
        if is_symmetric_predicate(atom.predicate):
            skipped.append({**base, "reason": "symmetric_predicate"})
            continue
        phrase_a = _identifier_phrase(atom.arg_a)
        phrase_b = _identifier_phrase(atom.arg_b)
        pos_a = _find_phrase(tokens, phrase_a)
        pos_b = _find_phrase(tokens, phrase_b)
        if pos_a is None or pos_b is None:
            skipped.append(
                {
                    **base,
                    "reason": "argument_not_found"
                    if (pos_a is None and pos_b is None)
                    else ("arg_a_not_found" if pos_a is None else "arg_b_not_found"),
                }
            )
            continue
        if pos_a == pos_b:
            skipped.append({**base, "reason": "same_sentence_position"})
            continue
        suspicious = (pos_a < pos_b) if passive else (pos_a > pos_b)
        reason = (
            "lexical_order_matches_passive_expectation"
            if passive and not suspicious
            else (
                "passive_subject_precedes_by_agent"
                if passive
                else (
                    "arg_a_precedes_arg_b_as_expected"
                    if not suspicious
                    else "arg_a_follows_arg_b_in_active_order"
                )
            )
        )
        finding = ArgOrderFinding(
            atom=atom,
            pos_a=pos_a,
            pos_b=pos_b,
            passive=passive,
            suspicious=suspicious,
            expected=expected,
            reason=reason,
        ).to_dict()
        findings.append(finding)
        if suspicious:
            flagged.append(finding)
    return {
        "suspicious": bool(flagged),
        "passive": passive,
        "expected": expected,
        "atoms_total": len(atoms),
        "atoms_checked": len(findings),
        "atoms_flagged": len(flagged),
        "flagged": flagged,
        "findings": findings,
        "skipped": skipped,
    }


_LABEL_POSITIVE_VALUES = frozenset(
    {"no", "n", "false", "0", "neg", "negative", "mismatch", "invalid", "mutated", "swapped_args"}
)


def _row_ground_truth(row: Mapping[str, Any]) -> Tuple[bool, str]:
    mutation = row.get("mutation_type", row.get("mutation"))
    if mutation is not None and str(mutation).strip():
        key = str(mutation).strip().lower().replace("-", "_")
        return key == "swapped_args", "mutation_type"
    label = row.get("label")
    if isinstance(label, bool):
        return (not label), "label"
    if isinstance(label, (int, float)):
        return (int(label) == 0), "label"
    key = str(label).strip().lower()
    return key in _LABEL_POSITIVE_VALUES, "label"


def evaluate_arg_order_rows(rows: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute precision/recall/false-alarm rate against label or mutation_type."""
    tp = fp = fn = tn = 0
    total = 0
    flagged_n = 0
    truth_sources: Dict[str, int] = {}
    errors: List[str] = []
    for idx, row in enumerate(rows):
        total += 1
        if not isinstance(row, Mapping):
            errors.append(f"row {idx}: not a JSON object")
            continue
        sentence = row.get("sentence")
        ast = row.get("ast")
        if ast is None:
            ast = row.get("formula")
        if sentence is None or ast is None:
            errors.append(f"row {idx}: missing sentence or ast/formula")
            continue
        result = check_argument_order(str(sentence), ast)
        flagged = bool(result["suspicious"])
        positive, source = _row_ground_truth(row)
        truth_sources[source] = truth_sources.get(source, 0) + 1
        if flagged:
            flagged_n += 1
        if positive and flagged:
            tp += 1
        elif positive and not flagged:
            fn += 1
        elif not positive and flagged:
            fp += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    false_alarm_rate = fp / (fp + tn) if (fp + tn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    if truth_sources.get("mutation_type") and truth_sources.get("label"):
        source_name = "mixed(mutation_type,label)"
    elif truth_sources.get("mutation_type"):
        source_name = "mutation_type=swapped_args"
    elif truth_sources.get("label"):
        source_name = "label"
    else:
        source_name = "none"
    return {
        "rows": total,
        "rows_scored": tp + fp + fn + tn,
        "flagged": flagged_n,
        "positives": tp + fn,
        "negatives": fp + tn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "false_alarm_rate": false_alarm_rate,
        "f1": f1,
        "ground_truth": source_name,
        "errors": errors,
    }


__all__ = [
    "ArgOrderFinding",
    "BinaryAtom",
    "check_argument_order",
    "evaluate_arg_order_rows",
    "extract_binary_atoms",
    "has_passive_cue",
    "is_symmetric_predicate",
    "parse_formula_ast",
    "tokenize_sentence",
]
