"""Shared FOLIO data preparation, prompts, synthetic generation and mutations.

Used by the local data-preparation script and by the Modal training/evaluation
scripts.  No validation gold FOL fields are read or stored here; validation
rows keep only ``example_id``, ``story_id``, natural-language ``premises``,
``conclusion``, and the scoring ``label``.
"""

from __future__ import annotations

import collections
import copy
import hashlib
import json
import random
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from onb_swarm.fol_compiler import (
    EQ_PRED,
    LABELS,
    VARS,
    atom_op_for_arity,
    atom_parts,
    ast_depth,
    ast_max_quantifier_depth,
    ast_to_json,
    ast_to_linear_fol,
    canonical_node,
    collect_story_vocab,
    is_atom_op,
    normalize_vocab,
    sanity_gate,
)

SPLIT_SEED = 20261224
TRAIN_SEED = 20261230
VERIFIER_SEED = 20261231
SYNTH_A_SEED = 20261232
SYNTH_B_SEED = 20261233

VOCAB_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "onb.fol_vocab.v2",
    "description": (
        "Compact non-repeating FOL vocabulary: at most 16 predicates and 12 "
        "constants; generate distinct symbols and stop when done."
    ),
    "type": "object",
    "additionalProperties": False,
    "required": ["predicates", "constants"],
    "properties": {
        "predicates": {
            "type": "array",
            "minItems": 1,
            "maxItems": 16,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "arity"],
                "properties": {
                    "name": {"type": "string", "minLength": 1, "maxLength": 40},
                    "arity": {"type": "integer", "minimum": 1, "maximum": 4},
                },
            },
        },
        "constants": {
            "type": "array",
            "maxItems": 12,
            "items": {"type": "string", "minLength": 1, "maxLength": 40},
        },
    },
}

FOLIO_DATASET = "tasksource/folio"
PREPARED_SCHEMA = "onb.folio_prepared.v1"


def norm_text(text: Any) -> str:
    return " ".join(str(text or "").strip().casefold().split())


def sha_text(text: Any) -> str:
    return hashlib.sha256(norm_text(text).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Prompt builders (shared train/eval)
# ---------------------------------------------------------------------------


def format_vocab_block(vocab: Mapping[str, Any]) -> str:
    norm = normalize_vocab(vocab)
    preds = ", ".join(
        f"{p['name']}/{int(p['arity'])}" for p in norm["predicates"]
    )
    consts = ", ".join(norm["constants"])
    return f"PREDICATES: {preds}\nCONSTANTS: {consts if consts else '(none)'}"


def formalizer_prompt(sentence: str, vocab: Mapping[str, Any]) -> str:
    return (
        "Translate the sentence into a compact First-Order Logic JSON AST.\n"
        "Use ONLY the listed predicates with their exact arity and constants; "
        "bind variables with forall/exists (x, then y, then z).\n"
        "Node shapes (op first): "
        "{\"op\":\"atom1\",\"pred\":unary,\"a\":term,\"neg\":false}; "
        "{\"op\":\"atom2\",\"pred\":binary,\"a\":term,\"b\":term,\"neg\":false}; "
        "{\"op\":\"not\",\"arg\":node}; "
        "{\"op\":\"and|or|xor|implies|iff\",\"left\":node,\"right\":node}; "
        "{\"op\":\"forall|exists\",\"var\":\"x\",\"body\":node}.\n"
        "Use neg=true for a negated atom and xor for exclusive or.\n"
        f"{format_vocab_block(vocab)}\n"
        f"Sentence: {str(sentence).strip()}\n"
        "JSON:"
    )


def verifier_prompt(sentence: str, vocab: Mapping[str, Any], ast: Mapping[str, Any]) -> str:
    return (
        "Verify whether the FOL AST faithfully formalizes the sentence using "
        "the vocabulary. Answer YES if faithful, NO if any symbol, argument, "
        "quantifier, connective or polarity is wrong.\n"
        f"{format_vocab_block(vocab)}\n"
        f"Sentence: {str(sentence).strip()}\n"
        f"AST: {ast_to_json(ast)}\n"
        "Answer:"
    )


def verifier_prompt_linear(
    sentence: str, vocab: Mapping[str, Any], ast: Mapping[str, Any]
) -> str:
    """Compact FOL verifier prompt using deterministic linear FOL symbols."""
    return (
        "Verify whether the FOL formula faithfully formalizes the sentence "
        "using the vocabulary. Answer YES if faithful, NO if any symbol, "
        "argument, quantifier, connective or polarity is wrong.\n"
        f"{format_vocab_block(vocab)}\n"
        f"Sentence: {str(sentence).strip()}\n"
        f"FOL: {ast_to_linear_fol(ast)}\n"
        "Answer:"
    )


def rewriter_prompt(sentence: str) -> str:
    return (
        "Rewrite the sentence as one concise, unambiguous English sentence "
        "that preserves its exact logical meaning. Keep every entity and "
        "logical connective; add no facts. Output only the rewritten sentence.\n"
        f"Sentence: {str(sentence).strip()}\n"
        "Rewrite:"
    )


def vocab_extractor_prompt(premises_lines: Sequence[str], conclusions: Sequence[str]) -> str:
    prem = "\n".join(f"- {str(x).strip()}" for x in premises_lines)
    conc = "\n".join(f"- {str(x).strip()}" for x in conclusions)
    return (
        "Extract a compact First-Order Logic vocabulary for this story. "
        "List 3 to 8 DISTINCT CamelCase predicates (arity 1 or 2) and at most "
        "10 DISTINCT named constants from the text. Never repeat a predicate "
        "or constant; stop immediately after the lists.\n"
        f"Premises:\n{prem}\n"
        f"Conclusions:\n{conc}\n"
        "JSON:"
    )


def baselines_prompt(premises_lines: Sequence[str], conclusion: str, *, cot: bool = False) -> str:
    prem = "\n".join(str(x).strip() for x in premises_lines)
    if cot:
        return (
            "Read the premises and conclusion, then decide the logical relation. "
            "Answer True if the premises entail the conclusion, False if they "
            "contradict it, or Uncertain if neither is forced.\n"
            "Think step by step in at most two short sentences, then write "
            "'Final answer: True' or 'Final answer: False' or "
            "'Final answer: Uncertain' on the last line.\n\n"
            f"Premises:\n{prem}\n\nConclusion: {str(conclusion).strip()}\n"
        )
    return (
        "Decide the logical relation between the premises and conclusion. "
        "Answer True if the premises entail the conclusion, False if they "
        "contradict it, or Uncertain if neither is forced. "
        "Reply with exactly one word: True, False, or Uncertain.\n\n"
        f"Premises:\n{prem}\n\nConclusion: {str(conclusion).strip()}\n"
        "Answer:"
    )


# ---------------------------------------------------------------------------
# Vocab post-processing
# ---------------------------------------------------------------------------

_SAFE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_\-]*$")


def sanitize_extracted_vocab(obj: Any) -> Dict[str, Any]:
    """Clean a model-extracted vocab mapping to a canonical, valid vocab."""
    predicates: Dict[str, int] = {}
    constants: List[str] = []
    if isinstance(obj, Mapping):
        raw_preds = obj.get("predicates") or []
        raw_consts = obj.get("constants") or []
    else:
        raw_preds, raw_consts = [], []
    for item in raw_preds:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name", "")).strip().replace(" ", "")
        try:
            arity = int(item.get("arity", 1))
        except (TypeError, ValueError):
            continue
        if not name or not _SAFE_NAME_RE.match(name):
            continue
        if arity < 1 or arity > 4:
            continue
        if name in VARS:
            continue
        if name in predicates and predicates[name] != arity:
            continue
        predicates[name] = arity
        if len(predicates) >= 16:
            break
    for c in raw_consts:
        s = str(c).strip().replace(" ", "")
        if not s or not _SAFE_NAME_RE.match(s):
            continue
        if s in VARS:
            continue
        if s not in constants:
            constants.append(s)
        if len(constants) >= 12:
            break
    if not predicates:
        predicates["Property"] = 1
        predicates["RelatedTo"] = 2
    return normalize_vocab(
        {
            "predicates": [{"name": k, "arity": v} for k, v in predicates.items()],
            "constants": sorted(constants),
        }
    )


# ---------------------------------------------------------------------------
# Non-repeating vocab extraction guard (lightweight predicate/constant loop
# protection during constrained decoding)
# ---------------------------------------------------------------------------

_VOCAB_NAME_RE = re.compile(r'"name"\s*:\s*"')


def _scan_json_string_from(text: str, start: int) -> Tuple[str, bool]:
    """Scan a JSON string value starting just after its opening quote."""
    buf: List[str] = []
    i = start
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            buf.append(text[i : i + 2])
            i += 2
            continue
        if ch == '"':
            return "".join(buf), True
        buf.append(ch)
        i += 1
    return "".join(buf), False


def scan_vocab_prefix(prefix_text: str) -> Dict[str, Any]:
    """Inspect a partial vocab JSON text for duplicate predicate/constant loops.

    Returns the completed predicate names, whether a predicate ``"name"``
    string is currently open and equals an already-emitted predicate, and the
    analogous values for ``"constants"``.  The decoder masks closing-quote
    tokens when ``duplicate_open`` is true, forcing the model to differ the
    symbol instead of closing a duplicate string.
    """
    text = str(prefix_text or "")
    seen_preds: List[str] = []
    current_pred: Optional[str] = None
    pos = 0
    while True:
        m = _VOCAB_NAME_RE.search(text, pos)
        if not m:
            break
        value, closed = _scan_json_string_from(text, m.end())
        if closed:
            seen_preds.append(value)
            pos = m.end() + len(value) + 1
        else:
            current_pred = value
            break
    seen_pred_set = {x.strip().casefold() for x in seen_preds if x.strip()}
    duplicate_pred = bool(
        current_pred is not None
        and current_pred.strip()
        and current_pred.strip().casefold() in seen_pred_set
    )

    seen_consts: List[str] = []
    current_const: Optional[str] = None
    cidx = text.find('"constants"')
    if cidx >= 0:
        colon = text.find(":", cidx)
        if colon >= 0:
            i = colon + 1
            while i < len(text) and text[i].isspace():
                i += 1
            if i < len(text) and text[i] == "[":
                i += 1
                while i < len(text):
                    ch = text[i]
                    if ch.isspace() or ch == ",":
                        i += 1
                        continue
                    if ch == "]":
                        break
                    if ch == '"':
                        value, closed = _scan_json_string_from(text, i + 1)
                        if closed:
                            seen_consts.append(value)
                            i = i + 1 + len(value) + 1
                            continue
                        current_const = value
                        break
                    i += 1
    seen_const_set = {x.strip().casefold() for x in seen_consts if x.strip()}
    duplicate_const = bool(
        current_const is not None
        and current_const.strip()
        and current_const.strip().casefold() in seen_const_set
    )
    return {
        "seen_predicates": seen_preds,
        "current_open_predicate": current_pred,
        "duplicate_predicate_open": duplicate_pred,
        "seen_constants": seen_consts,
        "current_open_constant": current_const,
        "duplicate_constant_open": duplicate_const,
        "duplicate_open": duplicate_pred or duplicate_const,
    }


class VocabNoRepeatGuard:
    """Lightweight logits guard banning closure of duplicate vocab strings."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        quote_ids: List[int] = []
        try:
            vocab = tokenizer.get_vocab()
            for tok, idx in vocab.items():
                if '"' in str(tok):
                    quote_ids.append(int(idx))
        except Exception:
            quote_ids = []
        self.quote_token_ids = sorted(set(quote_ids))

    def duplicate_open(self, prefix_text: str) -> bool:
        return bool(scan_vocab_prefix(prefix_text)["duplicate_open"])

    def mask_logits(self, logits: Any, prefix_texts: Sequence[str]) -> Any:
        if not self.quote_token_ids:
            return logits
        import torch

        masked = logits.clone()
        vocab = int(masked.shape[-1])
        ids = [i for i in self.quote_token_ids if 0 <= i < vocab]
        if not ids:
            return masked
        idx_tensor = torch.tensor(ids, dtype=torch.long, device=masked.device)
        for row, prefix in enumerate(prefix_texts):
            if row >= masked.shape[0]:
                break
            if self.duplicate_open(prefix):
                masked[row, idx_tensor] = float("-inf")
        return masked


# ---------------------------------------------------------------------------
# Deterministic synthetic FOL generator (xor / iff / nested quantifiers /
# only / unless / neither-nor), zero overlap with FOLIO validation sentences.
# ---------------------------------------------------------------------------

_NAMES = [
    "alice", "bob", "carol", "dave", "erin", "frank", "grace", "heidi",
    "ivan", "judy", "karl", "linda", "mario", "nina", "oscar", "pam",
]

_UNARY_LEX = {
    "Student": "a student",
    "Diligent": "diligent",
    "Happy": "happy",
    "Doctor": "a doctor",
    "Tall": "tall",
    "Creative": "creative",
    "Engineer": "an engineer",
    "Musician": "a musician",
    "Clever": "clever",
    "Athletic": "athletic",
    "Teacher": "a teacher",
    "Calm": "calm",
}

_UNARY_ADJ = {
    "Diligent": "diligent",
    "Happy": "happy",
    "Tall": "tall",
    "Creative": "creative",
    "Clever": "clever",
    "Athletic": "athletic",
    "Calm": "calm",
    "Friendly": "friendly",
    "Curious": "curious",
    "Patient": "patient",
}

_BINARY_LEX = {
    "Likes": ("likes", "does not like"),
    "Helps": ("helps", "does not help"),
    "Knows": ("knows", "does not know"),
    "Teaches": ("teaches", "does not teach"),
    "Follows": ("follows", "does not follow"),
    "Trusts": ("trusts", "does not trust"),
    "Admires": ("admires", "does not admire"),
    "Invites": ("invites", "does not invite"),
}


def _atom(pred: str, args: Sequence[str], neg: bool = False) -> Dict[str, Any]:
    args = list(args)
    if not args:
        return canonical_node(
            {"op": "atom", "pred": pred, "args": [], "neg": bool(neg)}
        )
    if len(args) > 4:
        raise ValueError(f"unsupported atom arity {len(args)}")
    node: Dict[str, Any] = {
        "op": atom_op_for_arity(len(args)),
        "pred": pred,
    }
    for key, arg in zip(("a", "b", "c", "d"), args):
        node[key] = arg
    node["neg"] = bool(neg)
    return canonical_node(node)


def _node(op: str, **kwargs: Any) -> Dict[str, Any]:
    return canonical_node({"op": op, **kwargs})


class _SynthGen:
    def __init__(self, seed: int, *, diversity: str = "base") -> None:
        self.rng = random.Random(seed)
        self.diversity = diversity
        self.kind_counts: collections.Counter = collections.Counter()
        self.op_counts: collections.Counter = collections.Counter()

    def _const(self) -> str:
        return self.rng.choice(_NAMES)

    def _unary_name(self) -> str:
        return self.rng.choice(sorted(_UNARY_LEX.keys()))

    def _binary_name(self) -> str:
        return self.rng.choice(sorted(_BINARY_LEX.keys()))

    def _unary_phrase(self, pred: str, const: str) -> str:
        phrase = _UNARY_LEX[pred]
        cap = const.capitalize()
        if phrase.startswith(("a ", "an ")):
            return f"{cap} is {phrase}"
        return f"{cap} is {phrase}"

    def _binary_clause(self, pred: str, c1: str, c2: str, neg: bool = False) -> str:
        verb, neg_verb = _BINARY_LEX[pred]
        v = neg_verb if neg else verb
        return f"{c1.capitalize()} {v} {c2.capitalize()}"

    def _unary_clause(self, pred: str, c: str, neg: bool = False) -> str:
        phrase = _UNARY_LEX[pred]
        cap = c.capitalize()
        if neg:
            if phrase.startswith(("a ", "an ")):
                return f"{cap} is not {phrase}"
            return f"{cap} is not {phrase}"
        return f"{cap} is {phrase}"

    def _atom_clause(self, pred: str, args: Sequence[str], neg: bool = False) -> str:
        if len(args) == 1:
            return self._unary_clause(pred, args[0], neg=neg)
        if len(args) == 2:
            return self._binary_clause(pred, args[0], args[1], neg=neg)
        # Higher arity synthetic: generic verb-like template.
        base = f"{args[0].capitalize()} relates to " + ", ".join(
            a.capitalize() for a in args[1:]
        ) + f" via {pred}"
        return ("Not: " + base) if neg else base

    def _atomic(self, *, force_unary: bool = False) -> Tuple[Dict[str, Any], str]:
        c1 = self._const()
        if force_unary or self.rng.random() < 0.5:
            pred = self._unary_name()
            neg = self.rng.random() < 0.25
            ast = _atom(pred, [c1], neg=neg)
            return ast, self._atom_clause(pred, [c1], neg=neg) + "."
        pred = self._binary_name()
        c2 = self._const()
        while c2 == c1:
            c2 = self._const()
        neg = self.rng.random() < 0.25
        ast = _atom(pred, [c1, c2], neg=neg)
        return ast, self._atom_clause(pred, [c1, c2], neg=neg) + "."

    def _formula(self, depth: int) -> Tuple[Dict[str, Any], str]:
        if depth <= 0:
            return self._atomic()
        choice = self.rng.choice(
            [
                "atom", "not", "and", "or", "xor", "implies", "iff",
                "forall", "forall_no", "exists", "exists_not", "nested_quant",
                "only", "unless", "neither",
            ]
        )
        self.kind_counts[choice] += 1
        self.op_counts[choice] += 1
        if choice == "atom":
            return self._atomic()
        if choice == "not":
            a, sa = self._formula(depth - 1)
            s = sa.rstrip(".")
            if self.diversity == "high" and self.rng.random() < 0.5:
                text = f"It is false that {s.lower()}."
            else:
                text = f"It is not the case that {s[0].lower() + s[1:]}."
            return _node("not", arg=a), text
        if choice in ("and", "or", "xor", "implies", "iff"):
            a, sa = self._formula(depth - 1)
            b, sb = self._formula(depth - 1)
            sa = sa.rstrip(".")
            sb = sb.rstrip(".")
            if choice == "and":
                text = (
                    f"Both {sa[0].lower() + sa[1:]} and {sb[0].lower() + sb[1:]}."
                    if self.rng.random() < 0.5
                    else f"{sa}, and {sb[0].lower() + sb[1:]}."
                )
            elif choice == "or":
                text = f"Either {sa[0].lower() + sa[1:]} or {sb[0].lower() + sb[1:]}."
            elif choice == "xor":
                text = (
                    f"Either {sa[0].lower() + sa[1:]} or {sb[0].lower() + sb[1:]}, "
                    "but not both."
                )
            elif choice == "implies":
                if self.diversity == "high" and self.rng.random() < 0.5:
                    text = f"Whenever {sa[0].lower() + sa[1:]}, {sb[0].lower() + sb[1:]}."
                else:
                    text = f"If {sa[0].lower() + sa[1:]}, then {sb[0].lower() + sb[1:]}."
            else:
                text = (
                    f"{sa} if and only if {sb[0].lower() + sb[1:]}."
                )
            return _node(choice, left=a, right=b), text
        if choice in ("forall", "forall_no", "exists", "exists_not"):
            # All/No A are B. / Some A are (not) B.
            p1 = self.rng.choice(sorted(_UNARY_LEX.keys()))
            p2 = self.rng.choice(sorted(_UNARY_ADJ.keys()))
            var = self.rng.choice(VARS[:2])
            left = _atom(p1, [var])
            right = _atom(p2, [var])
            if choice in ("forall", "forall_no"):
                neg_right = choice == "forall_no" or self.rng.random() < 0.35
                if neg_right:
                    body = _node("implies", left=left, right=_atom(p2, [var], neg=True))
                    if self.diversity == "high" and self.rng.random() < 0.5:
                        text = f"None of the {_UNARY_LEX[p1]} is {_UNARY_ADJ[p2]}."
                    else:
                        text = f"No {_UNARY_LEX[p1]} is {_UNARY_ADJ[p2]}."
                else:
                    body = _node("implies", left=left, right=right)
                    if self.diversity == "high" and self.rng.random() < 0.5:
                        text = f"All {_UNARY_LEX[p1]} are {_UNARY_ADJ[p2]}."
                    else:
                        text = f"Every {_UNARY_LEX[p1]} is {_UNARY_ADJ[p2]}."
                return _node("forall", var=var, body=body), text
            if choice == "exists_not":
                body = _node(
                    "and", left=left, right=_node("not", arg=_atom(p2, [var]))
                )
                if self.diversity == "high" and self.rng.random() < 0.5:
                    text = f"There is a {_UNARY_LEX[p1]} that is not {_UNARY_ADJ[p2]}."
                else:
                    text = f"Some {_UNARY_LEX[p1]} is not {_UNARY_ADJ[p2]}."
                return _node("exists", var=var, body=body), text
            body = _node("and", left=left, right=right)
            if self.diversity == "high" and self.rng.random() < 0.5:
                text = f"There exists a {_UNARY_LEX[p1]} that is {_UNARY_ADJ[p2]}."
            else:
                text = f"Some {_UNARY_LEX[p1]} is {_UNARY_ADJ[p2]}."
            return _node("exists", var=var, body=body), text
        if choice == "nested_quant":
            p1 = self.rng.choice(sorted(_UNARY_LEX.keys()))
            p2 = self.rng.choice(sorted(_UNARY_ADJ.keys()))
            bpred = self._binary_name()
            body = _node(
                "implies",
                left=_atom(p1, ["x"]),
                right=_node(
                    "exists",
                    var="y",
                    body=_node(
                        "and",
                        left=_atom(bpred, ["x", "y"]),
                        right=_atom(p2, ["y"]),
                    ),
                ),
            )
            verb, _ = _BINARY_LEX[bpred]
            text = (
                f"Every {_UNARY_LEX[p1]} {verb} someone who is "
                f"{_UNARY_ADJ[p2]}."
            )
            return _node("forall", var="x", body=body), text
        if choice == "only":
            p1 = self.rng.choice(sorted(_UNARY_LEX.keys()))
            p2 = self.rng.choice(sorted(_UNARY_ADJ.keys()))
            c = self._const()
            a = _atom(p1, [c])
            b = _atom(p2, [c])
            if self.diversity == "high" and self.rng.random() < 0.5:
                text = (
                    f"{c.capitalize()} is {_UNARY_LEX[p1]} only when "
                    f"{c.capitalize()} is {_UNARY_ADJ[p2]}."
                )
            else:
                text = (
                    f"{c.capitalize()} is {_UNARY_LEX[p1]} only if "
                    f"{c.capitalize()} is {_UNARY_ADJ[p2]}."
                )
            return _node("implies", left=a, right=b), text
        if choice == "unless":
            p1 = self.rng.choice(sorted(_UNARY_LEX.keys()))
            p2 = self.rng.choice(sorted(_UNARY_ADJ.keys()))
            c = self._const()
            a = _atom(p1, [c])
            b = _atom(p2, [c])
            if self.diversity == "high" and self.rng.random() < 0.5:
                text = (
                    f"Unless {c.capitalize()} is {_UNARY_ADJ[p2]}, "
                    f"{c.lower()} is {_UNARY_LEX[p1]}."
                )
            else:
                text = (
                    f"{c.capitalize()} is {_UNARY_LEX[p1]} unless "
                    f"{c.capitalize()} is {_UNARY_ADJ[p2]}."
                )
            return _node("or", left=a, right=b), text
        # neither ... nor ...
        p1 = self.rng.choice(sorted(_UNARY_LEX.keys()))
        p2 = self.rng.choice(sorted(_UNARY_ADJ.keys()))
        c = self._const()
        a = _atom(p1, [c])
        b = _atom(p2, [c])
        text = (
            f"{c.capitalize()} is neither {_UNARY_LEX[p1]} nor "
            f"{_UNARY_ADJ[p2]}."
        )
        both_neg = _node(
            "and",
            left=_node("not", arg=a),
            right=_node("not", arg=b),
        )
        return both_neg, text

    def generate(self, idx: int) -> Dict[str, Any]:
        depth = self.rng.choice([0, 1, 1, 2, 2, 3])
        ast, sentence = self._formula(depth)
        vocab = collect_story_vocab([ast])
        # Add 0-2 distractors to simulate a per-story vocabulary.
        if self.rng.random() < 0.6:
            preds = {p["name"]: int(p["arity"]) for p in vocab["predicates"]}
            consts = set(vocab["constants"])
            for _ in range(self.rng.randint(1, 2)):
                if self.rng.random() < 0.5:
                    cand = self._unary_name() if self.rng.random() < 0.5 else self._binary_name()
                    if cand not in preds:
                        preds[cand] = 1 if cand in _UNARY_LEX else 2
                else:
                    c = self._const()
                    if c not in consts:
                        consts.add(c)
            vocab = normalize_vocab(
                {
                    "predicates": [{"name": k, "arity": v} for k, v in preds.items()],
                    "constants": sorted(consts),
                }
            )
        # Optional "rewritten-sentence" variant signal for Formalizer B:
        # alternate phrasing is already produced by high-diversity templates.
        return {
            "sentence": sentence.strip(),
            "ast": ast,
            "vocab": vocab,
            "source": "synthetic",
            "kind": "synthetic",
            "variant": "rewritten" if (self.diversity == "high" and idx % 3 == 0) else "base",
            "seed": int(SYNTH_A_SEED if self.diversity == "base" else SYNTH_B_SEED),
        }


def generate_synthetic(n: int, *, seed: int, diversity: str) -> List[Dict[str, Any]]:
    gen = _SynthGen(seed, diversity=diversity)
    out: List[Dict[str, Any]] = []
    seen: set = set()
    attempts = 0
    while len(out) < n and attempts < n * 8:
        attempts += 1
        ex = gen.generate(len(out))
        key = norm_text(ex["sentence"])
        if key in seen:
            continue
        gate = sanity_gate(ex["ast"], ex["vocab"])
        if not gate["ok"]:
            continue
        seen.add(key)
        out.append(ex)
    return out


def synthetic_stats(examples: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    kinds: collections.Counter = collections.Counter()
    max_depth = 0
    max_q = 0
    for ex in examples:
        kinds[str(ex.get("kind", "?"))] += 1
        max_depth = max(max_depth, ast_depth(ex["ast"]))
        max_q = max(max_q, ast_max_quantifier_depth(ex["ast"]))
    return {
        "n": len(examples),
        "kinds": dict(kinds),
        "max_depth": int(max_depth),
        "max_quantifier_depth": int(max_q),
    }


# ---------------------------------------------------------------------------
# Hard-negative mutations for Inverse Verifier training/calibration
# ---------------------------------------------------------------------------


def _all_nodes(node: Mapping[str, Any], path: Tuple[int, ...] = ()) -> List[Tuple[Tuple[int, ...], Mapping[str, Any]]]:
    out: List[Tuple[Tuple[int, ...], Mapping[str, Any]]] = [(path, node)]
    op = node.get("op")
    if op == "not":
        out.extend(_all_nodes(node["arg"], path + (0,)))
    elif op in ("and", "or", "xor", "implies", "iff"):
        out.extend(_all_nodes(node["left"], path + (0,)))
        out.extend(_all_nodes(node["right"], path + (1,)))
    elif op in ("forall", "exists"):
        out.extend(_all_nodes(node["body"], path + (0,)))
    return out


def _replace_at(node: Mapping[str, Any], path: Tuple[int, ...], new: Mapping[str, Any]) -> Dict[str, Any]:
    if not path:
        return canonical_node(new)
    root = copy.deepcopy(dict(node))
    cur = root
    for step in path[:-1]:
        key = "arg" if cur.get("op") == "not" else ("body" if cur.get("op") in ("forall", "exists") else ("left" if step == 0 else "right"))
        cur = cur[key]
    last = path[-1]
    op = cur.get("op")
    if op == "not":
        cur["arg"] = canonical_node(new)
    elif op in ("forall", "exists"):
        cur["body"] = canonical_node(new)
    elif op in ("and", "or", "xor", "implies", "iff"):
        key = "left" if last == 0 else "right"
        cur[key] = canonical_node(new)
    return canonical_node(root)


def hard_negative_mutations(
    ast: Mapping[str, Any],
    vocab: Mapping[str, Any],
    rng: random.Random,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Deterministically enumerate valid semantic mutations of an AST."""
    norm = normalize_vocab(vocab)
    arity_by_name = {p["name"]: int(p["arity"]) for p in norm["predicates"]}
    constants = list(norm["constants"])
    mutations: List[Tuple[str, Dict[str, Any]]] = []
    nodes = _all_nodes(ast)

    # 1) Quantifier swap forall <-> exists.
    for path, node in nodes:
        if node.get("op") in ("forall", "exists"):
            new_op = "exists" if node["op"] == "forall" else "forall"
            mut = _replace_at(ast, path, {"op": new_op, "var": node["var"], "body": node["body"]})
            mutations.append(("forall_exists", mut))

    # 2) Connective swaps.
    for path, node in nodes:
        op = node.get("op")
        if op == "implies":
            # Reverse direction (classic flipped implication).
            mut = _replace_at(
                ast,
                path,
                {"op": "implies", "left": node["right"], "right": node["left"]},
            )
            mutations.append(("flipped_implies", mut))
            mut2 = _replace_at(
                ast, path, {"op": "and", "left": node["left"], "right": node["right"]}
            )
            mutations.append(("implies_to_and", mut2))
        elif op in ("and", "or", "xor"):
            for new_op in ("and", "or", "xor"):
                if new_op == op:
                    continue
                mut = _replace_at(
                    ast,
                    path,
                    {"op": new_op, "left": node["left"], "right": node["right"]},
                )
                mutations.append((f"{op}_to_{new_op}", mut))
        elif op == "iff":
            mut = _replace_at(
                ast,
                path,
                {"op": "implies", "left": node["left"], "right": node["right"]},
            )
            mutations.append(("iff_to_implies", mut))

    # 3) Polarity toggle: add/remove not at any node, or toggle atom neg.
    for path, node in nodes:
        if node.get("op") == "not":
            mutations.append(("dropped_not", _replace_at(ast, path, node["arg"])))
        else:
            mutations.append(("added_not", _replace_at(ast, path, {"op": "not", "arg": node})))
        if is_atom_op(node.get("op")):
            pred, args, neg = atom_parts(node)
            mutations.append(
                ("atom_polarity", _replace_at(ast, path, _atom(pred, args, not neg)))
            )

    # 4) Argument/constant swaps and predicate substitution on atoms.
    for path, node in nodes:
        if not is_atom_op(node.get("op")):
            continue
        pred, args, neg = atom_parts(node)
        arity = len(args)
        # Swap two distinct args (binary argument reversal / variable swap).
        for i in range(arity):
            for j in range(i + 1, arity):
                if args[i] != args[j]:
                    new_args = list(args)
                    new_args[i], new_args[j] = new_args[j], new_args[i]
                    mutations.append(
                        (
                            "swapped_args",
                            _replace_at(ast, path, _atom(pred, new_args, neg)),
                        )
                    )
        # Replace a constant argument with another vocab constant.
        if len(constants) >= 2:
            for i, a in enumerate(args):
                if a in constants:
                    alts = [c for c in constants if c != a]
                    if alts:
                        new_args = list(args)
                        new_args[i] = rng.choice(alts)
                        mutations.append(
                            (
                                "swapped_constant",
                                _replace_at(ast, path, _atom(pred, new_args, neg)),
                            )
                        )
        # Wrong predicate of the same arity.
        alts = [p for p, ar in arity_by_name.items() if ar == arity and p != pred]
        if alts:
            new_pred = rng.choice(alts)
            mutations.append(
                (
                    "wrong_predicate",
                    _replace_at(ast, path, _atom(new_pred, args, neg)),
                )
            )

    # Deduplicate and validate against vocab + depth caps.
    orig_json = ast_to_json(ast)
    out: List[Tuple[str, Dict[str, Any]]] = []
    seen: set = set()
    for kind, mut in mutations:
        try:
            canon = canonical_node(mut)
        except Exception:
            continue
        js = ast_to_json(canon)
        if js == orig_json or js in seen:
            continue
        gate = sanity_gate(canon, vocab)
        if not gate["ok"]:
            continue
        seen.add(js)
        out.append((kind, canon))
    rng.shuffle(out)
    return out


def sample_verifier_pairs(
    positives: Sequence[Mapping[str, Any]],
    *,
    target_pos: int,
    target_neg: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Sample balanced YES/NO verifier pairs from positive line items."""
    rng = random.Random(seed)
    pos_pool = list(positives)
    rng.shuffle(pos_pool)
    if len(pos_pool) < target_pos:
        # Allow deterministic cycling only if the pool is smaller than target.
        while len(pos_pool) < target_pos and positives:
            pos_pool.extend(list(positives))
        rng.shuffle(pos_pool)
    chosen_pos = pos_pool[:target_pos]
    pairs: List[Dict[str, Any]] = []
    mutation_counts: collections.Counter = collections.Counter()
    for p in chosen_pos:
        pairs.append(
            {
                "sentence": p["sentence"],
                "ast": p["ast"],
                "label": "YES",
                "label_id": 1,
                "story_id": p["story_id"],
            }
        )
    # Generate one negative per positive, cycling positives if needed.
    neg_count = 0
    idx = 0
    attempts = 0
    while neg_count < target_neg and chosen_pos and attempts < target_pos * 6:
        p = chosen_pos[idx % len(chosen_pos)]
        idx += 1
        attempts += 1
        # Skip exact duplicate sentence/ast pairs already present.
        muts = hard_negative_mutations(p["ast"], p["vocab"], rng)
        if not muts:
            continue
        kind, mut = muts[rng.randrange(len(muts))]
        pairs.append(
            {
                "sentence": p["sentence"],
                "ast": mut,
                "label": "NO",
                "label_id": 0,
                "story_id": p["story_id"],
                "mutation": kind,
            }
        )
        mutation_counts[kind] += 1
        neg_count += 1
    stats = {
        "n_pairs": len(pairs),
        "n_positive": target_pos,
        "n_negative": len(pairs) - target_pos,
        "mutation_counts": dict(mutation_counts),
        "seed": int(seed),
    }
    return pairs, stats


def parse_verifier_answer(text: str) -> Optional[str]:
    raw = str(text or "").strip().upper()
    if raw.startswith("YES"):
        return "YES"
    if raw.startswith("NO"):
        return "NO"
    if " YES" in raw:
        return "YES"
    if " NO" in raw:
        return "NO"
    return None


def parse_baseline_answer(text: str) -> Optional[str]:
    raw = str(text or "").strip()
    low = raw.casefold()
    # CoT: prefer explicit final answer marker.
    markers = ["final answer:", "final:", "answer:"]
    for marker in markers:
        idx = low.rfind(marker)
        if idx >= 0:
            tail = raw[idx + len(marker) :].strip()
            for label in LABELS:
                if tail.casefold().startswith(label.casefold()):
                    return label
            # Look anywhere in short tail.
            for label in LABELS:
                if label.casefold() in tail.casefold():
                    return label
    # Direct: first of the three labels anywhere.
    low = raw.casefold()
    best = None
    best_idx = len(low) + 1
    for label in LABELS:
        idx = low.find(label.casefold())
        if 0 <= idx < best_idx:
            best_idx = idx
            best = label
    return best
