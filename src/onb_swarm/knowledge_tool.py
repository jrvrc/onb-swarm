"""Deterministic offline WordNet knowledge-bridge tool over ``onb.tool.v1``.

The tool maps a story's unary First-Order-Logic predicates to WordNet lemmas
and proposes *only* strict, unambiguous semantic bridges between predicates
that actually co-occur in that story / conclusion:

* **taxonomic ``IsA``** — ``∀x (P_child(x) → P_parent(x))`` from a primary
  noun synset's hypernym chain (plus a strict lexical compound-head rule such
  as ``QueenBee → Bee``);
* **synonyms** — ``∀x (P_1(x) ↔ P_2(x))`` for identical normalized lemmas or a
  shared primary WordNet synset resolved from the full predicate phrase;
* **antonyms / mutual-exclusion coordinate siblings** —
  ``∀x ¬(P_1(x) ∧ P_2(x))`` for strict WordNet antonym pairs or distinct
  hyponyms under a common hypernym within a small depth budget, capped to
  avoid polysemy noise.

Bridges are non-destructively filtered through an ``onb.blackboard.v1``
``SQLiteGovernor`` with ``rollback_on_regress=True`` using
:func:`onb_swarm.fol_loop.fol_consistency_validator`: every candidate formula
is added incrementally to the saved premises and tested with the deterministic
Z3 compiler.  Any bridge that makes the premises ``inconsistent_premises`` is
rolled back and rejected; accepted bridges are capped at ``<= 8`` per story.

WordNet data comes from ``nltk.corpus.wordnet`` when available, with an
optional local SQLite predicate/pair cache (``sqlite_path``) so repeated runs
are offline and sub-5 ms per story.  A tiny built-in fallback lexicon keeps
unit tests deterministic if NLTK/WordNet is absent.
"""

from __future__ import annotations

import itertools
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from onb.blackboard import SQLiteGovernor
from onb.tool import SymbolicTool, ToolOutcome

from .fol_compiler import (
    STATUS_CONSISTENT,
    STATUS_INCONSISTENT_PREMISES,
    STATUS_SANITY_REJECTED,
    STATUS_SOLVER_UNKNOWN,
    canonical_node,
    sanity_gate,
    solve_fol,
)
from .fol_loop import fol_consistency_validator

KNOWLEDGE_TOOL_SCHEMA = "onb.wordnet_bridge.v1"
KNOWLEDGE_FILTER_SCHEMA = "onb.wordnet_bridge_filter.v1"

HARD_MAX_BRIDGES_PER_STORY = 8
DEFAULT_MAX_BRIDGES_PER_STORY = 8
DEFAULT_MAX_HYPERNYM_DEPTH = 8
DEFAULT_SIBLING_MAX_DEPTH = 2

RELATION_ISA = "isa"
RELATION_SYNONYM = "synonym"
RELATION_DISJOINT = "disjoint"

_FUNCTION_PREFIXES = {
    "is",
    "are",
    "was",
    "were",
    "be",
    "being",
    "has",
    "have",
    "had",
    "can",
    "could",
    "does",
    "do",
    "did",
}

# Minimal deterministic fallback used only when NLTK WordNet is unavailable.
# The primary path uses the real WordNet 3.0 corpus via ``nltk``.
_FALLBACK_LEMMAS: Dict[str, Dict[str, Any]] = {
    "cat": {
        "chain": ["cat", "feline", "carnivore", "mammal", "animal"],
    },
    "dog": {
        "chain": ["dog", "canine", "carnivore", "mammal", "animal"],
    },
    "mammal": {"chain": ["mammal", "animal"]},
    "animal": {"chain": ["animal"]},
    "sofa": {"synonyms": ["sofa", "couch"]},
    "couch": {"synonyms": ["sofa", "couch"]},
    "color": {"synonyms": ["color", "colour"]},
    "colour": {"synonyms": ["color", "colour"]},
    "supervised": {"antonyms": ["unsupervised"]},
    "unsupervised": {"antonyms": ["supervised"]},
    "happy": {"antonyms": ["unhappy", "sad"]},
    "unhappy": {"antonyms": ["happy"]},
    "sad": {"antonyms": ["happy"]},
}


def split_identifier(name: Any) -> List[str]:
    """Split ``camelCase`` / ``snake_case`` / spaces into lowercase tokens."""
    text = str(name or "")
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", text)
    return [tok.lower() for tok in re.split(r"[_\-\s]+", text) if tok]


def normalize_predicate_lemma(name: Any) -> str:
    """Normalize a predicate identifier to a base space-separated lemma."""
    tokens = split_identifier(name)
    if tokens and tokens[0] in _FUNCTION_PREFIXES:
        tokens = tokens[1:]
    if not tokens:
        tokens = split_identifier(name)
    return " ".join(tokens)


def _lemma_variants(name: Any) -> List[Tuple[str, bool]]:
    """Return ``(lemma_text, is_full_phrase)`` variants in deterministic order."""
    tokens = split_identifier(name)
    if tokens and tokens[0] in _FUNCTION_PREFIXES:
        tokens = tokens[1:]
    if not tokens:
        tokens = split_identifier(name)
    if not tokens:
        return []

    out: List[Tuple[str, bool]] = []
    seen: set = set()

    def add(text: str, full: bool) -> None:
        for key, full_flag in ((text, full), (text.replace(" ", "_"), full)):
            key = key.strip()
            if key and key not in seen:
                seen.add(key)
                out.append((key, full_flag))

    full = " ".join(tokens)
    add(full, True)
    try:
        from nltk.corpus import wordnet as wn

        last = tokens[-1]
        for pos in (wn.NOUN, wn.ADJ, wn.VERB):
            morph = wn.morphy(last, pos)
            if morph and morph != last:
                add(" ".join(tokens[:-1] + [morph]), True)
        if len(tokens) > 1:
            # Head fallback: allowed for taxonomy (e.g. wild turkey -> turkey)
            # but explicitly marked non-full so it never creates synonyms or
            # antonym matches across distinct compounds sharing a head.
            head = tokens[-1]
            add(head, False)
            noun_head = wn.morphy(head, wn.NOUN)
            if noun_head and noun_head != head:
                add(noun_head, False)
    except Exception:
        pass
    return out


def _empty_analysis(predicate: str) -> Dict[str, Any]:
    return {
        "predicate": str(predicate),
        "full": normalize_predicate_lemma(predicate),
        "full_tokens": normalize_predicate_lemma(predicate).split(),
        "variants": [],
        "noun_synset": None,
        "noun_from_full": False,
        "noun_variant": None,
        "ancestors": {},
        "full_synset_names": [],
        "adj_synsets": [],
        "verb_synsets": [],
        "antonyms": [],
        "provider": "empty",
    }


def _ancestors_for_synset(synset: Any, *, max_depth: int) -> Dict[str, Dict[str, Any]]:
    """BFS over noun hypernyms, storing the shortest path per ancestor."""
    start = synset.name()
    out: Dict[str, Dict[str, Any]] = {}
    queue: List[Tuple[Any, List[str]]] = [(synset, [start])]
    visited = {start}
    while queue:
        node, path = queue.pop(0)
        depth = len(path) - 1
        if depth >= int(max_depth):
            continue
        parents: List[Any] = []
        try:
            parents.extend(node.hypernyms())
        except Exception:
            pass
        try:
            parents.extend(node.instance_hypernyms())
        except Exception:
            pass
        for parent in parents:
            pname = parent.name()
            if pname in visited:
                continue
            visited.add(pname)
            new_path = path + [pname]
            out[pname] = {"depth": len(new_path) - 1, "path": new_path}
            queue.append((parent, new_path))
    return out


def _lexical_chain_from_fallback(tokens: List[str]) -> Optional[Dict[str, Any]]:
    for candidate in (
        " ".join(tokens),
        tokens[-1] if tokens else "",
    ):
        if candidate in _FALLBACK_LEMMAS:
            return _FALLBACK_LEMMAS[candidate]
    return None


def build_predicate_analysis(
    predicate: str,
    *,
    max_hypernym_depth: int = DEFAULT_MAX_HYPERNYM_DEPTH,
) -> Dict[str, Any]:
    """Resolve one predicate to deterministic primary WordNet concepts."""
    analysis = _empty_analysis(predicate)
    variants = _lemma_variants(predicate)
    analysis["variants"] = [{"lemma": text, "full_phrase": bool(full)} for text, full in variants]
    analysis["full"] = normalize_predicate_lemma(predicate)
    analysis["full_tokens"] = analysis["full"].split()

    try:
        from nltk.corpus import wordnet as wn
    except Exception:
        wn = None  # type: ignore[assignment]

    if wn is not None:
        # Resolve the primary noun synset: prefer full-phrase entries, then
        # the explicit head fallback.  The first WordNet sense is the most
        # frequent sense; we accept only that single primary noun synset.
        noun_synset = None
        noun_variant = None
        noun_from_full = False
        for text, full_phrase in variants:
            try:
                noun_synsets = [s for s in wn.synsets(text) if s.pos() == "n"]
            except Exception:
                noun_synsets = []
            if noun_synsets:
                noun_synset = noun_synsets[0]
                noun_variant = text
                noun_from_full = bool(full_phrase)
                break
        if noun_synset is not None:
            analysis["noun_synset"] = noun_synset.name()
            analysis["noun_from_full"] = bool(noun_from_full)
            analysis["noun_variant"] = noun_variant
            analysis["ancestors"] = _ancestors_for_synset(
                noun_synset, max_depth=max_hypernym_depth
            )

        full_synset_names: List[str] = []
        adj: List[Dict[str, Any]] = []
        verb: List[Dict[str, Any]] = []
        antonyms: List[Dict[str, Any]] = []
        seen_synsets: set = set()
        seen_adj: set = set()
        seen_verb: set = set()
        for text, full_phrase in variants:
            try:
                synsets = wn.synsets(text)
            except Exception:
                synsets = []
            for syn in synsets:
                sname = syn.name()
                if full_phrase and sname not in full_synset_names:
                    full_synset_names.append(sname)
                if syn.pos() in ("a", "s") and sname not in seen_adj:
                    seen_adj.add(sname)
                    adj.append(
                        {
                            "name": sname,
                            "lemmas": [lemma.name() for lemma in syn.lemmas()],
                        }
                    )
                elif syn.pos() == "v" and sname not in seen_verb:
                    seen_verb.add(sname)
                    verb.append(
                        {
                            "name": sname,
                            "lemmas": [lemma.name() for lemma in syn.lemmas()],
                        }
                    )
                if sname in seen_synsets:
                    continue
                seen_synsets.add(sname)
                for lemma in syn.lemmas():
                    try:
                        for ant in lemma.antonyms():
                            ant_syn = ant.synset()
                            antonyms.append(
                                {
                                    "from_synset": sname,
                                    "antonym_lemma": ant.name().replace("_", " "),
                                    "antonym_synset": ant_syn.name()
                                    if ant_syn is not None
                                    else None,
                                }
                            )
                    except Exception:
                        continue
        analysis["full_synset_names"] = full_synset_names
        analysis["adj_synsets"] = adj
        analysis["verb_synsets"] = verb
        analysis["antonyms"] = antonyms
        analysis["provider"] = "nltk.wordnet"
        return analysis

    # Fallback when NLTK is unavailable: tiny built-in deterministic lexicon.
    tokens = analysis["full_tokens"]
    fallback = _lexical_chain_from_fallback(tokens)
    if fallback is not None:
        chain = list(fallback.get("chain") or [])
        if chain:
            analysis["noun_synset"] = f"{chain[0]}.fallback.n.01"
            analysis["noun_from_full"] = True
            analysis["ancestors"] = {
                f"{node}.fallback.n.01": {
                    "depth": i,
                    "path": [f"{x}.fallback.n.01" for x in chain[: i + 1]],
                }
                for i, node in enumerate(chain[1:], start=1)
            }
        if fallback.get("synonyms"):
            syn_name = "syn:" + "|".join(sorted(fallback["synonyms"]))
            analysis["full_synset_names"] = [syn_name]
            analysis["noun_synset"] = syn_name
            analysis["noun_from_full"] = True
        for ant in fallback.get("antonyms") or []:
            analysis["antonyms"].append(
                {
                    "from_synset": f"{tokens[-1]}.fallback.a.01",
                    "antonym_lemma": str(ant),
                    "antonym_synset": None,
                }
            )
            analysis["adj_synsets"].append(
                {"name": f"{tokens[-1]}.fallback.a.01", "lemmas": [tokens[-1]]}
            )
        analysis["provider"] = "builtin_fallback"
    return analysis


def _build_bridge_formula(kind: str, a_pred: str, b_pred: str) -> Dict[str, Any]:
    var = "x"
    left = {"op": "atom1", "pred": str(a_pred), "a": var, "neg": False}
    right = {"op": "atom1", "pred": str(b_pred), "a": var, "neg": False}
    if kind == RELATION_ISA:
        body: Dict[str, Any] = {
            "op": "implies",
            "left": left,
            "right": right,
        }
    elif kind == RELATION_SYNONYM:
        body = {"op": "iff", "left": left, "right": right}
    elif kind == RELATION_DISJOINT:
        body = {
            "op": "not",
            "arg": {"op": "and", "left": left, "right": right},
        }
    else:
        raise ValueError(f"unsupported bridge kind {kind!r}")
    return canonical_node({"op": "forall", "var": var, "body": body})


def _bridge_signature(kind: str, a_pred: str, b_pred: str) -> str:
    return f"{kind}:{a_pred}->{b_pred}"


def _make_bridge(
    kind: str,
    a_pred: str,
    b_pred: str,
    *,
    relation: str,
    synset: Optional[str] = None,
    path: Optional[Sequence[str]] = None,
    details: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "kind": kind,
        "a": str(a_pred),
        "b": str(b_pred),
        "relation": str(relation),
        "synset": synset,
        "path": list(path or []),
        "details": dict(details or {}),
        "signature": _bridge_signature(kind, a_pred, b_pred),
        "formula": _build_bridge_formula(kind, a_pred, b_pred),
    }


def _is_suffix_tokens(longer: Sequence[str], shorter: Sequence[str]) -> bool:
    return bool(shorter) and len(longer) > len(shorter) and list(longer[-len(shorter) :]) == list(shorter)


def _noun_ancestor_depths(analysis: Mapping[str, Any], max_depth: int) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for name, info in (analysis.get("ancestors") or {}).items():
        try:
            depth = int(info.get("depth", 0))
        except Exception:
            continue
        if 0 < depth <= int(max_depth):
            out[str(name)] = depth
    return out


def pair_relations(
    a_pred: str,
    b_pred: str,
    analysis_a: Mapping[str, Any],
    analysis_b: Mapping[str, Any],
    *,
    sibling_max_depth: int = DEFAULT_SIBLING_MAX_DEPTH,
) -> List[Dict[str, Any]]:
    """Compute deterministic strict WordNet relations between two predicates."""
    if str(a_pred) == str(b_pred):
        return []
    full_a = str(analysis_a.get("full") or "")
    full_b = str(analysis_b.get("full") or "")
    tokens_a = list(analysis_a.get("full_tokens") or [])
    tokens_b = list(analysis_b.get("full_tokens") or [])
    if not full_a or not full_b:
        return []

    relations: List[Dict[str, Any]] = []
    seen_signatures: set = set()

    def add(kind: str, first: str, second: str, **kwargs: Any) -> None:
        sig = _bridge_signature(kind, first, second)
        if sig in seen_signatures:
            return
        seen_signatures.add(sig)
        relations.append(_make_bridge(kind, first, second, **kwargs))

    # 1) Synonyms: exact normalized lemma, or shared full-phrase synset.
    if full_a == full_b:
        add(
            RELATION_SYNONYM,
            a_pred,
            b_pred,
            relation="same_normalized_lemma",
            details={"lemma": full_a},
        )
    elif (
        analysis_a.get("noun_synset")
        and analysis_a.get("noun_synset") == analysis_b.get("noun_synset")
        and analysis_a.get("noun_from_full")
        and analysis_b.get("noun_from_full")
    ):
        add(
            RELATION_SYNONYM,
            a_pred,
            b_pred,
            relation="shared_primary_noun_synset",
            synset=str(analysis_a["noun_synset"]),
        )
    elif analysis_a.get("full_synset_names") and analysis_b.get("full_synset_names"):
        shared = sorted(
            set(analysis_a["full_synset_names"])
            & set(analysis_b["full_synset_names"])
        )
        if shared:
            add(
                RELATION_SYNONYM,
                a_pred,
                b_pred,
                relation="shared_full_phrase_synset",
                synset=str(shared[0]),
            )

    # 2) Antonyms (strict WordNet lemma-level antonym links).
    lemma_names_b = {full_b, " ".join(tokens_b)}
    lemma_names_a = {full_a, " ".join(tokens_a)}
    ant_match = None
    for ant in analysis_a.get("antonyms") or []:
        candidate = str(ant.get("antonym_lemma") or "").strip().casefold()
        if candidate and candidate in {x.casefold() for x in lemma_names_b}:
            ant_match = {
                "direction": "a_to_b",
                "from_synset": ant.get("from_synset"),
                "antonym_lemma": ant.get("antonym_lemma"),
            }
            break
    if ant_match is None:
        for ant in analysis_b.get("antonyms") or []:
            candidate = str(ant.get("antonym_lemma") or "").strip().casefold()
            if candidate and candidate in {x.casefold() for x in lemma_names_a}:
                ant_match = {
                    "direction": "b_to_a",
                    "from_synset": ant.get("from_synset"),
                    "antonym_lemma": ant.get("antonym_lemma"),
                }
                break
    if ant_match is not None:
        add(
            RELATION_DISJOINT,
            a_pred,
            b_pred,
            relation="antonym",
            details=ant_match,
        )

    # 3) Taxonomic IsA links from primary noun hypernym paths.
    a_syn = analysis_a.get("noun_synset")
    b_syn = analysis_b.get("noun_synset")
    ancestor_a = analysis_a.get("ancestors") or {}
    ancestor_b = analysis_b.get("ancestors") or {}
    ancestor_relation = False
    if a_syn and b_syn and str(a_syn) != str(b_syn):
        if str(b_syn) in ancestor_a:
            info = ancestor_a[str(b_syn)]
            add(
                RELATION_ISA,
                a_pred,
                b_pred,
                relation="hypernym",
                synset=str(b_syn),
                path=info.get("path") or [],
                details={
                    "depth": int(info.get("depth", 0)),
                    "source": "wordnet_hypernym",
                },
            )
            ancestor_relation = True
        elif str(a_syn) in ancestor_b:
            info = ancestor_b[str(a_syn)]
            add(
                RELATION_ISA,
                b_pred,
                a_pred,
                relation="hypernym",
                synset=str(a_syn),
                path=info.get("path") or [],
                details={
                    "depth": int(info.get("depth", 0)),
                    "source": "wordnet_hypernym",
                },
            )
            ancestor_relation = True

    # Strict lexical compound head: queen bee -> bee, wild turkey -> turkey.
    if a_syn and b_syn:
        if _is_suffix_tokens(tokens_a, tokens_b):
            add(
                RELATION_ISA,
                a_pred,
                b_pred,
                relation="lexical_compound_head",
                synset=str(b_syn),
                path=[tokens_a, tokens_b],
                details={"source": "lexical_head"},
            )
            ancestor_relation = True
        elif _is_suffix_tokens(tokens_b, tokens_a):
            add(
                RELATION_ISA,
                b_pred,
                a_pred,
                relation="lexical_compound_head",
                synset=str(a_syn),
                path=[tokens_b, tokens_a],
                details={"source": "lexical_head"},
            )
            ancestor_relation = True

    # 4) Mutual exclusion for strict coordinate siblings (or antonyms).
    has_disjoint_already = any(
        rel["kind"] == RELATION_DISJOINT for rel in relations
    )
    has_synonym = any(rel["kind"] == RELATION_SYNONYM for rel in relations)
    if not has_disjoint_already and not has_synonym and not ancestor_relation:
        # Avoid false sibling exclusion when the phrases share a head noun
        # or one is a lexical compound of the other (bile duct cancer /
        # severe cancer, queen bee / bee).
        shared_head = bool(tokens_a and tokens_b and tokens_a[-1] == tokens_b[-1])
        lexical_overlap = shared_head or _is_suffix_tokens(
            tokens_a, tokens_b
        ) or _is_suffix_tokens(tokens_b, tokens_a)
        if a_syn and b_syn and not lexical_overlap:
            depths_a = _noun_ancestor_depths(analysis_a, sibling_max_depth)
            depths_b = _noun_ancestor_depths(analysis_b, sibling_max_depth)
            common = sorted(set(depths_a) & set(depths_b))
            if common:
                best = min(
                    common,
                    key=lambda name: (
                        depths_a[name] + depths_b[name],
                        max(depths_a[name], depths_b[name]),
                        name,
                    ),
                )
                total = depths_a[best] + depths_b[best]
                if (
                    depths_a[best] >= 1
                    and depths_b[best] >= 1
                    and max(depths_a[best], depths_b[best]) <= sibling_max_depth
                    and total <= 2 * sibling_max_depth
                ):
                    add(
                        RELATION_DISJOINT,
                        a_pred,
                        b_pred,
                        relation="coordinate_siblings",
                        synset=best,
                        details={
                            "lca": best,
                            "depth_a": int(depths_a[best]),
                            "depth_b": int(depths_b[best]),
                        },
                    )

    order = {RELATION_ISA: 0, RELATION_SYNONYM: 1, RELATION_DISJOINT: 2}
    relations.sort(key=lambda r: (order.get(r["kind"], 9), r["signature"]))
    return relations


class WordNetKnowledgeTool(SymbolicTool):
    """``onb.tool.v1`` deterministic WordNet knowledge-bridge proposer."""

    name = "onb_wordnet_bridges"

    def __init__(
        self,
        *,
        sqlite_path: Optional[str | Path] = None,
        max_bridges_per_story: int = DEFAULT_MAX_BRIDGES_PER_STORY,
        max_hypernym_depth: int = DEFAULT_MAX_HYPERNYM_DEPTH,
        sibling_max_depth: int = DEFAULT_SIBLING_MAX_DEPTH,
    ) -> None:
        self.sqlite_path = str(sqlite_path) if sqlite_path else None
        self.max_bridges_per_story = max(
            0, min(int(max_bridges_per_story), HARD_MAX_BRIDGES_PER_STORY)
        )
        self.max_hypernym_depth = max(1, int(max_hypernym_depth))
        self.sibling_max_depth = max(
            1, min(int(sibling_max_depth), DEFAULT_SIBLING_MAX_DEPTH)
        )
        self._analysis_mem: Dict[str, Dict[str, Any]] = {}
        self._pair_mem: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        self._conn: Optional[sqlite3.Connection] = None
        if self.sqlite_path:
            self._init_sqlite(self.sqlite_path)

    # ------------------------------------------------------------ sqlite cache
    def _init_sqlite(self, path: str) -> None:
        db = Path(path)
        db.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db))
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS wordnet_predicates (
                predicate TEXT PRIMARY KEY,
                analysis_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS wordnet_pair_relations (
                predicate_a TEXT NOT NULL,
                predicate_b TEXT NOT NULL,
                relations_json TEXT NOT NULL,
                PRIMARY KEY (predicate_a, predicate_b)
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _analysis(self, predicate: str) -> Dict[str, Any]:
        key = str(predicate)
        if key in self._analysis_mem:
            return self._analysis_mem[key]
        if self._conn is not None:
            row = self._conn.execute(
                "SELECT analysis_json FROM wordnet_predicates WHERE predicate = ?",
                (key,),
            ).fetchone()
            if row is not None:
                data = json.loads(str(row[0]))
                self._analysis_mem[key] = data
                return data
        data = build_predicate_analysis(
            key, max_hypernym_depth=self.max_hypernym_depth
        )
        self._analysis_mem[key] = data
        if self._conn is not None:
            self._conn.execute(
                "INSERT OR REPLACE INTO wordnet_predicates(predicate, analysis_json) "
                "VALUES (?, ?)",
                (key, json.dumps(data, separators=(",", ":"))),
            )
            self._conn.commit()
        return data

    def _pair(self, a_pred: str, b_pred: str) -> List[Dict[str, Any]]:
        a_pred, b_pred = str(a_pred), str(b_pred)
        key = (a_pred, b_pred) if a_pred <= b_pred else (b_pred, a_pred)
        if key in self._pair_mem:
            return self._pair_mem[key]
        if self._conn is not None:
            row = self._conn.execute(
                "SELECT relations_json FROM wordnet_pair_relations "
                "WHERE predicate_a = ? AND predicate_b = ?",
                key,
            ).fetchone()
            if row is not None:
                data = json.loads(str(row[0]))
                if a_pred != key[0]:
                    data = [_flip_relation(r) for r in data]
                self._pair_mem[key] = data
                return data
        rels = pair_relations(
            key[0],
            key[1],
            self._analysis(key[0]),
            self._analysis(key[1]),
            sibling_max_depth=self.sibling_max_depth,
        )
        self._pair_mem[key] = rels
        if self._conn is not None:
            self._conn.execute(
                "INSERT OR REPLACE INTO wordnet_pair_relations"
                "(predicate_a, predicate_b, relations_json) VALUES (?, ?, ?)",
                (key[0], key[1], json.dumps(rels, separators=(",", ":"))),
            )
            self._conn.commit()
        if a_pred != key[0]:
            return [_flip_relation(r) for r in rels]
        return rels

    # ------------------------------------------------------------- predicates
    @staticmethod
    def _unary_predicates(predicates: Any) -> List[str]:
        if isinstance(predicates, Mapping):
            out = []
            for name, arity in predicates.items():
                if isinstance(arity, Mapping):
                    arity = arity.get("arity", 1)
                try:
                    if int(arity) == 1:
                        out.append(str(name))
                except Exception:
                    continue
            return sorted(set(out))
        out = []
        for item in predicates or []:
            if isinstance(item, Mapping):
                name = str(item.get("name", ""))
                try:
                    arity = int(item.get("arity", 1))
                except Exception:
                    arity = 1
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                name, arity = str(item[0]), int(item[1])
            else:
                name, arity = str(item), 1
            if name and int(arity) == 1:
                out.append(name)
        return sorted(set(out))

    def candidate_bridges(
        self, predicates: Any, *, max_candidates: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        unary = self._unary_predicates(predicates)
        candidates: List[Dict[str, Any]] = []
        for a_pred, b_pred in itertools.combinations(unary, 2):
            for rel in self._pair(a_pred, b_pred):
                candidates.append(dict(rel))
        order = {RELATION_ISA: 0, RELATION_SYNONYM: 1, RELATION_DISJOINT: 2}
        candidates.sort(key=lambda r: (order.get(r["kind"], 9), r["signature"]))
        if max_candidates is not None:
            candidates = candidates[: max(0, int(max_candidates))]
        return candidates

    def invoke(
        self,
        payload: Any,
        *,
        context: Optional[Mapping[str, Any]] = None,
    ) -> ToolOutcome:
        if not isinstance(payload, Mapping):
            raise TypeError("WordNetKnowledgeTool payload must be a mapping")
        t0 = time.perf_counter()
        predicates = payload.get("predicates")
        if predicates is None:
            vocab = payload.get("vocab") or {}
            predicates = vocab.get("predicates") or []
        max_candidates = payload.get("max_candidates")
        candidates = self.candidate_bridges(
            predicates,
            max_candidates=int(max_candidates) if max_candidates is not None else None,
        )
        facts: Dict[str, Any] = {
            "schema": KNOWLEDGE_TOOL_SCHEMA,
            "candidates": candidates,
            "candidate_count": len(candidates),
            "max_bridges_per_story": int(self.max_bridges_per_story),
            "filtered": False,
            "bridges": [],
            "rejected": [],
        }
        if "premises" in payload:
            filter_result = BridgeConsistencyFilter(
                max_bridges_per_story=self.max_bridges_per_story
            ).filter(
                story_id=str(payload.get("story_id", "story")),
                premises=list(payload.get("premises") or []),
                vocab=payload.get("vocab") or {},
                candidates=candidates,
                policy_path=payload.get("policy_path"),
            )
            facts.update(
                {
                    "filtered": True,
                    "bridges": filter_result["accepted"],
                    "rejected": filter_result["rejected"],
                    "accepted_count": filter_result["accepted_count"],
                    "rejected_count": filter_result["rejected_count"],
                    "capped_count": filter_result["capped_count"],
                    "rollback_events": filter_result["rollback_events"],
                }
            )
            status = "ok" if filter_result.get("premises_consistent") else "inconsistent_premises"
            if not filter_result.get("premises_consistent"):
                status = STATUS_INCONSISTENT_PREMISES
        else:
            status = "ok"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        provider = "unknown"
        if candidates:
            provider = str(self._analysis(str(candidates[0]["a"])).get("provider", "unknown"))
        return ToolOutcome(
            status=status,
            blame_ids=(),
            facts_json=facts,
            diagnostics={
                "schema": KNOWLEDGE_TOOL_SCHEMA,
                "elapsed_ms": round(elapsed_ms, 3),
                "provider": provider,
                "n_predicates": len(self._unary_predicates(predicates)),
            },
        )


def _flip_relation(relation: Mapping[str, Any]) -> Dict[str, Any]:
    flipped = dict(relation)
    if relation.get("kind") == RELATION_ISA:
        a_pred, b_pred = str(flipped.get("a")), str(flipped.get("b"))
        flipped["a"], flipped["b"] = b_pred, a_pred
        flipped["formula"] = _build_bridge_formula(RELATION_ISA, b_pred, a_pred)
        flipped["signature"] = _bridge_signature(RELATION_ISA, b_pred, a_pred)
    return flipped


class BridgeConsistencyFilter:
    """Incremental non-destructive bridge filter over ``onb.blackboard.v1``.

    Each candidate bridge is tested against the saved premises (plus already
    accepted bridges) with :func:`onb_swarm.fol_compiler.solve_fol`.  Accepted
    snapshots are committed through :class:`onb.blackboard.SQLiteGovernor`
    with ``rollback_on_regress=True`` and
    :func:`onb_swarm.fol_loop.fol_consistency_validator`, so a bridge that
    causes ``inconsistent_premises`` is rolled back and cannot alter the
    committed facts.  Injected bridges are capped at ``<= 8`` per story.
    """

    def __init__(
        self,
        *,
        max_bridges_per_story: int = DEFAULT_MAX_BRIDGES_PER_STORY,
        governor_path: str | Path = ":memory:",
    ) -> None:
        self.max_bridges_per_story = max(
            0, min(int(max_bridges_per_story), HARD_MAX_BRIDGES_PER_STORY)
        )
        self.governor_path = str(governor_path)

    def filter(
        self,
        *,
        story_id: str,
        premises: Sequence[Mapping[str, Any]],
        vocab: Mapping[str, Any],
        candidates: Sequence[Mapping[str, Any]],
        policy_path: Optional[str | Path] = None,
        conclusion: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        premises = [canonical_node(p) for p in premises]
        job_id = f"wordnet_bridges_story_{story_id}"
        governor = SQLiteGovernor(
            self.governor_path,
            max_hops=max(1, len(candidates) + 1),
            rollback_on_regress=True,
        )
        accepted: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []
        rollback_events = 0
        capped_count = 0
        premises_consistent = True
        try:
            governor.begin_job(
                job_id,
                kind="folio_wordnet_bridges",
                payload={"story_id": str(story_id), "max_bridges": self.max_bridges_per_story},
                max_hops=max(1, len(candidates) + 1),
            )
            # Verify base premises are consistent before accepting any bridge.
            if premises:
                probe_conclusion = conclusion if conclusion is not None else premises[0]
                base_res = solve_fol(
                    list(premises),
                    probe_conclusion,
                    vocab,
                    policy_path=policy_path,
                )
                base_status = str(base_res.get("status"))
                base_cons = str(base_res.get("consistency_status") or "")
                premises_consistent = not (
                    base_status == STATUS_INCONSISTENT_PREMISES
                    or base_cons == "unsat"
                )
            governor.commit_facts(
                job_id,
                {
                    "story_id": str(story_id),
                    "bridges": [],
                    "status": STATUS_CONSISTENT if premises_consistent else STATUS_INCONSISTENT_PREMISES,
                },
                validator=fol_consistency_validator,
            )
            if not premises_consistent:
                for cand in candidates:
                    rejected.append(
                        {
                            "signature": str(cand.get("signature")),
                            "reason": STATUS_INCONSISTENT_PREMISES,
                            "details": "base_premises_inconsistent",
                        }
                    )
                governor.finish_job(job_id, status="done")
                return {
                    "accepted": [],
                    "rejected": rejected,
                    "accepted_count": 0,
                    "rejected_count": len(rejected),
                    "capped_count": 0,
                    "rollback_events": 0,
                    "premises_consistent": False,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }

            for idx, cand in enumerate(candidates):
                sig = str(cand.get("signature") or cand.get("kind"))
                if len(accepted) >= self.max_bridges_per_story:
                    capped_count += 1
                    rejected.append(
                        {
                            "signature": sig,
                            "reason": "max_bridges_cap",
                        }
                    )
                    continue
                formula = cand.get("formula")
                if not isinstance(formula, Mapping):
                    rejected.append({"signature": sig, "reason": "missing_formula"})
                    governor.record_attempt(
                        job_id,
                        hop=idx + 1,
                        patch={"signature": sig},
                        status="invalid_candidate",
                        accepted=False,
                    )
                    continue
                formula_node = canonical_node(formula)
                gate = sanity_gate(formula_node, vocab)
                if not gate["ok"]:
                    rejected.append(
                        {
                            "signature": sig,
                            "reason": STATUS_SANITY_REJECTED,
                            "errors": gate.get("errors") or [],
                        }
                    )
                    governor.record_attempt(
                        job_id,
                        hop=idx + 1,
                        patch={"signature": sig, "formula": formula_node},
                        status="sanity_rejected",
                        accepted=False,
                    )
                    continue
                trial_premises = list(premises) + [
                    canonical_node(b["formula"]) for b in accepted
                ] + [formula_node]
                trial_conclusion = conclusion if conclusion is not None else formula_node
                result = solve_fol(
                    trial_premises,
                    trial_conclusion,
                    vocab,
                    policy_path=policy_path,
                )
                status = str(result.get("status"))
                cons = str(result.get("consistency_status") or "")
                if status == STATUS_INCONSISTENT_PREMISES or cons == "unsat":
                    candidate_status = STATUS_INCONSISTENT_PREMISES
                elif status == STATUS_SOLVER_UNKNOWN and cons != "sat":
                    candidate_status = STATUS_SOLVER_UNKNOWN
                elif status == STATUS_SANITY_REJECTED:
                    candidate_status = STATUS_SANITY_REJECTED
                else:
                    candidate_status = STATUS_CONSISTENT
                candidate_facts = {
                    "story_id": str(story_id),
                    "bridges": [dict(b) for b in accepted] + [dict(cand)],
                    "status": candidate_status,
                }
                commit = governor.commit_facts(
                    job_id,
                    candidate_facts,
                    validator=fol_consistency_validator,
                )
                if commit.committed and candidate_status == STATUS_CONSISTENT:
                    accepted.append(dict(cand))
                    governor.record_attempt(
                        job_id,
                        hop=idx + 1,
                        patch={"signature": sig, "formula": formula_node},
                        status="accepted",
                        accepted=True,
                    )
                else:
                    if commit.rolled_back:
                        rollback_events += 1
                    rejected.append(
                        {
                            "signature": sig,
                            "reason": candidate_status
                            if candidate_status != STATUS_CONSISTENT
                            else str(commit.reason or "rollback"),
                        }
                    )
                    governor.record_attempt(
                        job_id,
                        hop=idx + 1,
                        patch={"signature": sig, "formula": formula_node},
                        status="rolled_back" if commit.rolled_back else candidate_status,
                        accepted=False,
                        diagnostic={
                            "solver_status": status,
                            "consistency_status": cons,
                        },
                    )
            governor.finish_job(job_id, status="done")
            current = governor.current_facts(job_id)
            current_bridges = list(current.get("bridges") or [])
            if len(current_bridges) != len(accepted):
                raise RuntimeError("governor committed bridge state drifted from filter")
        finally:
            try:
                governor.close()
            except Exception:
                pass
        return {
            "accepted": accepted,
            "rejected": rejected,
            "accepted_count": len(accepted),
            "rejected_count": len(rejected),
            "capped_count": capped_count,
            "rollback_events": rollback_events,
            "premises_consistent": bool(premises_consistent),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }


def collect_unary_predicates_from_asts(
    asts: Iterable[Optional[Mapping[str, Any]]],
) -> Dict[str, int]:
    """Collect unary predicate arities from parsed ASTs, skipping conflicts."""
    from .fol_compiler import atom_parts, is_atom_op

    arities: Dict[str, int] = {}
    conflicts: set = set()

    def walk(node: Any) -> None:
        if not isinstance(node, Mapping):
            return
        if is_atom_op(node.get("op")):
            pred, args, _neg = atom_parts(node)
            pred = str(pred)
            arity = len(args)
            if pred in arities and arities[pred] != arity:
                conflicts.add(pred)
            else:
                arities[pred] = arity
        for key in ("arg", "left", "right", "body"):
            walk(node.get(key))

    for ast in asts:
        if ast is not None:
            walk(ast)
    return {
        name: arity
        for name, arity in sorted(arities.items())
        if name not in conflicts and int(arity) == 1
    }


__all__ = [
    "KNOWLEDGE_TOOL_SCHEMA",
    "KNOWLEDGE_FILTER_SCHEMA",
    "HARD_MAX_BRIDGES_PER_STORY",
    "DEFAULT_MAX_BRIDGES_PER_STORY",
    "RELATION_ISA",
    "RELATION_SYNONYM",
    "RELATION_DISJOINT",
    "WordNetKnowledgeTool",
    "BridgeConsistencyFilter",
    "build_predicate_analysis",
    "pair_relations",
    "normalize_predicate_lemma",
    "split_identifier",
    "collect_unary_predicates_from_asts",
]
