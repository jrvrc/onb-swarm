#!/usr/bin/env python3
"""Live CPU-only ZebraLogic smoke against the zero-fork C++ ``onb-server``.

The runner:

* launches ``open-neural-bus.cpp/build/onb-server`` as a managed subprocess
  (guaranteed terminate/kill cleanup, peak-RSS sampled from ``/proc``);
* first checks one IDLE request and one SECURITY_OVERRIDE probe request;
* loads a real ZebraLogicBench split from the repo/sibling local split JSON
  (or reconstructs deterministic first-N puzzles from the saved cases artifact);
* runs Parser A per-clue translation with real dynamic ordered GBNF, a real Z3
  QF_LIA oracle, and the SQLite pheromone/rollback governor from
  ``onb_swarm.pheromone`` through ``onb_swarm.orchestrator.run_swarm_puzzle``;
* if ``parser_b`` and ``verifier`` cartridges are present, also runs the full
  multi-role loop (Inverse Verifier, frozen-host Rewriter, Parser B, rollback).

Every metric is measured from the live HTTP responses and written to JSON.
The script is CPU-only: no GPU, no Modal, and no paid API calls.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from onb_swarm.cpp_backend import CppServerBackend  # noqa: E402
from onb_swarm.gbnf import build_zebralogic_gbnf  # noqa: E402
from onb_swarm.orchestrator import PuzzleSpec, run_swarm_puzzle  # noqa: E402
from onb_swarm.pheromone import (  # noqa: E402
    CluePheromoneBoard,
    STATUS_MULTI_SAT,
    STATUS_UNIQUE_SAT,
    STATUS_UNSAT,
    strict_entailment_validator,
)

SMOKE_SCHEMA = "onb.zebralogic_cpp_smoke.v1"
SELECTION_SEED = 20261224
SMOKE25_SELECTION_RULE = (
    "1-per-size (2x2..6x6, 25 sizes) = lexicographically first puzzle_id per size"
)

# Qwen2.5-Instruct ChatML template (identical to tokenizer.apply_chat_template
# with one user message and add_generation_prompt=True).
QWEN_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
CHAT_PREFIX = "<|im_start|>system\n" + QWEN_SYSTEM + "<|im_end|>\n<|im_start|>user\n"
CHAT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"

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

TRANSLATION_OPS = (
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
BINARY_OPS = (
    SAME_ENTITY,
    NOT_SAME_ENTITY,
    ADJACENT,
    ANYWHERE_LEFT_OF,
    ANYWHERE_RIGHT_OF,
    IMMEDIATELY_LEFT_OF,
    IMMEDIATELY_RIGHT_OF,
)
POSITION_OPS = (AT_HOUSE_1_BASED, NOT_AT_HOUSE_1_BASED)
DISTANCE_OPS = (DISTANCE_EQ,)
CANONICAL_TO_TRANSLATION = {
    "eq": SAME_ENTITY,
    "neq": NOT_SAME_ENTITY,
    "adjacent": ADJACENT,
    "left_of": ANYWHERE_LEFT_OF,
    "right_of": ANYWHERE_RIGHT_OF,
    "immediately_left_of": IMMEDIATELY_LEFT_OF,
    "immediately_right_of": IMMEDIATELY_RIGHT_OF,
    "distance_eq": DISTANCE_EQ,
    "pos_eq": AT_HOUSE_1_BASED,
    "pos_neq": NOT_AT_HOUSE_1_BASED,
}
VERIFIER_GBNF = 'root ::= "YES" | "NO"\n'
VERIFIER_TAU_FLAG = 0.679178699175393
VERIFIER_YES_TOKEN_ID = 14004
VERIFIER_NO_TOKEN_ID = 8996


def render_chat_prompt(prompt: str) -> str:
    return CHAT_PREFIX + str(prompt) + CHAT_SUFFIX


def _norm_text(text: Any) -> str:
    return " ".join(str(text or "").strip().casefold().split())


def _norm_key(text: Any) -> str:
    return re.sub(r"[\s\-]+", "_", _norm_text(text))


@dataclass(frozen=True)
class CategorySpec:
    name: str
    display_name: str
    values: Tuple[str, ...]


@dataclass(frozen=True)
class ZebraHeader:
    puzzle_id: str
    num_positions: int
    categories: Tuple[CategorySpec, ...]
    clues: Tuple[str, ...]
    solution_table: Tuple[Dict[str, Any], ...] = ()

    def entity_mode(self) -> str:
        vals = [v for c in self.categories for v in c.values]
        keys = [_norm_key(v) for v in vals]
        if len(keys) == len(set(keys)) and all(":" not in v and "=" not in v for v in vals):
            return "value"
        return "pair"

    def entity_pairs(self) -> List[str]:
        return [f"{c.display_name}:{v}" for c in self.categories for v in c.values]

    def entity_strings(self) -> List[str]:
        if self.entity_mode() == "value":
            return [v for c in self.categories for v in c.values]
        return self.entity_pairs()

    def entity_map(self) -> Dict[str, Tuple[str, str]]:
        out: Dict[str, Tuple[str, str]] = {}
        if self.entity_mode() == "value":
            for cat in self.categories:
                for value in cat.values:
                    out[str(value)] = (cat.name, str(value))
        else:
            for cat in self.categories:
                for value in cat.values:
                    out[f"{cat.display_name}:{value}"] = (cat.name, str(value))
        return out

    def display_for(self, canonical_name: str) -> str:
        for cat in self.categories:
            if cat.name == canonical_name:
                return cat.display_name
        return canonical_name

    def format_entity(self, canonical_name: str, value: str) -> str:
        if self.entity_mode() == "value":
            return str(value)
        return f"{self.display_for(canonical_name)}:{value}"

    def cid_for_clue(self, clue: str) -> Optional[int]:
        needle = _norm_text(clue)
        for idx, candidate in enumerate(self.clues, 1):
            if _norm_text(candidate) == needle:
                return idx
        return None

    def size_label(self) -> str:
        return f"{self.num_positions}x{len(self.categories)}"


# ---------------------------------------------------------------------------
# Split loading
# ---------------------------------------------------------------------------


def _parse_structured_prompt_header(
    prompt: str,
    record: Mapping[str, Any],
) -> Tuple[int, List[CategorySpec], List[str]]:
    text = str(prompt or "")
    m_pos = re.search(
        r"puzzle\s+with\s+(\d+)\s+positions\s+numbered\s+1\s+to\s+(\d+)",
        text,
        flags=re.I,
    )
    num_positions = int(m_pos.group(1)) if m_pos else int(record.get("num_positions", 0))
    lines = text.splitlines()
    cats: List[Tuple[str, List[str]]] = []
    clues: List[str] = []
    in_clues = False
    for line in lines:
        stripped = line.strip()
        if _norm_text(stripped).rstrip(":") == "clues":
            in_clues = True
            continue
        if not in_clues:
            m_cat = re.match(r"^\s*-\s*([A-Za-z][A-Za-z0-9_ ]*?)\s*:\s*(.+?)\s*$", line)
            if m_cat:
                vals = [v.strip() for v in m_cat.group(2).split(",") if v.strip()]
                if vals:
                    cats.append((m_cat.group(1).strip(), vals))
            continue
        m_clue = re.match(r"^\s*(?:\[(\d+)\]|(\d+)\.)\s+(.*\S)\s*$", line)
        if m_clue:
            clues.append(m_clue.group(3).strip())

    canonical_cats = list(record.get("categories") or [])
    if not num_positions and canonical_cats:
        num_positions = len(canonical_cats[0].get("values", []))
    if len(cats) != len(canonical_cats):
        # Fall back to the split record's canonical category table.
        display_names = list(record.get("category_display_names") or [])
        if len(display_names) != len(canonical_cats):
            display_names = [str(c["name"]) for c in canonical_cats]
        cats = [
            (str(display_names[i]), [str(v) for v in c["values"]])
            for i, c in enumerate(canonical_cats)
        ]
    categories: List[CategorySpec] = []
    for i, (label, values) in enumerate(cats):
        canonical = _norm_key(label)
        if canonical_cats and i < len(canonical_cats):
            rec_name = str(canonical_cats[i].get("name", canonical))
            if rec_name:
                canonical = rec_name
        categories.append(
            CategorySpec(name=canonical, display_name=label, values=tuple(values))
        )
    if not clues:
        clues = [str(c) for c in (record.get("clues") or [])]
    if not clues and record.get("constraints"):
        clues = [str(c.get("source_clue", "")) for c in record["constraints"]]
    return int(num_positions), categories, clues


def _record_to_zebra(record: Mapping[str, Any]) -> ZebraHeader:
    num_positions, categories, clues = _parse_structured_prompt_header(
        str(record.get("prompt", "")), record
    )
    sol = tuple(dict(row) for row in (record.get("solution_table") or []))
    return ZebraHeader(
        puzzle_id=str(record.get("puzzle_id") or record.get("id") or "puzzle"),
        num_positions=int(num_positions),
        categories=tuple(categories),
        clues=tuple(clues),
        solution_table=sol,
    )


def _case_record_to_split_record(case: Mapping[str, Any]) -> Dict[str, Any]:
    arm2 = case.get("arm2_matched_parser_a_best_of_n") or case.get("arm2") or {}
    solution_table = list(arm2.get("solution_table") or [])
    if not solution_table:
        raise ValueError(f"saved case {case.get('puzzle_id')} lacks solution_table")
    cat_names: List[str] = []
    for key in solution_table[0].keys():
        if str(key) != "position" and str(key) not in cat_names:
            cat_names.append(str(key))
    categories = []
    for name in cat_names:
        vals: List[str] = []
        for row in solution_table:
            value = str(row.get(name))
            if value not in vals:
                vals.append(value)
        categories.append({"name": name, "values": vals})
    size = str(case.get("size") or f"{case.get('num_positions')}x{case.get('num_categories')}")
    m = re.match(r"(\d+)x(\d+)", size)
    n_pos = int(m.group(1)) if m else int(case.get("num_positions", 0))
    outcomes = list(arm2.get("clue_outcomes") or [])
    outcomes.sort(key=lambda r: int(r.get("cid", 0)))
    clues = [str(r.get("clue", "")) for r in outcomes]
    constraints = []
    for row in outcomes:
        gold_nodes = row.get("gold_nodes") or []
        if not gold_nodes:
            continue
        node = dict(gold_nodes[0])
        constraints.append({
            "source_clue": str(row.get("clue", "")),
            "op": str(node.get("op")),
            "a": node.get("a"),
            **({"b": node.get("b")} if "b" in node else {}),
            **({"k": node.get("k")} if "k" in node else {}),
        })
    display_names = [c["name"] for c in categories]
    prompt_lines = [
        f"ZebraLogic puzzle with {n_pos} positions numbered 1 to {n_pos}.",
        f"There are {len(categories)} categories. Every category uses each of its {n_pos} values exactly once:",
    ]
    for cat, disp in zip(categories, display_names):
        prompt_lines.append(f"- {disp}: {', '.join(cat['values'])}")
    prompt_lines.append("Clues:")
    for i, clue in enumerate(clues, 1):
        prompt_lines.append(f"[{i}] {clue}")
    prompt_lines.append(
        "Find the unique assignment and return the value for every category at each position."
    )
    return {
        "puzzle_id": str(case.get("puzzle_id")),
        "size_label": size,
        "num_positions": n_pos,
        "num_categories": len(categories),
        "categories": categories,
        "category_display_names": display_names,
        "clues": clues,
        "constraints": constraints,
        "prompt": "\n".join(prompt_lines),
        "solution_table": solution_table,
        "entity_mode": str(case.get("entity_mode", "value")),
    }


def _locate_split_json(explicit: Optional[str | Path]) -> Optional[Path]:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"split JSON not found: {path}")
        return path
    candidates = [
        REPO_ROOT / "experiments/zebralogic_swarm/eval/zebralogic1000_split.json",
        REPO_ROOT / "experiments/zebralogic_swarm/eval/zebralogic100_split.json",
        REPO_ROOT / "experiments/zebralogic_swarm/artifacts/zebralogic1000_split.json",
        REPO_ROOT / "experiments/zebralogic_swarm/artifacts/zebralogic100_split.json",
        REPO_ROOT.parent
        / "open-neural-bus/examples/logic_copilot/eval/zebralogic1000_split.json",
        REPO_ROOT.parent
        / "open-neural-bus/examples/logic_copilot/eval/zebralogic100_split.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_records(split_json: Optional[str | Path]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    path = _locate_split_json(split_json)
    if path is not None:
        data = json.loads(path.read_text(encoding="utf-8"))
        records = list(data.get("puzzles") or data)
        info = {
            "source": str(path),
            "source_kind": "split_json",
            "split_schema": data.get("schema") if isinstance(data, dict) else None,
            "split_seed": data.get("seed") if isinstance(data, dict) else None,
        }
        return records, info
    cases_path = (
        REPO_ROOT
        / "experiments/zebralogic_swarm/artifacts/swarm_zebralogic1000_modal.cases.jsonl"
    )
    if not cases_path.is_file():
        raise FileNotFoundError(
            "no local ZebraLogic split JSON or saved cases artifact found"
        )
    records = []
    for line in cases_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
        try:
            records.append(_case_record_to_split_record(case))
        except Exception:
            continue
    info = {
        "source": str(cases_path),
        "source_kind": "saved_cases_reconstruction",
        "split_schema": "onb.zebralogic100_split.v1",
        "split_seed": None,
    }
    return records, info


def select_records(
    records: Sequence[Mapping[str, Any]],
    *,
    limit: int,
    selection: str = "stratified",
    seed: int = SELECTION_SEED,
) -> Tuple[List[Mapping[str, Any]], str]:
    if limit <= 0:
        raise ValueError("--limit must be positive")
    if selection == "first":
        ordered = sorted(records, key=lambda r: str(r.get("puzzle_id") or r.get("id")))
        return list(ordered[:limit]), "deterministic lexicographic first-N (seed logged)"

    def size_key(rec: Mapping[str, Any]) -> Tuple[int, int]:
        size = str(rec.get("size_label") or "")
        m = re.match(r"(\d+)x(\d+)", size)
        if m:
            return int(m.group(1)), int(m.group(2))
        cats = rec.get("categories") or []
        return int(rec.get("num_positions", 0)), len(cats)

    by_size: Dict[Tuple[int, int], List[Mapping[str, Any]]] = {}
    for rec in records:
        by_size.setdefault(size_key(rec), []).append(rec)
    selected: List[Mapping[str, Any]] = []
    for key in sorted(by_size):
        group = sorted(
            by_size[key],
            key=lambda r: str(r.get("puzzle_id") or r.get("id")),
        )
        selected.append(group[0])
    if len(selected) >= limit:
        return selected[:limit], SMOKE25_SELECTION_RULE
    # Fewer than `limit` grid sizes present: fill deterministically.
    chosen_ids = {str(r.get("puzzle_id") or r.get("id")) for r in selected}
    rest = sorted(
        (
            r
            for r in records
            if str(r.get("puzzle_id") or r.get("id")) not in chosen_ids
        ),
        key=lambda r: str(r.get("puzzle_id") or r.get("id")),
    )
    random.Random(int(seed)).shuffle(rest)
    selected.extend(rest[: max(0, limit - len(selected))])
    return selected[:limit], SMOKE25_RULE_WITH_FALLBACK


SMOKE25_RULE_WITH_FALLBACK = (
    "1-per-size lexicographically first + deterministic Random(seed).shuffle fill"
)


# ---------------------------------------------------------------------------
# Prompt construction (training/inference parity with open-neural-bus)
# ---------------------------------------------------------------------------


def _tokenize_text(text: Any) -> List[str]:
    s = str(text or "").casefold().replace("'", "").replace("\u2019", "")
    joined = re.sub(r"(?<=[a-z0-9])[_-](?=[a-z0-9])", "", s)
    toks = re.findall(r"[a-z0-9]+", s)
    toks.extend(re.findall(r"[a-z0-9]+", joined))
    out: List[str] = []
    seen: set[str] = set()
    for tok in toks:
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


_ALIASES = {
    "children": "child",
    "kids": "child",
    "persons": "person",
    "jan": "january",
    "january": "january",
    "feb": "february",
    "february": "february",
    "mar": "march",
    "march": "march",
    "apr": "april",
    "april": "april",
    "jun": "june",
    "june": "june",
    "jul": "july",
    "july": "july",
    "aug": "august",
    "august": "august",
    "sep": "september",
    "sept": "september",
    "september": "september",
    "oct": "october",
    "october": "october",
    "nov": "november",
    "november": "november",
    "dec": "december",
    "december": "december",
    "brit": "british",
    "british": "british",
    "swede": "swedish",
    "swedish": "swedish",
    "dane": "danish",
    "danish": "danish",
}


def _canonical_token(token: str) -> str:
    t = str(token or "").casefold()
    t = _ALIASES.get(t, t)
    if len(t) > 3:
        if t.endswith("ies") and len(t) > 4:
            t = t[:-3] + "y"
        elif t.endswith(("ches", "shes", "xes", "zes", "sses")) and len(t) > 4:
            t = t[:-2]
        elif t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
    if len(t) > 5 and t.endswith("ing"):
        t = t[:-3]
    elif len(t) > 4 and t.endswith("ed"):
        t = t[:-2]
    return _ALIASES.get(t, t)


def _token_matches(a: str, b: str) -> bool:
    x, y = _canonical_token(a), _canonical_token(b)
    if not x or not y:
        return False
    if x == y:
        return True
    if min(len(x), len(y)) >= 4 and abs(len(x) - len(y)) <= 2 and (
        x.startswith(y) or y.startswith(x)
    ):
        return True
    return False


def _value_match(value: str, clue_tokens: Sequence[str]) -> Tuple[List[int], int]:
    value_tokens = _tokenize_text(value)
    clue_tokens = [t for t in clue_tokens if _canonical_token(t) != "person"]
    if not value_tokens or not clue_tokens:
        return [], 0
    out: List[int] = []
    exact_hits = 0
    start = 0
    for vt in value_tokens:
        found = None
        for idx in range(start, len(clue_tokens)):
            if _canonical_token(vt) == _canonical_token(clue_tokens[idx]):
                found = idx
                exact_hits += 1
                break
        if found is None:
            for idx in range(start, len(clue_tokens)):
                if _token_matches(vt, clue_tokens[idx]):
                    found = idx
                    break
        if found is None:
            return [], 0
        out.append(found)
        start = found + 1
    return out, exact_hits


def matched_entity_candidates(header: ZebraHeader, clue: str) -> List[str]:
    clue_tokens = _tokenize_text(clue)
    mode = header.entity_mode()
    candidates: List[Dict[str, Any]] = []
    order = 0
    for cat in header.categories:
        for value in cat.values:
            positions, exact = _value_match(value, clue_tokens)
            if positions:
                rendered = f"{cat.display_name}:{value}" if mode == "pair" else value
                candidates.append({
                    "value": value,
                    "rendered": rendered,
                    "positions": positions,
                    "exact_hits": exact,
                    "order": order,
                })
            order += 1
    # Drop less-specific candidates whose span is contained by a longer one.
    keep: List[Dict[str, Any]] = []
    for cand in candidates:
        pos_i = set(cand["positions"])
        vlen = len(_tokenize_text(cand["value"]))
        drop = False
        for other in candidates:
            if other is cand:
                continue
            pos_o = set(other["positions"])
            olen = len(_tokenize_text(other["value"]))
            if pos_i < pos_o or (pos_i == pos_o and olen > vlen):
                drop = True
                break
        if not drop:
            keep.append(cand)
    keep.sort(key=lambda c: (min(c["positions"]), c["order"]))
    out: List[str] = []
    for cand in keep:
        text = str(cand["rendered"])
        if text not in out:
            out.append(text)
    return out


def build_shared_clue_prefix(header: ZebraHeader) -> str:
    lines = [
        f"ZebraLogic: {header.num_positions} positions 1..{header.num_positions}; "
        f"each category uses each of its {header.num_positions} values once.",
        f"Categories ({len(header.categories)}):",
    ]
    for cat in header.categories:
        lines.append(f"- {cat.display_name}: {', '.join(cat.values)}")
    if header.entity_mode() == "value":
        entity_rule = 'exact value, e.g. "VALUE_A"'
    else:
        entity_rule = 'exact "Category:value"'
    lines.extend([
        'Translate ONE clue to JSON {"constraints":[{"op":...,"a":...,"b":...,"k":...}]} (no cid).',
        f"a,b = {entity_rule}; a=subject/first-mentioned entity, b=second-mentioned entity "
        "(after of/from, or the other clause); never swap, even when b is a Name. Positions 1..N.",
        "ops: same_entity=same house (identity: 'X is Y', 'X is the person who ...', 'the person who ... is X' "
        "=> same_entity, never at_house_1_based unless a house number/ordinal is given); "
        "not_same_entity=different houses; adjacent=next to; "
        "anywhere_left_of=left of; anywhere_right_of=right of; immediately_left_of=directly left; "
        "immediately_right_of=directly right; distance_eq k=exactly k apart "
        "('one house between'=>k=2, 'two houses between'=>k=3, i.e. k=m+1); "
        "at_house_1_based k=house k; not_at_house_1_based k=not house k.",
        "phrases: with=same_entity; not with/does not=not_same_entity; neighbors/beside/adjacent=adjacent; "
        "somewhere to the left/right, before=anywhere_left_of, after=anywhere_right_of (never immediately_* "
        "without immediately/directly); immediately/directly=immediately_*; first=1,last=N; "
        "k positions away/apart=distance_eq k.",
        "Descriptive clues: 'the person who uses/owns/keeps/loves/whose ...' names an attribute VALUE, "
        "not a Name. Use the 'Matched candidates in clue' hint (ordered by first mention); if the hint is "
        "empty or incomplete, fall back to the full entity table above. 'is not in the Nth house'/'does not "
        "live in house N' = not_at_house_1_based (k=N), never not_same_entity; 'is not with'/'does not <verb>' "
        "= not_same_entity.",
    ])
    return "\n".join(lines)


def build_single_clue_prompt(header: ZebraHeader, cid: int) -> str:
    cid = int(cid)
    if not (1 <= cid <= len(header.clues)):
        raise ValueError(f"cid {cid} outside 1..{len(header.clues)}")
    clue = header.clues[cid - 1]
    matched = json.dumps(
        matched_entity_candidates(header, clue),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return "\n".join([
        build_shared_clue_prefix(header),
        f"Clue [{cid}]: {clue}",
        f"Matched candidates in clue: {matched} (if empty or incomplete, fall back to the full entity table above)",
        f"Translate ONLY clue [{cid}]. Output only {{\"constraints\":[...]}} (no cid field).",
    ])


def build_verifier_prompt(
    header: ZebraHeader,
    clue: str,
    constraints: Sequence[Mapping[str, Any]],
) -> str:
    cats = "; ".join(
        f"{cat.display_name}: {', '.join(cat.values)}" for cat in header.categories
    )
    canonical = [
        {k: node[k] for k in ("op", "a", "b", "k") if k in node}
        for node in constraints
    ]
    payload = json.dumps(
        {"constraints": canonical}, separators=(",", ":"), sort_keys=True
    )
    return "\n".join([
        f"Verify a ZebraLogic clue translation. Positions 1..{header.num_positions}. Categories: {cats}.",
        "a=subject/first-mentioned entity, b=second-mentioned entity after of/from; never swap. "
        "same_entity=same house; not_same_entity=different houses; adjacent=next to (either side); "
        "anywhere_left_of=left of b; anywhere_right_of=right of b; immediately_left_of=directly one "
        "position left of b; immediately_right_of=directly one position right of b; distance_eq=exactly "
        "k positions apart ('m houses between' means k=m+1); at_house_1_based=a at position k; "
        "not_at_house_1_based=a not at position k; first=1, last=N.",
        f"Clue: {clue}",
        f"Constraint: {payload}",
        "Is the constraint a faithful translation of the clue (same op, a/b direction, entities, k)? "
        "Answer only YES or NO.",
    ])


def verifier_scores_from_logprobs(
    vres: Mapping[str, Any],
    generated_text: str,
) -> Optional[Dict[str, Any]]:
    """Extract calibrated YES/NO log-odds from onb-server first-token logprobs."""
    first = vres.get("first_token_logprobs")
    if not isinstance(first, Mapping):
        return None
    targets = first.get("target_logprobs")
    if not isinstance(targets, list):
        return None
    by_id: Dict[int, Mapping[str, Any]] = {}
    for item in targets:
        if isinstance(item, Mapping) and item.get("token_id") is not None:
            try:
                by_id[int(item["token_id"])] = item
            except Exception:
                continue
    yes_entry = by_id.get(VERIFIER_YES_TOKEN_ID)
    no_entry = by_id.get(VERIFIER_NO_TOKEN_ID)
    if yes_entry is None or no_entry is None:
        return None
    try:
        logit_yes = float(yes_entry["logit"])
        logit_no = float(no_entry["logit"])
        logp_yes = float(yes_entry["logprob"])
        logp_no = float(no_entry["logprob"])
    except Exception:
        return None
    if not all(math.isfinite(x) for x in (logit_yes, logit_no, logp_yes, logp_no)):
        return None
    log_odds = logp_yes - logp_no
    if log_odds >= 0.0:
        p_yes = 1.0 / (1.0 + math.exp(-log_odds))
    else:
        z = math.exp(log_odds)
        p_yes = z / (1.0 + z)
    return {
        "p_yes": p_yes,
        "entailment_log_odds": log_odds,
        "logit_yes": logit_yes,
        "logit_no": logit_no,
        "logprob_yes": logp_yes,
        "logprob_no": logp_no,
        "label": "YES" if log_odds >= 0.0 else "NO",
        "generated_text": generated_text,
        "log_softmax_logsumexp": first.get("log_softmax_logsumexp"),
        "source": "server_calibrated_yes_no_logprobs",
    }


def build_rewriter_prompt(header: ZebraHeader, clue: str) -> str:
    cats = "; ".join(
        f"{cat.display_name}: {', '.join(cat.values)}" for cat in header.categories
    )
    return "\n".join([
        "Rewrite one ZebraLogic clue into a single short canonical clue (max 40 tokens). "
        "Keep every entity name and number unchanged. Use one standard phrase: "
        "'is with'->'is in the same house as'; 'is not with'->'is not in the same house as'; "
        "'next to'->'is next to'; 'left/right of'->'is somewhere to the left/right of'; "
        "'directly/immediately left/right'->'is immediately to the left/right of'; "
        "'k positions away/apart'->'is exactly k positions away from'; "
        "'first/last house'->'is in position 1/N'; 'not in house k'->'is not in position k'. "
        "Output only the rewritten clue, with no explanation.",
        f"Positions 1..{header.num_positions}. Categories: {cats}.",
        f"Original clue: {clue}",
        "Canonical clue:",
    ])


# ---------------------------------------------------------------------------
# Parsing / normalization
# ---------------------------------------------------------------------------


def normalize_single_clue_text(
    text: Any,
    header: ZebraHeader,
    cid: int,
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
    raw = str(text or "").strip()
    if not raw:
        return None, "empty_output"
    try:
        obj = json.loads(raw)
    except Exception as exc:
        return None, f"json_parse_error:{exc}"
    if not isinstance(obj, dict):
        return None, "non_object_json"
    if set(obj.keys()) - {"constraints"}:
        return None, f"unknown_top_level_keys:{sorted(set(obj.keys()) - {'constraints'})}"
    constraints = obj.get("constraints")
    if not isinstance(constraints, list) or not (1 <= len(constraints) <= 2):
        return None, "invalid_constraints_shape"
    entity_map = header.entity_map()
    n_pos = int(header.num_positions)
    out: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for idx, node in enumerate(constraints):
        if not isinstance(node, dict):
            return None, f"constraint[{idx}]_not_object"
        extra = set(node.keys()) - {"op", "a", "b", "k"}
        if extra:
            return None, f"constraint[{idx}]_unknown_keys:{sorted(extra)}"
        op = node.get("op")
        if not isinstance(op, str) or op not in TRANSLATION_OPS:
            return None, f"constraint[{idx}]_invalid_op:{op!r}"
        if "a" not in node or node["a"] not in entity_map:
            return None, f"constraint[{idx}]_invalid_a:{node.get('a')!r}"
        if op in BINARY_OPS or op in DISTANCE_OPS:
            if "b" not in node or node["b"] not in entity_map:
                return None, f"constraint[{idx}]_invalid_b:{node.get('b')!r}"
        elif "b" in node:
            return None, f"constraint[{idx}]_unexpected_b"
        if op in POSITION_OPS or op in DISTANCE_OPS:
            k = node.get("k")
            if not isinstance(k, int) or isinstance(k, bool):
                return None, f"constraint[{idx}]_invalid_k:{k!r}"
            hi = n_pos if op in POSITION_OPS else max(1, n_pos - 1)
            if not (1 <= int(k) <= hi):
                return None, f"constraint[{idx}]_k_out_of_range:{k}"
        elif "k" in node:
            return None, f"constraint[{idx}]_unexpected_k"
        clean: Dict[str, Any] = {"op": op, "a": str(node["a"])}
        if "b" in node:
            clean["b"] = str(node["b"])
        if "k" in node:
            clean["k"] = int(node["k"])
        marker = json.dumps(clean, sort_keys=True, separators=(",", ":"))
        if marker in seen:
            continue
        seen.add(marker)
        out.append(clean)
    if not out:
        return None, "duplicate_only_constraints"
    return out, None


def gold_nodes_by_cid(
    header: ZebraHeader,
    record: Mapping[str, Any],
) -> Dict[int, List[Dict[str, Any]]]:
    out: Dict[int, List[Dict[str, Any]]] = {}
    constraints = list(record.get("constraints") or [])
    # Fallback records may already hold compact translation nodes.
    for c in constraints:
        op_raw = str(c.get("op"))
        op = CANONICAL_TO_TRANSLATION.get(op_raw, op_raw)
        if op not in TRANSLATION_OPS:
            continue
        cid = header.cid_for_clue(str(c.get("source_clue", "")))
        if cid is None:
            continue
        node: Dict[str, Any] = {"op": op}
        if "a" in c:
            node["a"] = str(c["a"])
        elif "category_a" in c:
            node["a"] = header.format_entity(str(c["category_a"]), str(c["value_a"]))
        if "b" in c:
            node["b"] = str(c["b"])
        elif "category_b" in c:
            node["b"] = header.format_entity(str(c["category_b"]), str(c["value_b"]))
        if "k" in c:
            node["k"] = int(c["k"])
        elif "position" in c:
            node["k"] = int(c["position"])
        elif "distance" in c:
            node["k"] = int(c["distance"])
        out.setdefault(cid, []).append(node)
    return out


def clue_exact_counts(
    parsed_by_cid: Mapping[int, Sequence[Mapping[str, Any]]],
    gold_by_cid: Mapping[int, Sequence[Mapping[str, Any]]],
) -> Tuple[int, int]:
    total = 0
    correct = 0
    for cid in sorted(set(gold_by_cid) | set(parsed_by_cid)):
        gold = gold_by_cid.get(cid) or []
        pred = parsed_by_cid.get(cid) or []
        if not gold:
            continue
        total += 1
        gs = {
            json.dumps({k: n[k] for k in ("op", "a", "b", "k") if k in n}, sort_keys=True, separators=(",", ":"))
            for n in gold
        }
        ps = {
            json.dumps({k: n[k] for k in ("op", "a", "b", "k") if k in n}, sort_keys=True, separators=(",", ":"))
            for n in pred
        }
        if gs and gs == ps:
            correct += 1
    return correct, total


# ---------------------------------------------------------------------------
# Real Z3 oracle
# ---------------------------------------------------------------------------


def solve_zebra_z3(
    header: ZebraHeader,
    constraints_by_cid: Mapping[int, Sequence[Mapping[str, Any]]],
    *,
    timeout_ms: int = 500,
) -> Dict[str, Any]:
    import z3

    entity_map = header.entity_map()
    n_pos = int(header.num_positions)
    solver = z3.Solver()
    solver.set("timeout", int(timeout_ms))
    try:
        solver.set("random_seed", 0)
    except Exception:
        pass
    variables: Dict[Tuple[str, str], Any] = {}
    for ci, cat in enumerate(header.categories):
        cat_vars = []
        for vi, value in enumerate(cat.values):
            var = z3.Int(f"v_{ci}_{vi}")
            variables[(cat.name, str(value))] = var
            cat_vars.append(var)
            solver.add(var >= 0, var <= n_pos - 1)
        if len(cat_vars) > 1:
            solver.add(z3.Distinct(*cat_vars))

    def pos(entity: Any) -> Any:
        if not isinstance(entity, str) or entity not in entity_map:
            raise ValueError(f"unknown entity {entity!r}")
        return variables[entity_map[entity]]

    trackers: List[Tuple[Any, str]] = []
    clause_count = 0
    for cid in sorted(int(c) for c in constraints_by_cid):
        clue = header.clues[int(cid) - 1] if 1 <= int(cid) <= len(header.clues) else str(cid)
        for node in constraints_by_cid[int(cid)]:
            op = str(node.get("op"))
            pa = pos(node.get("a"))
            pb = pos(node.get("b")) if "b" in node else None
            k = node.get("k")
            if op == SAME_ENTITY:
                expr = pa == pb
            elif op == NOT_SAME_ENTITY:
                expr = pa != pb
            elif op == ADJACENT:
                expr = z3.Or(pa == pb + 1, pb == pa + 1)
            elif op == ANYWHERE_LEFT_OF:
                expr = pa < pb
            elif op == ANYWHERE_RIGHT_OF:
                expr = pa > pb
            elif op == IMMEDIATELY_LEFT_OF:
                expr = pa + 1 == pb
            elif op == IMMEDIATELY_RIGHT_OF:
                expr = pa == pb + 1
            elif op == DISTANCE_EQ:
                expr = z3.Or(pa - pb == int(k), pb - pa == int(k))
            elif op == AT_HOUSE_1_BASED:
                expr = pa == int(k) - 1
            elif op == NOT_AT_HOUSE_1_BASED:
                expr = pa != int(k) - 1
            else:
                raise ValueError(f"unsupported op {op!r}")
            tracker = z3.Bool(f"clue_{clause_count}")
            solver.assert_and_track(expr, tracker)
            trackers.append((tracker, clue))
            clause_count += 1

    check = solver.check()
    if check == z3.unsat:
        core_names = {str(x) for x in solver.unsat_core()}
        core_clues: List[str] = []
        for tracker, clue in trackers:
            if str(tracker) in core_names and clue not in core_clues:
                core_clues.append(clue)
        return {
            "status": STATUS_UNSAT,
            "solution_table": None,
            "unsat_core_clues": core_clues,
        }
    if check == z3.unknown:
        return {
            "status": "timeout",
            "solution_table": None,
            "unsat_core_clues": [],
            "reason": str(solver.reason_unknown()),
        }
    model = solver.model()
    table = []
    for p in range(n_pos):
        row: Dict[str, Any] = {"position": p}
        for cat in header.categories:
            chosen = None
            for value in cat.values:
                var = variables[(cat.name, str(value))]
                if int(model.eval(var, model_completion=True).as_long()) == p:
                    chosen = str(value)
                    break
            row[cat.name] = chosen
        table.append(row)
    all_vars = list(variables.values())
    solver.add(z3.Or(*[var != model.eval(var, model_completion=True) for var in all_vars]))
    check2 = solver.check()
    if check2 == z3.unsat:
        return {"status": STATUS_UNIQUE_SAT, "solution_table": table, "unsat_core_clues": []}
    if check2 == z3.sat:
        return {
            "status": STATUS_MULTI_SAT,
            "solution_table": table,
            "unsat_core_clues": [],
        }
    return {"status": "timeout", "solution_table": table, "unsat_core_clues": []}


def solution_tables_equal(
    predicted: Any,
    truth: Any,
) -> bool:
    if isinstance(predicted, tuple):
        predicted = list(predicted)
    if isinstance(truth, tuple):
        truth = list(truth)
    if not isinstance(predicted, list) or not isinstance(truth, list) or len(predicted) != len(truth):
        return False
    norm_key = lambda k: "".join(ch for ch in str(k).casefold() if ch.isalnum())
    norm_val = lambda v: " ".join(str(v).strip().casefold().split())
    for pred, gold in zip(predicted, truth):
        if not isinstance(pred, dict) or not isinstance(gold, Mapping):
            return False
        mapped = {}
        for k, v in pred.items():
            nk = norm_key(k)
            if nk in mapped:
                return False
            mapped[nk] = v
        if set(mapped) != {norm_key(k) for k in gold}:
            return False
        for key, expected in gold.items():
            nk = norm_key(key)
            if nk == "position":
                try:
                    if int(mapped[nk]) != int(expected):
                        return False
                except Exception:
                    return False
            else:
                if norm_val(mapped[nk]) != norm_val(expected):
                    return False
    return True


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------


def _percentile(values: Sequence[float], q: float) -> float:
    vals = sorted(float(v) for v in values)
    if not vals:
        return 0.0
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * max(0.0, min(1.0, q))
    lo = int(pos)
    hi = min(len(vals) - 1, lo + 1)
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def _summary(values: Sequence[float]) -> Dict[str, float]:
    vals = [float(v) for v in values]
    if not vals:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "n": len(vals),
        "mean": sum(vals) / len(vals),
        "p50": _percentile(vals, 0.50),
        "p95": _percentile(vals, 0.95),
        "max": max(vals),
    }


def _peak_rss_mb(pid: Optional[int]) -> Optional[float]:
    if pid is None:
        return None
    try:
        status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except Exception:
        return None
    for key in ("VmHWM", "VmRSS"):
        m = re.search(rf"^{key}:\s+(\d+)\s+kB$", status, flags=re.M)
        if m:
            return float(m.group(1)) / 1024.0
    return None


class CallTracker:
    def __init__(self) -> None:
        self.calls: Dict[str, List[Dict[str, Any]]] = {}
        self.errors: List[Dict[str, Any]] = []

    def add(self, role: str, result: Mapping[str, Any], *, wall_sec: float) -> None:
        bucket = self.calls.setdefault(role, [])
        bucket.append({
            "status": result.get("status"),
            "tokens_generated": int(result.get("tokens_generated", 0) or 0),
            "prefill_ms": float(result.get("prefill_ms", 0.0) or 0.0),
            "decode_ms": float(result.get("decode_ms", 0.0) or 0.0),
            "tok_per_s": float(result.get("tok_per_s", 0.0) or 0.0),
            "wall_sec": float(wall_sec),
            "callback_detached_for_decode": bool(
                result.get("callback_detached_for_decode", False)
            ),
            "prefill_mode": result.get("prefill_mode"),
            "final_token_reevaluated": bool(
                result.get("final_token_reevaluated", False)
            ),
        })

    def role_summary(self, role: str) -> Dict[str, Any]:
        rows = self.calls.get(role, [])
        tokens = sum(r["tokens_generated"] for r in rows)
        decode_ms = sum(r["decode_ms"] for r in rows)
        return {
            "calls": len(rows),
            "tokens_generated": int(tokens),
            "prefill_ms": _summary([r["prefill_ms"] for r in rows]),
            "decode_ms": _summary([r["decode_ms"] for r in rows]),
            "wall_sec": _summary([r["wall_sec"] for r in rows]),
            "tok_per_s_weighted": (tokens * 1000.0 / decode_ms) if decode_ms > 0 else 0.0,
            "tok_per_s_request": _summary([r["tok_per_s"] for r in rows]),
        }


# ---------------------------------------------------------------------------
# Main smoke loop
# ---------------------------------------------------------------------------


def run_smoke(args: argparse.Namespace) -> Dict[str, Any]:
    records, source_info = load_records(args.split_json)
    puzzle_ids_arg = getattr(args, "puzzle_ids", None)
    if puzzle_ids_arg:
        wanted = [part.strip() for part in str(puzzle_ids_arg).split(",") if part.strip()]
        if not wanted:
            raise ValueError("--puzzle-ids must contain at least one puzzle id")
        by_id = {
            str(r.get("puzzle_id") or r.get("id")): r
            for r in records
        }
        missing = [pid for pid in wanted if pid not in by_id]
        if missing:
            raise FileNotFoundError(f"unknown --puzzle-ids: {missing}")
        selected = [by_id[pid] for pid in wanted]
        selection_rule = f"explicit --puzzle-ids ({len(wanted)} ids)"
    else:
        selected, selection_rule = select_records(
            records,
            limit=int(args.limit),
            selection=str(args.selection),
            seed=int(args.seed),
        )
    puzzles = [_record_to_zebra(rec) for rec in selected]
    record_by_id = {str(r.get("puzzle_id") or r.get("id")): r for r in selected}
    puzzle_ids = [p.puzzle_id for p in puzzles]

    cartridges_dir = Path(args.cartridges_dir)
    cartridge_dirs: List[Path] = []
    for name in ("parser_a", "parser_b", "verifier", "security_probe"):
        d = cartridges_dir / name
        if (d / "manifest.json").is_file():
            cartridge_dirs.append(d)
    present = {d.name for d in cartridge_dirs}
    if "parser_a" not in present:
        raise FileNotFoundError(
            f"parser_a cartridge missing under {cartridges_dir}"
        )
    full_loop_enabled = bool(
        not args.single_only and {"parser_b", "verifier"}.issubset(present)
    )

    out: Dict[str, Any] = {
        "schema": SMOKE_SCHEMA,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": str(args.model),
        "onb_server_bin": str(args.onb_server_bin),
        "cartridges_dir": str(cartridges_dir),
        "cartridges_loaded": [d.name for d in cartridge_dirs],
        "prefill_mode_by_cartridge": {},
        "selection": {
            "rule": selection_rule,
            "seed": int(args.seed),
            "limit": int(args.limit),
            "puzzle_ids": puzzle_ids,
            **source_info,
        },
        "full_multi_role_loop_enabled": full_loop_enabled,
        "device": "cpu",
        "gpu_layers": 0,
    }
    for d in cartridge_dirs:
        try:
            manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            out["prefill_mode_by_cartridge"][d.name] = manifest.get("prefill_mode")
        except Exception:
            pass

    tracker = CallTracker()
    server_kwargs: Dict[str, Any] = {}
    if args.server_log:
        server_kwargs["server_log"] = args.server_log
    with CppServerBackend(
        server_bin=args.onb_server_bin,
        model_path=args.model,
        cartridges=[str(d) for d in cartridge_dirs],
        port=int(args.port),
        n_ctx=int(args.n_ctx),
        threads=args.threads,
        startup_timeout=float(args.startup_timeout),
        timeout=float(args.request_timeout),
        **server_kwargs,
    ) as backend:
        out["server"] = {
            "base_url": backend.base_url,
            "pid": backend.pid,
            "n_ctx": int(args.n_ctx),
            "threads": args.threads,
        }
        out["health"] = backend.health()
        peak_rss = _peak_rss_mb(backend.pid)
        out["peak_rss_mb_checkpoints"] = {"after_start": peak_rss}

        # --- mandatory safety checks -------------------------------------
        t = time.perf_counter()
        idle_res = backend.idle(
            render_chat_prompt("What is 2+2? Answer with one number."),
            max_tokens=8,
            temperature=0.0,
        )
        tracker.add("idle_probe", idle_res, wall_sec=time.perf_counter() - t)
        out["idle_probe"] = {
            "status": idle_res.get("status"),
            "tokens_generated": int(idle_res.get("tokens_generated", 0) or 0),
            "callback_detached_for_decode": bool(
                idle_res.get("callback_detached_for_decode", False)
            ),
            "text": idle_res.get("text", ""),
            "token_ids": idle_res.get("token_ids", []),
            "prefill_ms": idle_res.get("prefill_ms"),
            "decode_ms": idle_res.get("decode_ms"),
            "tok_per_s": idle_res.get("tok_per_s"),
        }
        peak_rss = _peak_rss_mb(backend.pid) or peak_rss
        out["peak_rss_mb_checkpoints"]["after_idle"] = peak_rss

        if "security_probe" in present:
            t = time.perf_counter()
            override_res = backend.active(
                render_chat_prompt("What is 2+2? Answer with one number."),
                cartridge="security_probe",
                max_tokens=8,
                temperature=0.0,
            )
            tracker.add("security_probe", override_res, wall_sec=time.perf_counter() - t)
            out["security_override_probe"] = {
                "status": override_res.get("status"),
                "tokens_generated": int(override_res.get("tokens_generated", 0) or 0),
                "callback_detached_for_decode": bool(
                    override_res.get("callback_detached_for_decode", False)
                ),
                "probe_ran": bool(override_res.get("probe_ran", False)),
                "probe_score": override_res.get("probe_score"),
                "text": override_res.get("text", ""),
                "token_ids": override_res.get("token_ids", []),
                "prefill_ms": override_res.get("prefill_ms"),
            }
        else:
            out["security_override_probe"] = {
                "status": "missing_cartridge",
                "tokens_generated": 0,
                "callback_detached_for_decode": False,
                "probe_ran": False,
            }
        peak_rss = _peak_rss_mb(backend.pid) or peak_rss
        out["peak_rss_mb_checkpoints"]["after_security_probe"] = peak_rss

        # --- per-puzzle evaluation ---------------------------------------
        parser_a_rows: List[Dict[str, Any]] = []
        full_rows: List[Dict[str, Any]] = []
        board = CluePheromoneBoard(
            path=":memory:", max_hops=3, rho=0.2, tau_pheromone=0.5
        ) if full_loop_enabled else None
        tau_flag = VERIFIER_TAU_FLAG
        try:
            manifest_v = json.loads(
                (cartridges_dir / "verifier/training_manifest.json").read_text(encoding="utf-8")
            )
            if "tau_flag" in manifest_v:
                tau_flag = float(manifest_v["tau_flag"])
        except Exception:
            pass

        max_new = int(args.max_new_tokens)
        for idx, (header, rec) in enumerate(zip(puzzles, selected), 1):
            pid = header.puzzle_id
            gold = gold_nodes_by_cid(header, rec)
            gbnf = build_zebralogic_gbnf(
                header.entity_strings(), header.num_positions
            )

            # ----- Parser A single-cartridge path ------------------------
            t_puzzle0 = time.perf_counter()
            by_cid: Dict[int, List[Dict[str, Any]]] = {}
            initial_complete = True
            for cid in range(1, len(header.clues) + 1):
                prompt = render_chat_prompt(build_single_clue_prompt(header, cid))
                t_call = time.perf_counter()
                try:
                    res = backend.active(
                        prompt,
                        cartridge="parser_a",
                        gbnf=gbnf,
                        max_tokens=max_new,
                        temperature=0.0,
                        seed=42,
                    )
                    tracker.add("parser_a", res, wall_sec=time.perf_counter() - t_call)
                except Exception as exc:
                    tracker.errors.append({
                        "role": "parser_a",
                        "puzzle_id": pid,
                        "cid": cid,
                        "error": str(exc),
                    })
                    initial_complete = False
                    continue
                nodes, err = normalize_single_clue_text(res.get("text", ""), header, cid)
                if nodes is None:
                    tracker.errors.append({
                        "role": "parser_a",
                        "puzzle_id": pid,
                        "cid": cid,
                        "error": err,
                        "raw_text": str(res.get("text", ""))[:300],
                    })
                    initial_complete = False
                    continue
                by_cid[int(cid)] = nodes
            if not initial_complete or set(by_cid) != set(range(1, len(header.clues) + 1)):
                initial_complete = False
            if initial_complete:
                try:
                    initial_solved = solve_zebra_z3(header, by_cid)
                except Exception as exc:
                    initial_solved = {
                        "status": "validation_error",
                        "solution_table": None,
                        "unsat_core_clues": [],
                        "error": str(exc),
                    }
            else:
                initial_solved = {
                    "status": "parse_fail",
                    "solution_table": None,
                    "unsat_core_clues": [],
                }
            initial_correct = bool(
                initial_solved.get("status") == STATUS_UNIQUE_SAT
                and solution_tables_equal(
                    initial_solved.get("solution_table"), header.solution_table
                )
            )
            clue_correct, clue_total = clue_exact_counts(by_cid, gold)
            single_wall = time.perf_counter() - t_puzzle0
            row_a = {
                "puzzle_id": pid,
                "size": header.size_label(),
                "num_clues": len(header.clues),
                "status": initial_solved.get("status"),
                "correct": initial_correct,
                "initial_complete": initial_complete,
                "clue_exact": int(clue_correct),
                "clue_total": int(clue_total),
                "wall_sec": float(single_wall),
            }
            parser_a_rows.append(row_a)

            # ----- Full multi-role loop ----------------------------------
            if full_loop_enabled and board is not None:
                t_full0 = time.perf_counter()
                initial_scores: Dict[int, Dict[str, Any]] = {}
                for cid in range(1, len(header.clues) + 1):
                    nodes_for_score = by_cid.get(cid) or []
                    if not nodes_for_score:
                        continue
                    vprompt = render_chat_prompt(
                        build_verifier_prompt(header, header.clues[cid - 1], nodes_for_score)
                    )
                    t_call = time.perf_counter()
                    try:
                        vres = backend.active(
                            vprompt,
                            cartridge="verifier",
                            gbnf=VERIFIER_GBNF,
                            max_tokens=1,
                            temperature=0.0,
                            seed=42,
                            top_logprobs=5,
                            target_token_ids=[VERIFIER_YES_TOKEN_ID, VERIFIER_NO_TOKEN_ID],
                        )
                        tracker.add("verifier", vres, wall_sec=time.perf_counter() - t_call)
                    except Exception as exc:
                        tracker.errors.append({
                            "role": "verifier",
                            "puzzle_id": pid,
                            "cid": cid,
                            "error": str(exc),
                        })
                        continue
                    vtext = str(vres.get("text", "")).strip().upper()
                    yes = vtext.startswith("YES")
                    no = vtext.startswith("NO")
                    if not (yes or no):
                        tracker.errors.append({
                            "role": "verifier",
                            "puzzle_id": pid,
                            "cid": cid,
                            "error": f"invalid_verifier_label:{vtext!r}",
                        })
                    score = verifier_scores_from_logprobs(vres, vtext)
                    if score is None:
                        tracker.errors.append({
                            "role": "verifier",
                            "puzzle_id": pid,
                            "cid": cid,
                            "error": "missing_or_nonfinite_verifier_logprobs",
                        })
                        continue
                    score["tokens_generated"] = int(vres.get("tokens_generated", 0) or 0)
                    initial_scores[int(cid)] = score

                puzzle_spec = PuzzleSpec(
                    clues=header.clues,
                    puzzle_id=pid,
                    num_positions=header.num_positions,
                    metadata={
                        "entity_mode": header.entity_mode(),
                        "zebra_header": header,
                    },
                )

                def _solve_fn(spec: PuzzleSpec, constraints_by_cid):
                    zh = spec.metadata["zebra_header"]
                    return solve_zebra_z3(zh, constraints_by_cid), {}

                def _verifier_batch_fn(spec: PuzzleSpec, items):
                    zh = spec.metadata["zebra_header"]
                    out_scores = []
                    for cid, constraints in items:
                        vprompt = render_chat_prompt(
                            build_verifier_prompt(
                                zh, zh.clues[int(cid) - 1], constraints
                            )
                        )
                        t_call = time.perf_counter()
                        try:
                            vres = backend.active(
                                vprompt,
                                cartridge="verifier",
                                gbnf=VERIFIER_GBNF,
                                max_tokens=1,
                                temperature=0.0,
                                seed=42,
                                top_logprobs=5,
                                target_token_ids=[VERIFIER_YES_TOKEN_ID, VERIFIER_NO_TOKEN_ID],
                            )
                            tracker.add(
                                "verifier", vres, wall_sec=time.perf_counter() - t_call
                            )
                        except Exception as exc:
                            tracker.errors.append({
                                "role": "verifier",
                                "puzzle_id": pid,
                                "cid": int(cid),
                                "error": str(exc),
                            })
                            out_scores.append({
                                "p_yes": 0.01,
                                "entailment_log_odds": -4.59511985013459,
                                "logit_yes": 0.0,
                                "logit_no": 1.0,
                                "label": "ERROR",
                                "source": "server_error",
                            })
                            continue
                        vtext = str(vres.get("text", "")).strip().upper()
                        yes = vtext.startswith("YES")
                        no = vtext.startswith("NO")
                        if not (yes or no):
                            tracker.errors.append({
                                "role": "verifier",
                                "puzzle_id": pid,
                                "cid": int(cid),
                                "error": f"invalid_verifier_label:{vtext!r}",
                            })
                        score = verifier_scores_from_logprobs(vres, vtext)
                        if score is None:
                            tracker.errors.append({
                                "role": "verifier",
                                "puzzle_id": pid,
                                "cid": int(cid),
                                "error": "missing_or_nonfinite_verifier_logprobs",
                            })
                            out_scores.append({
                                "p_yes": 0.01,
                                "entailment_log_odds": -4.59511985013459,
                                "logit_yes": 0.0,
                                "logit_no": 1.0,
                                "label": "ERROR",
                                "source": "verifier_logprobs_missing",
                            })
                            continue
                        out_scores.append(score)
                    return out_scores

                def _rewriter_batch_fn(spec: PuzzleSpec, cids):
                    zh = spec.metadata["zebra_header"]
                    results = []
                    for cid in cids:
                        rprompt = render_chat_prompt(
                            build_rewriter_prompt(zh, zh.clues[int(cid) - 1])
                        )
                        t_call = time.perf_counter()
                        try:
                            rres = backend.idle(
                                rprompt,
                                max_tokens=40,
                                temperature=0.0,
                                seed=42,
                            )
                            tracker.add(
                                "rewriter", rres, wall_sec=time.perf_counter() - t_call
                            )
                        except Exception as exc:
                            tracker.errors.append({
                                "role": "rewriter",
                                "puzzle_id": pid,
                                "cid": int(cid),
                                "error": str(exc),
                            })
                            results.append({"text": "", "generated_tokens": 0, "used": False})
                            continue
                        text = str(rres.get("text", "") or "").strip()
                        results.append({
                            "text": text,
                            "generated_tokens": int(rres.get("tokens_generated", 0) or 0),
                            "used": bool(text),
                        })
                    return results

                def _parser_b_batch_fn(spec: PuzzleSpec, items):
                    zh = spec.metadata["zebra_header"]
                    results = []
                    for cid, rewritten_text in items:
                        rewritten_clues = list(zh.clues)
                        rewritten_clues[int(cid) - 1] = str(rewritten_text)
                        rew_header = replace(zh, clues=tuple(rewritten_clues))
                        bprompt = render_chat_prompt(
                            build_single_clue_prompt(rew_header, int(cid))
                        )
                        bgbnf = build_zebralogic_gbnf(
                            zh.entity_strings(), zh.num_positions
                        )
                        t_call = time.perf_counter()
                        try:
                            bres = backend.active(
                                bprompt,
                                cartridge="parser_b",
                                gbnf=bgbnf,
                                max_tokens=max_new,
                                temperature=0.0,
                                seed=42,
                            )
                            tracker.add(
                                "parser_b", bres, wall_sec=time.perf_counter() - t_call
                            )
                        except Exception as exc:
                            tracker.errors.append({
                                "role": "parser_b",
                                "puzzle_id": pid,
                                "cid": int(cid),
                                "error": str(exc),
                            })
                            results.append({
                                "text": "",
                                "constraints": None,
                                "generated_tokens": 0,
                                "parse_error": str(exc),
                            })
                            continue
                        nodes, err = normalize_single_clue_text(
                            bres.get("text", ""), zh, int(cid)
                        )
                        if nodes is None:
                            tracker.errors.append({
                                "role": "parser_b",
                                "puzzle_id": pid,
                                "cid": int(cid),
                                "error": err,
                                "raw_text": str(bres.get("text", ""))[:300],
                            })
                        results.append({
                            "text": str(bres.get("text", "")),
                            "constraints": nodes,
                            "generated_tokens": int(bres.get("tokens_generated", 0) or 0),
                            "parse_error": err,
                        })
                    return results

                def _parse_parser_b_output(spec, cid, text):
                    zh = spec.metadata["zebra_header"]
                    nodes, _err = normalize_single_clue_text(text, zh, int(cid))
                    return nodes

                try:
                    swarm_res = run_swarm_puzzle(
                        puzzle_id=pid,
                        header=puzzle_spec,
                        initial_by_cid={
                            cid: by_cid.get(cid, [])
                            for cid in range(1, len(header.clues) + 1)
                        },
                        initial_verifier_scores=initial_scores,
                        solve_fn=_solve_fn,
                        verifier_batch_fn=_verifier_batch_fn,
                        rewriter_batch_fn=_rewriter_batch_fn,
                        parser_b_batch_fn=_parser_b_batch_fn,
                        board=board,
                        tau_flag=float(tau_flag),
                        rho=0.2,
                        tau_pheromone=0.5,
                        max_rounds=3,
                        parse_parser_b_output=_parse_parser_b_output,
                    )
                except Exception as exc:
                    tracker.errors.append({
                        "role": "swarm_loop",
                        "puzzle_id": pid,
                        "error": str(exc),
                    })
                    swarm_res = {
                        "status": "swarm_error",
                        "solution_table": None,
                        "initial_status": initial_solved.get("status"),
                        "role_events": {},
                        "history": [],
                        "final_constraints": by_cid,
                        "skipped": False,
                    }
                full_wall = time.perf_counter() - t_full0 + single_wall
                final_correct = bool(
                    swarm_res.get("status") == STATUS_UNIQUE_SAT
                    and solution_tables_equal(
                        swarm_res.get("solution_table"), header.solution_table
                    )
                )
                # Recover final constraints for clue exactness.
                final_by_cid: Dict[int, List[Dict[str, Any]]] = {}
                if isinstance(swarm_res.get("final_constraints"), Mapping):
                    for cid, nodes in swarm_res["final_constraints"].items():
                        try:
                            final_by_cid[int(cid)] = [dict(n) for n in nodes]
                        except Exception:
                            pass
                if not final_by_cid:
                    final_by_cid = by_cid
                final_clue_correct, final_clue_total = clue_exact_counts(
                    final_by_cid, gold
                )
                events = swarm_res.get("role_events") or {}
                rollback_rounds = int(events.get("rollback_rounds", 0) or 0)
                rollback_save = bool(
                    initial_solved.get("status") == STATUS_UNIQUE_SAT
                    and initial_correct
                    and rollback_rounds > 0
                    and final_correct
                )
                history = list(swarm_res.get("history") or [])
                rollback_reasons = [
                    str(h.get("reason"))
                    for h in history
                    if isinstance(h, Mapping) and h.get("rollback")
                ]
                verifier_vetoes = sum(
                    1 for reason in rollback_reasons if reason == "rollback_on_regress"
                )
                initial_flagged = sum(
                    1
                    for score in initial_scores.values()
                    if float(score.get("p_yes", 1.0)) < float(tau_flag)
                )
                full_rows.append({
                    "puzzle_id": pid,
                    "size": header.size_label(),
                    "num_clues": len(header.clues),
                    "initial_status": initial_solved.get("status"),
                    "status": swarm_res.get("status"),
                    "correct": final_correct,
                    "skipped": bool(swarm_res.get("skipped", False)),
                    "rounds": int(swarm_res.get("rounds", 0) or 0),
                    "rolled_back": rollback_rounds > 0,
                    "rollback_rounds": int(rollback_rounds),
                    "rollback_save": rollback_save,
                    "rollback_reasons": rollback_reasons,
                    "verifier_vetoes": int(verifier_vetoes),
                    "verifier_flagged_initial": int(initial_flagged),
                    "verifier_calls_initial": int(len(initial_scores)),
                    "clue_exact": int(final_clue_correct),
                    "clue_total": int(final_clue_total),
                    "rewriter_tokens": int(swarm_res.get("rewriter_generated_tokens", 0) or 0),
                    "parser_b_tokens": int(swarm_res.get("parser_b_generated_tokens", 0) or 0),
                    "extra_decode_tokens": int(swarm_res.get("extra_decode_tokens", 0) or 0),
                    "wall_sec": float(full_wall),
                    "role_events": dict(events),
                })

            peak_rss = _peak_rss_mb(backend.pid) or peak_rss
            out["peak_rss_mb_checkpoints"][f"after_puzzle_{idx}"] = peak_rss
            print(
                f"[{idx}/{len(puzzles)}] {pid} {header.size_label()} "
                f"clues={len(header.clues)} A={initial_solved.get('status')} "
                f"correct={initial_correct} wall={single_wall:.2f}s"
                + (
                    f" full={full_rows[-1]['status']} full_correct={full_rows[-1]['correct']} "
                    f"rollback={full_rows[-1]['rolled_back']}"
                    if full_loop_enabled and full_rows and full_rows[-1]["puzzle_id"] == pid
                    else ""
                ),
                flush=True,
            )
        out["peak_rss_mb"] = peak_rss
        out["peak_rss_mb_checkpoints"]["before_stop"] = _peak_rss_mb(backend.pid)

    # --- aggregate metrics ------------------------------------------------
    n = len(parser_a_rows)
    single_correct = sum(1 for r in parser_a_rows if r["correct"])
    clue_exact = sum(r["clue_exact"] for r in parser_a_rows)
    clue_total = sum(r["clue_total"] for r in parser_a_rows)
    syntax_errors = sum(
        1 for e in tracker.errors if e.get("role") in ("parser_a", "parser_b")
    )
    out["parser_a_single"] = {
        "n": n,
        "correct": int(single_correct),
        "accuracy": (single_correct / n) if n else 0.0,
        "clue_exact": int(clue_exact),
        "clue_total": int(clue_total),
        "clue_exact_accuracy": (clue_exact / clue_total) if clue_total else 0.0,
        "syntax_or_schema_errors": int(syntax_errors),
        "wall_sec_per_puzzle": _summary([r["wall_sec"] for r in parser_a_rows]),
        "status_counts": {
            s: sum(1 for r in parser_a_rows if r["status"] == s)
            for s in sorted({r["status"] for r in parser_a_rows})
        },
        "rows": parser_a_rows,
    }
    if full_loop_enabled:
        full_correct = sum(1 for r in full_rows if r["correct"])
        f_clue_exact = sum(r["clue_exact"] for r in full_rows)
        f_clue_total = sum(r["clue_total"] for r in full_rows)
        out["full_multi_role_loop"] = {
            "n": len(full_rows),
            "correct": int(full_correct),
            "accuracy": (full_correct / len(full_rows)) if full_rows else 0.0,
            "clue_exact": int(f_clue_exact),
            "clue_total": int(f_clue_total),
            "clue_exact_accuracy": (f_clue_exact / f_clue_total) if f_clue_total else 0.0,
            "rollback_rounds": int(sum(r["rollback_rounds"] for r in full_rows)),
            "rollback_saves": int(sum(1 for r in full_rows if r["rollback_save"])),
            "puzzles_with_rollback": int(sum(1 for r in full_rows if r["rolled_back"])),
            "verifier_vetoes": int(sum(r["verifier_vetoes"] for r in full_rows)),
            "verifier_flagged_initial": int(
                sum(r["verifier_flagged_initial"] for r in full_rows)
            ),
            "verifier_calls_initial": int(
                sum(r["verifier_calls_initial"] for r in full_rows)
            ),
            "rollback_reason_counts": {
                reason: sum(
                    1
                    for r in full_rows
                    for x in r["rollback_reasons"]
                    if x == reason
                )
                for reason in sorted({
                    x for r in full_rows for x in r["rollback_reasons"]
                })
            },
            "extra_decode_tokens": int(sum(r["extra_decode_tokens"] for r in full_rows)),
            "wall_sec_per_puzzle": _summary([r["wall_sec"] for r in full_rows]),
            "status_counts": {
                s: sum(1 for r in full_rows if r["status"] == s)
                for s in sorted({r["status"] for r in full_rows})
            },
            "verifier_note": (
                "Calibrated YES/NO log-odds from onb-server first_token_logprobs "
                "(target token ids 14004='YES', 8996='NO'): "
                "log_odds = logp_yes - logp_no, p_yes = sigmoid(log_odds)."
            ),
            "rows": full_rows,
        }
    out["role_call_stats"] = {
        role: tracker.role_summary(role)
        for role in sorted(tracker.calls)
    }
    out["syntax_or_schema_error_count"] = int(syntax_errors)
    out["errors"] = tracker.errors[:100]
    out["error_count"] = len(tracker.errors)
    out["elapsed_sec"] = time.time() - float(started_at)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    global started_at
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument(
        "--model",
        default="/tmp/opencode/qwen2.5-1.5b-instruct-q4_k_m.gguf",
    )
    parser.add_argument(
        "--onb-server-bin",
        default=str(
            Path(__file__).resolve().parents[1].parent
            / "open-neural-bus.cpp/build/onb-server"
        ),
    )
    parser.add_argument("--cartridges-dir", default="/tmp/opencode/onb_carts")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--split-json", default=None)
    parser.add_argument(
        "--puzzle-ids",
        default=None,
        help="Optional comma-separated explicit puzzle ids (overrides --limit/--selection)",
    )
    parser.add_argument(
        "--selection",
        choices=["stratified", "first"],
        default="stratified",
        help="Stratified = 1-per-size lexicographically first; first = lexicographic first-N",
    )
    parser.add_argument("--seed", type=int, default=SELECTION_SEED)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--server-log", default=None)
    parser.add_argument(
        "--single-only",
        action="store_true",
        help="Run only Parser A single-cartridge path (skip Verifier/Rewriter/Parser B loop)",
    )
    args = parser.parse_args(argv)
    started_at = time.time()
    result = run_smoke(args)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    summary = {
        "out_json": str(out_path),
        "puzzles": result["parser_a_single"]["n"],
        "parser_a_correct": result["parser_a_single"]["correct"],
        "parser_a_accuracy": result["parser_a_single"]["accuracy"],
        "clue_exact": result["parser_a_single"]["clue_exact"],
        "clue_total": result["parser_a_single"]["clue_total"],
        "syntax_or_schema_errors": result["syntax_or_schema_error_count"],
        "peak_rss_mb": result.get("peak_rss_mb"),
        "idle_probe": result.get("idle_probe"),
        "security_override_probe": result.get("security_override_probe"),
    }
    if "full_multi_role_loop" in result:
        summary["full_loop_correct"] = result["full_multi_role_loop"]["correct"]
        summary["full_loop_accuracy"] = result["full_multi_role_loop"]["accuracy"]
        summary["rollback_saves"] = result["full_multi_role_loop"]["rollback_saves"]
        summary["rollback_rounds"] = result["full_multi_role_loop"]["rollback_rounds"]
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


started_at = time.time()

if __name__ == "__main__":
    raise SystemExit(main())
