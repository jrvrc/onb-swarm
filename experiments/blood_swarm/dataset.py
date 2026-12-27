"""Blood corpus inventory, task extraction, prompts and package-disjoint splits.

All source files come from one pinned Blood release/commit (manifest records
the exact SHA).  Tasks are function-body completion units: the prompt contains
the module namespace, doc comments, type/const declarations, function
signatures (bodies omitted), selected tests, and referenced sibling
declarations; the gold target body is removed from the prompt completely.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

DATASET_SCHEMA = "onb.blood_dataset.v1"
DEFAULT_SPLIT_SEED = 20261227
DEFAULT_PROMPT_TOKEN_CAP = 1800
DEFAULT_BODY_TOKEN_CAP = 900
MIN_TARGET_LINES = 15
MAX_TARGET_LINES = 150
MAX_PACKAGE_LINES = 8000

_DECL_RE = re.compile(
    r"^(?:(?:pub|priv)\s+)?(?:linear\s+)?"
    r"(?P<kind>fn|struct|enum|const|type|trait|extern|service|layer)\b"
)
_IMPL_RE = re.compile(r"^impl\b")
_NS_RE = re.compile(r"^namespace\b")
_TEST_RE = re.compile(r'^test\s+"')
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_body(body: str) -> str:
    return re.sub(r"\s+", " ", str(body or "").strip())


def body_hash(body: str) -> str:
    return hashlib.sha256(normalize_body(body).encode("utf-8")).hexdigest()


def _protected_spans(text: str) -> List[Tuple[int, int]]:
    """Return string/char/comment spans so braces inside them are ignored."""
    spans: List[Tuple[int, int]] = []
    n = len(text)
    i = 0
    while i < n:
        c = text[i]
        nx = text[i + 1] if i + 1 < n else ""
        if c == "/" and nx == "/":
            j = text.find("\n", i)
            if j < 0:
                j = n
            spans.append((i, j))
            i = j
            continue
        if c == "/" and nx == "*":
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            spans.append((i, j))
            i = j
            continue
        if c in ('"', "'"):
            quote = c
            j = i + 1
            esc = False
            while j < n:
                ch = text[j]
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == quote:
                    j += 1
                    break
                j += 1
            spans.append((i, j))
            i = j
            continue
        i += 1
    return spans


def _brace_pairs(text: str) -> Tuple[Dict[int, int], List[int]]:
    """Map opening brace offsets to matching closing offsets (strings/comments skipped)."""
    protected = _protected_spans(text)
    pidx = 0
    stack: List[int] = []
    pairs: Dict[int, int] = {}
    for i, ch in enumerate(text):
        while pidx < len(protected) and i >= protected[pidx][1]:
            pidx += 1
        if pidx < len(protected) and protected[pidx][0] <= i < protected[pidx][1]:
            continue
        if ch == "{":
            stack.append(i)
        elif ch == "}":
            if stack:
                pairs[stack.pop()] = i
    return pairs, protected


def _line_offsets(text: str) -> Tuple[List[int], List[int]]:
    starts = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            starts.append(i + 1)
    ends = [starts[i + 1] - 1 if i + 1 < len(starts) else len(text) for i in range(len(starts))]
    return starts, ends


def _top_level_line_depths(text: str, protected: Sequence[Tuple[int, int]]) -> List[int]:
    starts, _ = _line_offsets(text)
    depths: List[int] = []
    depth = 0
    pidx = 0
    line_idx = 0
    n = len(text)
    for i, ch in enumerate(text):
        while line_idx < len(starts) and starts[line_idx] == i:
            depths.append(depth)
            line_idx += 1
        while pidx < len(protected) and i >= protected[pidx][1]:
            pidx += 1
        if pidx < len(protected) and protected[pidx][0] <= i < protected[pidx][1]:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
    while line_idx < len(starts):
        depths.append(depth)
        line_idx += 1
    return depths


def _last_word_before(text: str, pos: int) -> str:
    chunk = text[max(0, pos - 40):pos]
    m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", chunk)
    return m.group(1) if m else ""


def _find_body_brace(text: str, decl_start: int, pairs: Mapping[int, int]) -> int:
    """Find the function body opening brace, skipping needs/fails/ensures blocks."""
    pos = decl_start
    while True:
        brace = text.find("{", pos)
        if brace < 0:
            return -1
        word = _last_word_before(text, brace)
        if word in ("needs", "fails", "ensures") and brace in pairs:
            pos = pairs[brace] + 1
            continue
        return brace


def _find_first_brace(text: str, decl_start: int, pairs: Mapping[int, int]) -> int:
    brace = text.find("{", decl_start)
    if brace < 0 or brace not in pairs:
        return -1
    return brace


@dataclass
class Item:
    kind: str
    name: str
    doc_start: int
    decl_start: int
    end: int
    brace_open: int = -1
    brace_close: int = -1
    namespace: str = ""
    title: str = ""
    signature: str = ""

    @property
    def inner_start(self) -> int:
        return self.brace_open + 1 if self.brace_open >= 0 else -1

    @property
    def inner_end(self) -> int:
        return self.brace_close if self.brace_close >= 0 else -1


def parse_top_level_items(text: str) -> List[Item]:
    """Parse top-level Blood items (docs/attrs attached, strings/comments safe)."""
    starts, ends = _line_offsets(text)
    pairs, protected = _brace_pairs(text)
    depths = _top_level_line_depths(text, protected)
    items: List[Item] = []
    current_ns = ""
    n_lines = len(starts)
    i = 0
    while i < n_lines:
        if depths[i] != 0:
            i += 1
            continue
        line_start = starts[i]
        line_end = ends[i]
        line = text[line_start:line_end].strip()
        if not line or line.startswith("//") or line.startswith("@") or line.startswith("}"):
            i += 1
            continue
        kind = ""
        match = _DECL_RE.match(line)
        if match:
            kind = match.group("kind")
        elif _IMPL_RE.match(line):
            kind = "impl"
        elif _NS_RE.match(line):
            kind = "namespace"
        elif _TEST_RE.match(line):
            kind = "test"
        else:
            i += 1
            continue
        # Attach contiguous doc/attribute lines immediately above.
        doc_line = i
        j = i - 1
        while j >= 0:
            stripped = text[starts[j]:ends[j]].strip()
            if stripped.startswith("///") or stripped.startswith("@"):
                doc_line = j
                j -= 1
            else:
                break
        doc_start = starts[doc_line]
        decl_start = line_start
        kind_name = kind
        brace_open = -1
        brace_close = -1
        item_end = line_end
        if kind == "namespace":
            m = re.search(r"namespace\s+([A-Za-z0-9_.]+)", line)
            name = m.group(1) if m else ""
            current_ns = name
            item_end = line_end
        elif kind == "test":
            m = re.search(r'test\s+"((?:[^"\\]|\\.)*)"', line)
            name = m.group(1) if m else ""
            brace_open = _find_first_brace(text, decl_start, pairs)
            if brace_open >= 0:
                brace_close = pairs[brace_open]
                item_end = brace_close + 1
        elif kind == "fn":
            m = re.search(r"\bfn\s+([A-Za-z_][A-Za-z0-9_.]*)", text[decl_start:line_end])
            name = m.group(1) if m else ""
            brace_open = _find_body_brace(text, decl_start, pairs)
            if brace_open >= 0:
                brace_close = pairs[brace_open]
                item_end = brace_close + 1
        else:
            m = re.search(rf"\b{kind}\s+([A-Za-z_][A-Za-z0-9_]*)", text[decl_start:line_end])
            if kind == "impl":
                name = re.sub(r"\s+", " ", text[decl_start:line_end]).strip()
            else:
                name = m.group(1) if m else ""
            brace_open = _find_first_brace(text, decl_start, pairs)
            if brace_open >= 0:
                brace_close = pairs[brace_open]
                item_end = brace_close + 1
        signature = text[decl_start:brace_open].rstrip() if brace_open >= 0 else text[decl_start:item_end].rstrip()
        items.append(
            Item(
                kind=kind_name,
                name=name,
                doc_start=doc_start,
                decl_start=decl_start,
                end=item_end,
                brace_open=brace_open,
                brace_close=brace_close,
                namespace=current_ns,
                title=name if kind == "test" else "",
                signature=signature,
            )
        )
        # Advance past the item's last line.
        while i < n_lines and starts[i] < item_end:
            i += 1
    return items


def compact_item(item: Item, text: str, *, target: bool = False) -> str:
    leading = text[item.doc_start:item.decl_start].rstrip()
    if item.kind == "namespace":
        return text[item.decl_start:item.end].strip()
    if item.kind == "fn":
        sig = item.signature.strip()
        body = (
            "\n    // TODO: implement this function body (return ONLY the body statements)\n"
            if target
            else " { ... }"
        )
        head = f"{leading}\n{sig}" if leading else sig
        return head + (body if target else " { ... }")
    if item.kind in ("impl", "trait", "extern", "service", "layer"):
        head = text[item.doc_start:item.brace_open].rstrip() if item.brace_open >= 0 else text[item.doc_start:item.end].rstrip()
        return head + " { ... }"
    if item.kind == "const":
        full = text[item.doc_start:item.end].rstrip()
        if len(full) > 600:
            return full[:560] + " ... // const value truncated"
        return full
    return text[item.doc_start:item.end].rstrip()


def is_test_file(path: Path, text: str) -> bool:
    name = path.name.lower()
    parts = [p.lower() for p in path.parts]
    if "tests" in parts or "test" in parts:
        return True
    if name.endswith("_tests.blood") or name.endswith("_test.blood") or name == "tests.blood":
        return True
    if "_test." in name or name.startswith("test_"):
        return True
    return False


def package_rel_from_path(repo: Path, path: Path, pkg_dirs: Sequence[Path]) -> Optional[Path]:
    best: Optional[Path] = None
    for d in pkg_dirs:
        if path == d or d in path.parents:
            if best is None or len(d.parts) > len(best.parts):
                best = d
    return best


def discover_packages(repo: Path) -> List[Dict[str, Any]]:
    pkg_dirs = sorted(
        p.parent for p in repo.rglob("package.blood") if ".git" not in p.parts
    )
    files_by_pkg: Dict[Path, List[Path]] = defaultdict(list)
    for path in repo.rglob("*.blood"):
        if ".git" in path.parts:
            continue
        owner = package_rel_from_path(repo, path, pkg_dirs)
        if owner is not None:
            files_by_pkg[owner].append(path)
    packages: List[Dict[str, Any]] = []
    for d in pkg_dirs:
        files = [f for f in files_by_pkg.get(d, []) if f.name != "package.blood"]
        rel = d.relative_to(repo).as_posix()
        lines = 0
        size = 0
        for f in files:
            text = f.read_text(encoding="utf-8", errors="replace")
            lines += text.count("\n") + 1
            size += f.stat().st_size
        packages.append(
            {
                "prefix": rel,
                "dir": d,
                "files": files,
                "lines": lines,
                "bytes": size,
                "file_count": len(files),
            }
        )
    return packages


def inventory_corpus(repo: Path) -> Dict[str, Any]:
    files = [p for p in repo.rglob("*.blood") if ".git" not in p.parts]
    by_top: Dict[str, Dict[str, int]] = {}
    total_lines = 0
    total_bytes = 0
    for p in files:
        text = p.read_text(encoding="utf-8", errors="replace")
        lines = text.count("\n") + 1
        size = p.stat().st_size
        total_lines += lines
        total_bytes += size
        top = p.relative_to(repo).parts[0] if len(p.relative_to(repo).parts) > 1 else "(root)"
        entry = by_top.setdefault(top, {"files": 0, "lines": 0, "bytes": 0})
        entry["files"] += 1
        entry["lines"] += lines
        entry["bytes"] += size
    return {
        "extension": ".blood",
        "dot_bl_files": len([p for p in repo.rglob("*.bl") if ".git" not in p.parts]),
        "blood_files": len(files),
        "total_lines": total_lines,
        "total_bytes": total_bytes,
        "by_top_level": dict(sorted(by_top.items(), key=lambda kv: (-kv[1]["files"], kv[0]))),
    }


def package_sandbox_files(pkg: Mapping[str, Any], repo: Path) -> Dict[str, str]:
    """All .blood files at package root or below (skipping nested package roots)."""
    pkg_dir: Path = pkg["dir"]
    nested_roots = [
        p.parent for p in pkg_dir.rglob("package.blood") if p.parent != pkg_dir
    ]
    out: Dict[str, str] = {}
    for f in sorted(pkg_dir.rglob("*.blood")):
        if any(nr == f.parent or nr in f.parents for nr in nested_roots):
            continue
        rel = f.relative_to(pkg_dir).as_posix()
        out[rel] = f.read_text(encoding="utf-8", errors="replace")
    return out


def assemble_candidate_source(source: str, inner_start: int, inner_end: int, body: str) -> str:
    body = str(body or "")
    return source[:inner_start] + "\n" + body + "\n" + source[inner_end:]


def extract_stack_trace_hook() -> None:  # pragma: no cover - placeholder for API symmetry
    return None


def build_task_candidates(
    repo: Path,
    packages: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    prompt_token_cap: int = DEFAULT_PROMPT_TOKEN_CAP,
    body_token_cap: int = DEFAULT_BODY_TOKEN_CAP,
    min_lines: int = MIN_TARGET_LINES,
    max_lines: int = MAX_TARGET_LINES,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Extract unverified function-body tasks + structured drop accounting."""
    drops: Counter = Counter()
    candidates: List[Dict[str, Any]] = []

    def n_tokens(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    for pkg in packages:
        prefix = str(pkg["prefix"])
        pkg_dir: Path = pkg["dir"]
        sandbox_files = package_sandbox_files(pkg, repo)
        parsed: Dict[str, Tuple[str, List[Item]]] = {}
        for rel, text in sandbox_files.items():
            parsed[rel] = (text, parse_top_level_items(text))
        # Precompute compact package declarations for production files.
        prod_rels = [
            rel
            for rel in sandbox_files
            if not is_test_file(Path(rel), sandbox_files[rel])
        ]
        test_rels = [rel for rel in sandbox_files if rel not in prod_rels]
        # Test blocks with full name from namespace + title.
        test_blocks: List[Dict[str, Any]] = []
        for rel in test_rels:
            text, items = parsed[rel]
            for item in items:
                if item.kind != "test":
                    continue
                title = item.title
                ns = item.namespace
                full_name = f"{ns}.{title}" if ns else title
                test_blocks.append(
                    {
                        "file": rel,
                        "title": title,
                        "namespace": ns,
                        "full_name": full_name,
                        "text": text[item.doc_start:item.end].strip(),
                        "item": item,
                        "source": text,
                    }
                )
        # If a production file also contains tests, register them too.
        for rel in prod_rels:
            text, items = parsed[rel]
            for item in items:
                if item.kind != "test":
                    continue
                title = item.title
                ns = item.namespace
                full_name = f"{ns}.{title}" if ns else title
                test_blocks.append(
                    {
                        "file": rel,
                        "title": title,
                        "namespace": ns,
                        "full_name": full_name,
                        "text": text[item.doc_start:item.end].strip(),
                        "item": item,
                        "source": text,
                    }
                )

        for rel in prod_rels:
            text, items = parsed[rel]
            for target_idx, target in enumerate(items):
                if target.kind != "fn":
                    continue
                if target.brace_open < 0 or target.brace_close < 0:
                    drops["fn_without_body"] += 1
                    continue
                body = text[target.inner_start:target.end - 1] if False else text[target.brace_open + 1:target.brace_close]
                line_count = body.count("\n") + 1
                if not (min_lines <= line_count <= max_lines):
                    drops["target_lines_out_of_range"] += 1
                    continue
                body_tokens = n_tokens(body)
                if body_tokens > body_token_cap:
                    drops["target_body_too_long_tokens"] += 1
                    continue
                target_tail = target.name.split(".")[-1]
                # Context: target file compact declarations with target body elided.
                parts: List[str] = []
                for idx, item in enumerate(items):
                    if item.kind == "test":
                        continue
                    parts.append(compact_item(item, text, target=(idx == target_idx)))
                target_file_context = "\n\n".join(parts)
                base_identifiers = set(_IDENT_RE.findall(target_file_context))
                base_identifiers.update(_IDENT_RE.findall(target.name))
                # Select tests whose block or referenced helper mentions the function.
                ref_re = re.compile(rf"\b{re.escape(target_tail)}\b")
                matching_tests = []
                for tb in test_blocks:
                    ttext = tb["source"]
                    titems = parsed[tb["file"]][1]
                    helper_texts = []
                    for it in titems:
                        if it.kind in ("test", "namespace"):
                            continue
                        if it.brace_open >= 0 and it.brace_close > it.brace_open:
                            helper_texts.append((it.name.split(".")[-1], ttext[it.doc_start:it.end]))
                    expanded = tb["text"]
                    for hname, htext in helper_texts:
                        if hname and re.search(rf"\b{re.escape(hname)}\b", tb["text"]):
                            expanded += "\n" + htext
                    if ref_re.search(expanded):
                        matching_tests.append((tb, len(expanded)))
                matching_tests.sort(key=lambda pair: (pair[1], pair[0]["full_name"]))
                selected_tests = [pair[0] for pair in matching_tests[:3]]
                for tb in selected_tests:
                    base_identifiers.update(_IDENT_RE.findall(tb["text"]))
                # Supporting sibling declarations referenced by target file/tests.
                support_blocks: List[str] = []
                for srel in prod_rels:
                    if srel == rel:
                        continue
                    stext, sitems = parsed[srel]
                    ns_line = ""
                    block_parts: List[str] = []
                    for item in sitems:
                        if item.kind in ("test", "namespace"):
                            if item.kind == "namespace":
                                ns_line = text_item_namespace(item, stext)
                            continue
                        declared = set()
                        if item.name:
                            declared.add(item.name)
                            declared.update(item.name.split("."))
                        if item.kind == "impl":
                            declared.update(_IDENT_RE.findall(item.name))
                        if declared & base_identifiers:
                            block_parts.append(compact_item(item, stext))
                    if block_parts:
                        block = "\n".join(([ns_line] if ns_line else []) + block_parts)
                        support_blocks.append(f"// Supporting declarations from {srel}\n{block}")
                # Test helper declarations + test bodies.
                test_context_parts: List[str] = []
                seen_test_files = []
                for tb in selected_tests:
                    if tb["file"] not in seen_test_files:
                        seen_test_files.append(tb["file"])
                        ttext = tb["source"]
                        titems = parsed[tb["file"]][1]
                        helpers = [
                            compact_item(it, ttext)
                            for it in titems
                            if it.kind not in ("test", "namespace")
                        ]
                        if helpers:
                            test_context_parts.append(
                                f"// Test helpers from {tb['file']}\n"
                                + "\n\n".join(helpers)
                            )
                    test_context_parts.append(
                        f"// Test: {tb['full_name']}\n{tb['text']}"
                    )
                test_context = "\n\n".join(test_context_parts)
                test_names = [tb["full_name"] for tb in selected_tests]
                # Build prompt; trim support blocks if over budget.
                instruction = (
                    f"Complete the Blood v0.0.25 function `{target.name}`. "
                    "Return ONLY the missing body statements (no outer braces, no "
                    "function signature, no markdown fences).\n\n"
                )
                lens = f"\n\nTarget function length: {line_count} lines."
                tests_section = (
                    f"\n\nTests (use these as the specification):\n{test_context}"
                    if selected_tests
                    else "\n\nNo unit tests are attached (compile-only task)."
                )

                def make_prompt(support_selected: Sequence[str]) -> str:
                    sections = [instruction + "Module context:\n" + target_file_context]
                    if support_selected:
                        sections.append(
                            "Package declarations referenced by this module:\n"
                            + "\n\n".join(support_selected)
                        )
                    if tests_section:
                        sections.append(tests_section.strip())
                    return "\n\n".join(sections) + lens

                # Greedily keep support blocks that fit (all or subset).
                selected_support: List[str] = []
                prompt = make_prompt(selected_support)
                for block in support_blocks:
                    trial = make_prompt(selected_support + [block])
                    if n_tokens(trial) <= prompt_token_cap:
                        selected_support.append(block)
                        prompt = trial
                prompt_tokens = n_tokens(prompt)
                if prompt_tokens > prompt_token_cap:
                    drops["prompt_too_long"] += 1
                    continue
                gold_norm = normalize_body(body)
                if len(gold_norm) >= 16 and gold_norm in re.sub(r"\s+", " ", prompt):
                    drops["prompt_body_leak"] += 1
                    continue
                task_id = (
                    f"{prefix}::{rel}::{target.name}::{target.decl_start}"
                )
                mode = "test" if test_names else "compile"
                candidates.append(
                    {
                        "task_id": task_id,
                        "package": prefix,
                        "file": rel,
                        "target_name": target.name,
                        "target_start": target.decl_start,
                        "target_inner_start": target.inner_start,
                        "target_inner_end": target.inner_end,
                        "target_lines": line_count,
                        "gold_body": body,
                        "gold_body_sha256": body_hash(body),
                        "prompt": prompt,
                        "prompt_tokens": prompt_tokens,
                        "body_tokens": body_tokens,
                        "mode": mode,
                        "test_names": test_names,
                        "namespace": target.namespace,
                        "target_signature": target.signature,
                        "file_sha256": sha256_text(text),
                    }
                )

    return candidates, {
        "drop_counts": dict(sorted(drops.items())),
        "candidate_count": len(candidates),
    }


def text_item_namespace(item: Item, text: str) -> str:
    return text[item.decl_start:item.end].strip()


def dedupe_candidates(candidates: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    seen: Dict[str, str] = {}
    kept: List[Dict[str, Any]] = []
    dropped = 0
    for task in sorted(candidates, key=lambda t: t["task_id"]):
        h = task["gold_body_sha256"]
        if h in seen:
            dropped += 1
            continue
        seen[h] = task["task_id"]
        kept.append(task)
    return kept, dropped


def build_package_disjoint_splits(
    tasks: Sequence[Mapping[str, Any]],
    *,
    seed: int = DEFAULT_SPLIT_SEED,
    dev_min: int = 40,
    dev_max: int = 60,
    test_min: int = 100,
    test_max: int = 200,
    dev_min_test_mode: int = 0,
    test_min_test_mode: int = 0,
    train_min_test_mode: int = 0,
) -> Dict[str, List[Dict[str, Any]]]:
    """Assign whole package prefixes to train/dev/test with zero overlap."""
    import random

    by_pkg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for task in tasks:
        by_pkg[str(task["package"])].append(dict(task))
    packages = sorted(by_pkg)

    def test_modes(pkg: str) -> int:
        return sum(1 for t in by_pkg[pkg] if str(t.get("mode")) == "test")

    total_test_modes = sum(test_modes(p) for p in packages)

    rng = random.Random(int(seed))
    best_assignment: Optional[Tuple[set, set]] = None
    best_score: Optional[Tuple[int, int, int]] = None
    for attempt in range(50000):
        order = list(packages)
        rng.shuffle(order)
        # Bias test-mode packages early on some attempts to satisfy mode floors.
        if attempt % 3 == 1:
            order.sort(key=lambda p: (0 if test_modes(p) else 1, rng.random()))
        elif attempt % 3 == 2:
            order.sort(key=lambda p: (-test_modes(p), rng.random()))
        dev: set = set()
        test: set = set()
        dcount = tcount = 0
        dmodes = tmodes = 0
        for p in order:
            n = len(by_pkg[p])
            nm = test_modes(p)
            in_dev = dcount < dev_min and dcount + n <= dev_max
            in_test = tcount < test_min and tcount + n <= test_max
            if in_dev and (not in_test or rng.random() < 0.45):
                dev.add(p)
                dcount += n
                dmodes += nm
            elif in_test:
                test.add(p)
                tcount += n
                tmodes += nm
            remaining_test_modes = total_test_modes - dmodes - tmodes
            if (
                dcount >= dev_min
                and tcount >= test_min
                and dmodes >= dev_min_test_mode
                and tmodes >= test_min_test_mode
                and remaining_test_modes >= train_min_test_mode
            ):
                break
        in_ranges = dev_min <= dcount <= dev_max and test_min <= tcount <= test_max
        remaining_test_modes = total_test_modes - dmodes - tmodes
        meets_modes = (
            dmodes >= dev_min_test_mode
            and tmodes >= test_min_test_mode
            and remaining_test_modes >= train_min_test_mode
        )
        if in_ranges and meets_modes:
            best_assignment = (dev, test)
            break
        if in_ranges:
            score = (min(dmodes, dev_min_test_mode), min(tmodes, test_min_test_mode), 0)
            if best_score is None or score > best_score:
                best_score = score
                best_assignment = (dev, test)
    if best_assignment is None:
        raise RuntimeError(
            "unable to find package-disjoint dev/test split within target ranges; "
            f"package task counts={[(p, len(by_pkg[p])) for p in packages]}"
        )
    dev_set, test_set = best_assignment
    # When mode constraints cannot all be met exactly, the best effort still
    # satisfies the strict package-disjoint constraint.
    if dev_set is None or test_set is None:
        raise RuntimeError("split assignment failed")
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    for p in packages:
        split = "dev" if p in dev_set else "test" if p in test_set else "train"
        for task in by_pkg[p]:
            task["split"] = split
            splits[split].append(task)
    for split in splits:
        splits[split].sort(key=lambda t: t["task_id"])
    return splits


def percentile(values: Sequence[int], q: float) -> float:
    if not values:
        return 0.0
    vals = sorted(float(v) for v in values)
    if len(vals) == 1:
        return vals[0]
    idx = (len(vals) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(vals) - 1)
    frac = idx - lo
    return vals[lo] * (1 - frac) + vals[hi] * frac


def split_overlap_report(splits: Mapping[str, Sequence[Mapping[str, Any]]]) -> Dict[str, Any]:
    def collect(split_names: Sequence[str], key: str) -> Dict[str, set]:
        out = {}
        for s in split_names:
            vals: set = set()
            for t in splits.get(s, []):
                v = t.get(key)
                if isinstance(v, list):
                    vals.update(v)
                elif v is not None:
                    vals.add(v)
            out[s] = vals
        return out

    report: Dict[str, Any] = {}
    for key in ("package", "file_sha256", "gold_body_sha256", "task_id"):
        per = collect(("train", "dev", "test"), key)
        shared = {
            "train_dev": len(per["train"] & per["dev"]),
            "train_test": len(per["train"] & per["test"]),
            "dev_test": len(per["dev"] & per["test"]),
        }
        report[key] = {
            "counts": {k: len(v) for k, v in per.items()},
            "shared": shared,
            "zero_overlap": all(v == 0 for v in shared.values()),
        }
    # package prefixes: sharing any exact package is caught by package key.
    report["zero_overlap"] = all(v["zero_overlap"] for v in report.values() if isinstance(v, dict))
    return report


def summarize_tasks(tasks: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    mode_counts = Counter(str(t.get("mode")) for t in tasks)
    prompt_tokens = [int(t.get("prompt_tokens") or 0) for t in tasks]
    body_tokens = [int(t.get("body_tokens") or 0) for t in tasks]
    return {
        "count": len(tasks),
        "mode_counts": dict(mode_counts),
        "prompt_tokens": {
            "total": sum(prompt_tokens),
            "p50": percentile(prompt_tokens, 0.50),
            "p90": percentile(prompt_tokens, 0.90),
            "p99": percentile(prompt_tokens, 0.99),
            "max": max(prompt_tokens) if prompt_tokens else 0,
        },
        "target_body_tokens": {
            "total": sum(body_tokens),
            "p50": percentile(body_tokens, 0.50),
            "p90": percentile(body_tokens, 0.90),
            "p99": percentile(body_tokens, 0.99),
            "max": max(body_tokens) if body_tokens else 0,
        },
    }


def write_splits(
    splits: Mapping[str, Sequence[Mapping[str, Any]]], out_dir: Path
) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}
    for split, rows in splits.items():
        path = out_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        written[split] = path
    return written
