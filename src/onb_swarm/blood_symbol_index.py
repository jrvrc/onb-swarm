"""Deterministic compact Blood API symbol index for reactive retry context.

Indexes one-line public declarations from the pinned Blood v0.0.25 ``std/``
tree (cached locally under ``~/.cache/exp010_blood/``, never committed) plus
the current task package's sibling ``.blood`` files (with the target function
body air-gapped).  Lookup is a pure function of the failing compiler diagnostic
and optional hint: it never reads ``gold_body``, candidate bodies or
``test.jsonl``.  Only ``std/`` and the task's own package are indexed, so
``test.jsonl`` package siblings cannot leak into retry context.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

INDEX_SCHEMA = "onb.blood_symbol_index.v1"
STD_INDEX_CACHE_SCHEMA = "onb.blood_symbol_index.std_cache.v1"
PARSER_VERSION = 2
DEFAULT_BLOOD_REPO = Path("/home/vm/.cache/exp010_blood/blood")
DEFAULT_STD_CACHE = Path("/home/vm/.cache/exp010_blood/symbol_index/std_v0.0.25.json")
DEFAULT_K = 8
DEFAULT_MAX_TOKENS = 256
HEADER = "Relevant Blood API signatures:"

_DECL_RE = re.compile(
    r"^\s*(?P<lead>pub\b(?:\s+(?:shareable|extern|interior_mut|linear|sealed|inline|final|open))*)\s+"
    r"(?P<kind>fn|const|type|struct|enum|service|trait|layer)\s+(?P<rest>.*)$"
)
_NS_RE = re.compile(r"^\s*namespace\s+([A-Za-z_][A-Za-z0-9_.]*)", re.M)
_FN_NAME_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*)(?:<[^>]*>)?\s*\(")
_SERVICE_NAME_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*)")


def _is_test_path(name: str) -> bool:
    low = str(name).lower().replace("\\", "/")
    parts = low.split("/")
    base = parts[-1]
    if "tests" in parts or "test" in parts:
        return True
    if base.endswith("_tests.blood") or base.endswith("_test.blood") or base == "tests.blood":
        return True
    if "_test." in base or base.startswith("test_"):
        return True
    return False


def _protected_spans(text: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    n = len(text)
    i = 0
    while i < n:
        c = text[i]
        nx = text[i + 1] if i + 1 < n else ""
        if c == "/" and nx == "/":
            j = text.find("\n", i)
            j = n if j < 0 else j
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


def _line_depths(text: str) -> List[int]:
    starts = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            starts.append(i + 1)
    depths: List[int] = []
    depth = 0
    pidx = 0
    protected = _protected_spans(text)
    n = len(text)
    line_idx = 0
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


def _brace_pairs(text: str) -> Dict[int, int]:
    protected = _protected_spans(text)
    stack: List[int] = []
    pairs: Dict[int, int] = {}
    pidx = 0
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
    return pairs


def _air_gap(source: str, inner_start: Any, inner_end: Any) -> str:
    try:
        a = int(inner_start)
        b = int(inner_end)
    except (TypeError, ValueError):
        return source
    if a < 0 or b <= a or b > len(source):
        return source
    return source[:a] + re.sub(r"[^\n]", " ", source[a:b]) + source[b:]


def _compact_sig(line: str, kind: str, start_at: int = 0) -> str:
    raw = line[start_at:].strip()
    if not raw:
        return ""
    if kind in ("struct", "enum", "service", "trait", "layer"):
        # Keep the declaration head only (drop body), one line.
        out = []
        for ch in raw:
            if ch == "{":
                break
            out.append(ch)
        sig = "".join(out).strip()
        return re.sub(r"\s+", " ", sig)
    if kind == "fn":
        # Find the function-body opening brace, skipping needs/fails/ensures blocks.
        i = 0
        n = len(raw)
        pairs = _brace_pairs(raw)
        result = raw
        while i < n:
            if raw[i] == ";":
                result = raw[:i]
                break
            if raw[i] == "{":
                word_m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", raw[max(0, i - 60) : i])
                word = word_m.group(1) if word_m else ""
                if word in ("needs", "fails", "ensures") and i in pairs:
                    i = pairs[i] + 1
                    continue
                result = raw[:i]
                break
            i += 1
        sig = result.strip().rstrip(";").rstrip("{").strip()
        return re.sub(r"\s+", " ", sig)
    # const / type: keep one-line declaration through ';' or '=' expression.
    if ";" in raw:
        raw = raw.split(";", 1)[0]
    sig = raw.strip().rstrip(";").strip()
    return re.sub(r"\s+", " ", sig)


def _combined_decl_line(lines: Sequence[str], idx: int) -> str:
    line = lines[idx]
    if line.count("(") <= line.count(")"):
        return line
    parts = [line]
    for j in range(idx + 1, min(len(lines), idx + 12)):
        nxt = lines[j]
        parts.append(nxt)
        if nxt.strip().endswith("{") or nxt.strip().endswith(";"):
            break
        joined = " ".join(parts)
        if joined.count("(") <= joined.count(")"):
            break
    return " ".join(p.strip() for p in parts)


def _canonical_name(raw_name: str, namespace: str) -> str:
    name = raw_name.strip()
    if not name:
        return ""
    if name.startswith("std."):
        return name
    if namespace:
        if name.startswith(namespace + "."):
            return name
        return f"{namespace}.{name}"
    return name


def _qualify_signature(sig: str, raw_name: str, full_name: str) -> str:
    if not sig or not raw_name or raw_name == full_name:
        return sig
    pat = re.compile(r"(?<![A-Za-z0-9_.])" + re.escape(raw_name) + r"(?![A-Za-z0-9_])")
    return pat.sub(full_name, sig, count=1)


@dataclass(frozen=True)
class SymbolEntry:
    full_name: str
    short_name: str
    kind: str
    signature: str
    source: str
    file: str
    line: int
    namespace: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _message_namespace(text: str) -> str:
    m = _NS_RE.search(text)
    return m.group(1) if m else ""


def build_file_entries(
    rel_file: str,
    source: str,
    *,
    source_kind: str = "std",
    namespace: Optional[str] = None,
) -> List[SymbolEntry]:
    """Extract compact public declarations from one Blood source file."""
    lines = source.splitlines()
    if not lines:
        return []
    ns = _message_namespace(source) if namespace is None else namespace
    depths = _line_depths(source)
    pairs = _brace_pairs(source)
    # Map line number (1-based) -> char offset of line start.
    starts = [0]
    for i, ch in enumerate(source):
        if ch == "\n":
            starts.append(i + 1)
    entries: List[SymbolEntry] = []
    service_stack: List[Tuple[int, str, int]] = []  # (end_line_idx0, full_name, depth)
    line_count = len(lines)
    for idx, line in enumerate(lines):
        depth = depths[idx] if idx < len(depths) else 0
        # Pop ended service/trait blocks.
        while service_stack and idx > service_stack[-1][0]:
            service_stack.pop()
        stripped = line.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith("/*"):
            continue
        # Methods inside the active public service/trait block (depth 1 relative).
        if service_stack and depth == 1:
            m = re.match(r"^(?:pub\s+)?fn\s+(?P<rest>.*)$", stripped)
            if m:
                rest = m.group("rest")
                name_m = _FN_NAME_RE.match(rest)
                if name_m:
                    method_name = name_m.group(1)
                    svc = service_stack[-1][1]
                    full = f"{svc}.{method_name}"
                    decl_line = _combined_decl_line(lines, idx)
                    sig = _compact_sig(decl_line, "fn", decl_line.find("fn "))
                    sig = _qualify_signature(sig, method_name, full)
                    entries.append(
                        SymbolEntry(
                            full_name=full,
                            short_name=method_name.split(".")[-1],
                            kind="method",
                            signature=sig,
                            source=source_kind,
                            file=rel_file,
                            line=idx + 1,
                            namespace=ns,
                        )
                    )
            continue
        if depth != 0:
            continue
        decl_line = _combined_decl_line(lines, idx)
        m = _DECL_RE.match(decl_line)
        if not m:
            continue
        kind = m.group("kind")
        rest = m.group("rest").strip()
        if kind == "fn":
            nm = _FN_NAME_RE.match(rest)
            raw_name = nm.group(1) if nm else (rest.split()[0] if rest else "")
        else:
            nm = _SERVICE_NAME_RE.match(rest)
            raw_name = nm.group(1) if nm else (rest.split()[0] if rest else "")
        if not raw_name:
            continue
        full = _canonical_name(raw_name, ns)
        sig = _compact_sig(decl_line, kind)
        sig = _qualify_signature(sig, raw_name, full)
        if not sig:
            continue
        entries.append(
            SymbolEntry(
                full_name=full,
                short_name=raw_name.split(".")[-1],
                kind=kind,
                signature=sig,
                source=source_kind,
                file=rel_file,
                line=idx + 1,
                namespace=ns,
            )
        )
        # Register a public service/trait block to capture its methods.
        if kind in ("service", "trait"):
            brace = decl_line.find("{")
            if brace >= 0:
                # Find absolute offset of brace in source using line start.
                abs_open = starts[idx] + brace if idx < len(starts) else -1
                if abs_open in pairs:
                    close_abs = pairs[abs_open]
                    # Convert close offset to line index.
                    close_line = source.count("\n", 0, close_abs)
                    service_stack.append((close_line, full, depth))
    return entries


def build_std_entries(std_dir: Path, *, include_test_files: bool = False) -> List[SymbolEntry]:
    std_dir = Path(std_dir)
    entries: List[SymbolEntry] = []
    files = sorted(p for p in std_dir.rglob("*.blood") if p.is_file())
    for path in files:
        rel = path.relative_to(std_dir).as_posix()
        if not include_test_files and _is_test_path(rel):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        entries.extend(build_file_entries(rel, text, source_kind="std"))
    return sorted(entries, key=lambda e: (e.full_name, e.file, e.line, e.kind, e.signature))


def build_package_entries(
    package_prefix: str,
    files: Mapping[str, str],
    *,
    task: Optional[Mapping[str, Any]] = None,
    include_test_files: bool = True,
) -> List[SymbolEntry]:
    """Index declarations from only the task's own package files (target body air-gapped)."""
    package_prefix = str(package_prefix or "").strip("/")
    if not package_prefix:
        raise ValueError("package_prefix is required for package indexing")
    task_file = ""
    inner_start: Any = None
    inner_end: Any = None
    if task is not None:
        task_file = str(task.get("file") or "").replace("\\", "/").lstrip("./")
        inner_start = task.get("target_inner_start")
        inner_end = task.get("target_inner_end")
    entries: List[SymbolEntry] = []
    for rel, source in sorted((str(k), str(v)) for k, v in dict(files).items()):
        rel_norm = rel.replace("\\", "/").lstrip("./")
        if not rel_norm.endswith(".blood"):
            continue
        if not include_test_files and _is_test_path(rel_norm):
            continue
        # Path traversal / other-package guard: only relative files inside this package.
        if rel_norm.startswith("../") or rel_norm.startswith("/"):
            continue
        text = str(source or "")
        if task is not None and rel_norm == task_file:
            text = _air_gap(text, inner_start, inner_end)
        entries.extend(
            build_file_entries(
                rel_norm,
                text,
                source_kind=f"package:{package_prefix}",
            )
        )
    return sorted(entries, key=lambda e: (e.full_name, e.file, e.line, e.kind, e.signature))


def _repo_git_commit(repo: Path) -> str:
    try:
        head = (Path(repo) / ".git")
        if head.exists():
            import subprocess

            return subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, timeout=10
            ).strip()
    except Exception:
        pass
    return ""


def load_std_entries(
    blood_repo: Path = DEFAULT_BLOOD_REPO,
    *,
    cache_path: Optional[Path] = DEFAULT_STD_CACHE,
) -> Tuple[List[SymbolEntry], Dict[str, Any]]:
    """Load cached std declarations, rebuilding deterministically when needed."""
    repo = Path(blood_repo)
    std_dir = repo / "std"
    if not std_dir.is_dir():
        raise FileNotFoundError(f"std directory not found: {std_dir}")
    commit = _repo_git_commit(repo)
    meta: Dict[str, Any] = {
        "schema": STD_INDEX_CACHE_SCHEMA,
        "parser_version": PARSER_VERSION,
        "blood_repo": str(repo),
        "blood_commit": commit,
        "include_test_files": False,
    }
    if cache_path is not None:
        cp = Path(cache_path)
        try:
            raw = json.loads(cp.read_text(encoding="utf-8"))
            if (
                isinstance(raw, Mapping)
                and raw.get("schema") == STD_INDEX_CACHE_SCHEMA
                and raw.get("parser_version") == PARSER_VERSION
                and raw.get("blood_commit") == commit
                and raw.get("blood_repo") == str(repo)
                and isinstance(raw.get("entries"), list)
            ):
                entries = [
                    SymbolEntry(**dict(e))
                    for e in raw["entries"]
                    if isinstance(e, Mapping)
                ]
                meta["cache_hit"] = True
                meta["entry_count"] = len(entries)
                return entries, meta
        except Exception:
            pass
    entries = build_std_entries(std_dir, include_test_files=False)
    meta["cache_hit"] = False
    meta["entry_count"] = len(entries)
    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        payload = {**meta, "entries": [e.to_dict() for e in entries]}
        tmp = cp.with_suffix(cp.suffix + ".tmp")
        tmp.write_text(
            json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n",
            encoding="utf-8",
        )
        tmp.replace(cp)
    return entries, meta


def _count_tokens(text: str, tokenizer: Any = None) -> Tuple[int, str]:
    if tokenizer is not None:
        try:
            if hasattr(tokenizer, "encode"):
                ids = tokenizer.encode(text, add_special_tokens=False)
                return int(len(ids)), "tokenizer.encode"
        except Exception:
            pass
        try:
            out = tokenizer(text, add_special_tokens=False)
            if isinstance(out, Mapping) and "input_ids" in out:
                return int(len(out["input_ids"])), "tokenizer.__call__"
        except Exception:
            pass
        if callable(tokenizer):
            try:
                out = tokenizer(text)
                if isinstance(out, int):
                    return int(out), "callable"
            except Exception:
                pass
    return int(len(text.split())), "whitespace_fallback"


def format_signature_block(
    entries: Sequence[SymbolEntry],
    *,
    tokenizer: Any = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> Tuple[str, int, List[SymbolEntry], str]:
    """Format compact ``Relevant Blood API signatures:`` block within token budget."""
    kept: List[SymbolEntry] = []

    def render(seq: Sequence[SymbolEntry]) -> str:
        lines = [HEADER]
        for e in seq:
            sig = re.sub(r"\s+", " ", str(e.signature or "")).strip()
            if len(sig) > 240:
                sig = sig[:237] + "..."
            lines.append(f"- {sig}")
        return "\n".join(lines)

    if not entries:
        block = HEADER
        count, counter = _count_tokens(block, tokenizer)
        if max_tokens >= 0 and count > max_tokens:
            return "", 0, [], counter
        return block, count, kept, counter

    total = len(entries)
    # Greedily keep highest-ranked entries under the token budget.
    for i in range(total, 0, -1):
        candidate = list(entries[:i])
        block = render(candidate)
        count, counter = _count_tokens(block, tokenizer)
        if count <= int(max_tokens):
            kept = candidate
            return block, count, kept, counter
    return "", 0, [], _count_tokens("", tokenizer)[1]


@dataclass
class QuerySpec:
    primary_tokens: List[str] = field(default_factory=list)
    hint_tokens: List[str] = field(default_factory=list)
    module_tokens: List[str] = field(default_factory=list)
    method_tokens: List[str] = field(default_factory=list)
    needed_symbols: List[str] = field(default_factory=list)

    @property
    def all_tokens(self) -> List[str]:
        out: List[str] = []
        for t in (
            self.primary_tokens
            + self.needed_symbols
            + self.module_tokens
            + self.method_tokens
            + self.hint_tokens
        ):
            t = str(t or "").strip("`'\".,;:()[]{}<>")
            if t and t not in out and t not in ("std", "this", "type", "value", "field", "method"):
                out.append(t)
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "primary_tokens": list(self.primary_tokens),
            "hint_tokens": list(self.hint_tokens),
            "module_tokens": list(self.module_tokens),
            "method_tokens": list(self.method_tokens),
            "needed_symbols": list(self.needed_symbols),
            "all_tokens": self.all_tokens,
        }


_DOTTED_RE = re.compile(r"\bstd(?:\.[A-Za-z_][A-Za-z0-9_]*)+")
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*\b")
_BACKTICK_RE = re.compile(r"`([^`]+)`")


_STOP_TOKENS = {
    "std", "this", "type", "value", "field", "method", "it", "the", "on",
    "a", "an", "show", "available", "write", "full", "name", "here", "use",
    "one", "of", "its", "fields", "to", "list", "them", "and", "or", "is",
    "in", "for", "if", "else", "return", "check",
}


def _add_token(lst: List[str], tok: str) -> None:
    tok = str(tok or "").strip("`'\".,;:()[]{}<>")
    tok = tok.replace("()", "")
    if not tok:
        return
    if tok.lower() in _STOP_TOKENS:
        return
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", tok):
        return
    if tok not in lst:
        lst.append(tok)


def _raw_snippet_call(diagnostic: Mapping[str, Any], code_line: int, code_col: int) -> Optional[str]:
    raw = str(diagnostic.get("raw") or "")
    if not raw:
        return None
    lines: List[Tuple[int, str]] = []
    for line in raw.splitlines():
        m = re.match(r"^\s*(\d+)\s*\|\s?(.*)$", line)
        if m:
            lines.append((int(m.group(1)), m.group(2)))
    if not lines:
        return None
    chosen = None
    for ln, text in lines:
        if ln == int(code_line or 0):
            chosen = text
            break
    if chosen is None:
        chosen = lines[0][1]
    col0 = max(0, int(code_col or 1) - 1)
    # Try exact callable at diagnostic column, then nearest dotted callable before it.
    frag = chosen[col0:] if col0 < len(chosen) else ""
    m = re.match(r"([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\s*(?:<[^>]*>)?\s*\(", frag)
    if m:
        return m.group(1)
    prefix = chosen[: col0 + 80]
    hits = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\s*\(", prefix)
    if hits:
        return hits[-1]
    return None


def extract_query(
    diagnostic: Mapping[str, Any],
    *,
    hint_override: Optional[str] = None,
) -> QuerySpec:
    code = str(diagnostic.get("code") or "")
    message = str(diagnostic.get("message") or "")
    hint = str(hint_override) if hint_override is not None else str(diagnostic.get("hint") or "")
    spec = QuerySpec()

    # Strip common trailing source-location suffix "(pkg.fn) at file:line:col (expr N)".
    clean_msg = re.sub(r"\s+\([^()]*\)\s+at\s+\S+\s*(?:\(expr\s+\d+\))?$", "", message)
    clean_msg = re.sub(r"\s+\(expr\s+\d+\)$", "", clean_msg)
    text = clean_msg + " " + hint

    # Raw snippet callable extraction is used only for argument_arity_mismatch,
    # where the diagnostic text does not name the callee.
    try:
        dline = int(diagnostic.get("line") or 0)
        dcol = int(diagnostic.get("col") or 0)
    except (TypeError, ValueError):
        dline, dcol = 0, 0

    if code == "unbound_name":
        m = re.search(
            r"`?([A-Za-z_][A-Za-z0-9_.]*)`?\s+is not bound;\s*did you mean\s+`?([A-Za-z_][A-Za-z0-9_.]*)`?\?",
            message,
        )
        if m:
            _add_token(spec.primary_tokens, m.group(1))
            _add_token(spec.needed_symbols, m.group(2))
            _add_token(spec.hint_tokens, m.group(2))
        else:
            m = re.match(r"^`?([A-Za-z_][A-Za-z0-9_.]*)`?\s+\(", message)
            if m:
                _add_token(spec.primary_tokens, m.group(1))
            else:
                mi = re.match(
                    r"^`?\$?([A-Za-z_][A-Za-z0-9_]*)`?\s+in a string interpolates",
                    clean_msg,
                )
                if mi:
                    _add_token(spec.primary_tokens, mi.group(1))
                    _add_token(spec.method_tokens, mi.group(1))
    elif code == "dot_call":
        m = re.search(r"no method\s+`\.?([A-Za-z_][A-Za-z0-9_]*)`\s+on\s+`?([A-Za-z_][A-Za-z0-9_.]*)`?", clean_msg)
        if m:
            method, recv = m.group(1), m.group(2)
            _add_token(spec.primary_tokens, f"{recv}.{method}")
            _add_token(spec.module_tokens, recv)
            _add_token(spec.method_tokens, method)
            avail_m = re.search(r"available:\s*([^)]*)", clean_msg)
            if avail_m:
                for name in re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)`", avail_m.group(1)):
                    _add_token(spec.hint_tokens, f"{recv}.{name}")
                    _add_token(spec.needed_symbols, f"{recv}.{name}")
            dym = re.search(r"did you mean\s+`([A-Za-z_][A-Za-z0-9_]*)`\?", clean_msg)
            if dym:
                _add_token(spec.needed_symbols, f"{recv}.{dym.group(1)}")
                _add_token(spec.hint_tokens, f"{recv}.{dym.group(1)}")
        else:
            m = re.search(r"leading-dot call\s+\.([A-Za-z_][A-Za-z0-9_]*)", clean_msg)
            if m:
                _add_token(spec.primary_tokens, m.group(1))
                _add_token(spec.method_tokens, m.group(1))
    elif code == "unknown_field":
        m = re.search(r"no\s+`([A-Za-z_][A-Za-z0-9_]*)`\s+field\s+on\s+([^:]+)", clean_msg)
        if m:
            _add_token(spec.primary_tokens, m.group(1))
            _add_token(spec.method_tokens, m.group(1))
            on_type = m.group(2).strip()
            for t in _IDENT_RE.findall(on_type):
                _add_token(spec.module_tokens, t)
        m = re.search(r"no variant\s+`([A-Za-z_][A-Za-z0-9_]*)`\s+on\s+([A-Za-z_][A-Za-z0-9_.]*)", clean_msg)
        if m:
            _add_token(spec.primary_tokens, m.group(1))
            _add_token(spec.method_tokens, m.group(1))
            _add_token(spec.module_tokens, m.group(2))
            _add_token(spec.needed_symbols, m.group(2))
        dym = re.search(r"did you mean\s+`([A-Za-z_][A-Za-z0-9_]*)`\?", clean_msg)
        if dym:
            _add_token(spec.needed_symbols, dym.group(1))
            _add_token(spec.hint_tokens, dym.group(1))
    elif code == "type_mismatch":
        m = re.search(r"expected\s+`([^`]+)`,\s*found\s+`([^`]+)`", clean_msg)
        if m:
            for typ in (m.group(1), m.group(2)):
                base = re.split(r"[<\s,(]", typ.strip())[0]
                _add_token(spec.primary_tokens, base)
                _add_token(spec.module_tokens, base)
        for meth in re.findall(r"\.([A-Za-z_][A-Za-z0-9_]*)\(\)", clean_msg + " " + hint):
            _add_token(spec.method_tokens, meth)
            _add_token(spec.hint_tokens, meth)
    elif code == "argument_arity_mismatch":
        callable_name = _raw_snippet_call(diagnostic, dline, dcol)
        if callable_name:
            _add_token(spec.primary_tokens, callable_name)
            _add_token(spec.needed_symbols, callable_name)
            if "." in callable_name:
                _add_token(spec.module_tokens, callable_name.rsplit(".", 1)[0])
                _add_token(spec.method_tokens, callable_name.rsplit(".", 1)[1])

    # Backticked code examples and dotted std paths from the compiler hint are
    # strong needed-symbol signals; message tokens are handled by code patterns.
    for bt in _BACKTICK_RE.findall(hint):
        for tok in _DOTTED_RE.findall(bt):
            _add_token(spec.hint_tokens, tok)
            _add_token(spec.needed_symbols, tok)
    for tok in _DOTTED_RE.findall(hint):
        _add_token(spec.hint_tokens, tok)
        _add_token(spec.needed_symbols, tok)
    # For an unbound name without an explicit did-you-mean target, the primary
    # token itself is the needed symbol (e.g. a missing package-local helper).
    if code == "unbound_name" and "did you mean" not in clean_msg.lower():
        for tok in spec.primary_tokens:
            _add_token(spec.needed_symbols, tok)
    return spec


def _levenshtein_bounded(a: str, b: str, max_dist: int = 3) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > max_dist:
        return max_dist + 1
    if len(a) > len(b):
        a, b = b, a
    prev = list(range(len(a) + 1))
    for i, cb in enumerate(b, 1):
        cur = [i]
        row_min = i
        for j, ca in enumerate(a, 1):
            cost = 0 if ca == cb else 1
            val = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            cur.append(val)
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev = cur
    return prev[-1]


def _name_parts(tok: str) -> List[str]:
    return [p for p in re.split(r"[._]+", str(tok or "")) if p]


def _is_subsequence_match(query: str, full: str) -> bool:
    if not query or "." not in query:
        return False
    q_parts = [p for p in query.split(".") if p]
    e_parts = [p for p in full.split(".") if p]
    if not q_parts or not e_parts:
        return False
    # All query parts appear in order as components of the entry (supports
    # std.path.is_absolute -> std.path.OsPath.is_absolute).
    it = iter(e_parts)
    return all(any(q == p for p in it) for q in q_parts)


def _entry_score(entry: SymbolEntry, query: QuerySpec) -> Tuple[float, str]:
    full = entry.full_name
    short = entry.short_name
    full_lower = full.lower()
    short_lower = short.lower()
    score = 0.0
    reasons: List[str] = []

    def add(val: float, reason: str) -> None:
        nonlocal score
        score += val
        if reason and reason not in reasons:
            reasons.append(reason)

    # Exact symbol tiers.
    for tok in query.primary_tokens:
        t = tok.strip("`")
        tl = t.lower()
        if tl == full_lower:
            add(1200.0, f"exact_full:{t}")
        elif tl == short_lower or (full_lower.endswith("." + tl)):
            add(900.0, f"exact_suffix:{t}")
        elif "." not in t and t == short:
            add(700.0, f"exact_short:{t}")
        elif _is_subsequence_match(tl, full_lower):
            add(620.0, f"query_parts:{t}")
        elif tl.startswith("std.") and full_lower.startswith(tl + "."):
            add(520.0, f"module_prefix:{t}")
        elif tl.endswith("." + short_lower):
            add(480.0, f"module_suffix:{t}")

    for tok in query.needed_symbols:
        t = tok.strip("`")
        tl = t.lower()
        if tl == full_lower:
            add(1000.0, f"needed_exact:{t}")
        elif tl == short_lower or full_lower.endswith("." + tl):
            add(760.0, f"needed_suffix:{t}")
        elif _is_subsequence_match(tl, full_lower):
            add(600.0, f"needed_parts:{t}")
        elif "." in tl and (
            full_lower.startswith(tl.rsplit(".", 1)[0] + ".")
            and tl.rsplit(".", 1)[1] == short_lower
        ):
            add(520.0, f"needed_method:{t}")

    for tok in query.module_tokens:
        t = tok.strip("`")
        tl = t.lower()
        if tl == full_lower:
            add(700.0, f"module_exact:{t}")
        elif full_lower.startswith(tl + "."):
            add(90.0, f"module_prefix:{t}")
        elif full_lower.endswith("." + tl):
            add(70.0, f"module_suffix:{t}")
        elif "." in tl and _is_subsequence_match(tl, full_lower):
            add(60.0, f"module_parts:{t}")

    for tok in query.method_tokens:
        t = tok.strip("`")
        tl = t.lower()
        if tl == short_lower:
            add(140.0, f"method_exact:{t}")
        elif _levenshtein_bounded(tl, short_lower, 2) <= 2:
            add(45.0, f"method_edit:{t}")
        else:
            qparts = set(_name_parts(tl))
            eparts = set(_name_parts(short_lower))
            overlap = len(qparts & eparts)
            if overlap >= 1 and full_lower.startswith("std."):
                add(22.0 * overlap, f"method_overlap:{t}")

    for tok in query.hint_tokens:
        t = tok.strip("`")
        tl = t.lower()
        if tl == full_lower:
            add(760.0, f"hint_exact_full:{t}")
        elif tl == short_lower or full_lower.endswith("." + tl):
            add(560.0, f"hint_exact_suffix:{t}")
        elif _is_subsequence_match(tl, full_lower):
            add(430.0, f"hint_parts:{t}")
        elif tl.startswith("std.") and full_lower.startswith(tl + "."):
            add(260.0, f"hint_prefix:{t}")
        elif "." in tl and "." in full_lower:
            qmod, qlast = tl.rsplit(".", 1)
            emod, elast = full_lower.rsplit(".", 1)
            if qlast == elast and (qmod == emod or qmod.endswith("." + emod) or emod.endswith("." + qmod)):
                add(420.0, f"hint_method_module:{t}")
            elif _levenshtein_bounded(qlast, elast, 2) <= 2 and (
                qmod == emod or qmod.endswith("." + emod) or emod.endswith("." + qmod)
            ):
                add(200.0, f"hint_method_edit:{t}")
            else:
                # Token overlap on dotted components.
                qparts = set(_name_parts(tl))
                eparts = set(_name_parts(full_lower))
                overlap = len(qparts & eparts)
                if overlap >= 2:
                    add(35.0 * overlap, f"hint_token_overlap:{t}")

    # Bounded edit-distance / token-overlap fallback for typos and inexact names.
    for tok in query.all_tokens:
        t = tok.strip("`")
        tl = t.lower()
        last = tl.rsplit(".", 1)[-1]
        if len(last) >= 4:
            d_short = _levenshtein_bounded(last, short_lower, 2)
            if d_short <= 2 and d_short > 0:
                add(140.0 - 25.0 * d_short, f"edit_short:{t}")
            d_full = _levenshtein_bounded(tl, full_lower, 2) if len(tl) >= 5 else 3
            if d_full <= 2 and d_full > 0:
                add(120.0 - 25.0 * d_full, f"edit_full:{t}")
        qparts = set(_name_parts(tl))
        eparts = set(_name_parts(full_lower))
        overlap = len(qparts & eparts)
        # Keep generic overlap small; module + method exact tiers dominate.
        if overlap >= 2 and full_lower.startswith("std."):
            add(18.0 * overlap, f"token_overlap:{t}")
        elif overlap >= 1 and full_lower.startswith("std.") and len(last) >= 4:
            add(6.0 * overlap, f"token_overlap:{t}")

    kind_bonus = {
        "fn": 8.0,
        "method": 7.0,
        "const": 5.0,
        "type": 5.0,
        "struct": 4.0,
        "enum": 4.0,
        "service": 3.0,
        "trait": 3.0,
        "layer": 2.0,
    }.get(entry.kind, 0.0)
    score += kind_bonus
    return score, ",".join(reasons[:4])


@dataclass
class LookupResult:
    k: int
    query: Dict[str, Any]
    entries: List[Dict[str, Any]]
    block: str
    token_count: int
    token_counter: str
    token_budget: int
    schema: str = INDEX_SCHEMA

    @property
    def top_names(self) -> List[str]:
        return [str(e.get("full_name")) for e in self.entries]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "k": self.k,
            "query": self.query,
            "entries": self.entries,
            "block": self.block,
            "token_count": self.token_count,
            "token_counter": self.token_counter,
            "token_budget": self.token_budget,
        }


class BloodSymbolIndex:
    """Deterministic std + task-own-package declaration index."""

    def __init__(
        self,
        entries: Sequence[SymbolEntry],
        *,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        # Stable deterministic order independent of input order.
        self.entries: Tuple[SymbolEntry, ...] = tuple(
            sorted(
                entries,
                key=lambda e: (
                    e.full_name,
                    e.file,
                    e.line,
                    e.kind,
                    e.signature,
                    e.source,
                ),
            )
        )
        self.metadata: Dict[str, Any] = dict(metadata or {})

    @classmethod
    def for_task(
        cls,
        task: Mapping[str, Any],
        package_files: Mapping[str, str],
        *,
        blood_repo: Path = DEFAULT_BLOOD_REPO,
        std_entries: Optional[Sequence[SymbolEntry]] = None,
        std_cache_path: Optional[Path] = DEFAULT_STD_CACHE,
        include_test_files: bool = True,
    ) -> "BloodSymbolIndex":
        package_prefix = str(task.get("package") or "").strip("/")
        if not package_prefix:
            raise ValueError("task['package'] is required")
        if std_entries is None:
            std_entries, std_meta = load_std_entries(blood_repo, cache_path=std_cache_path)
        else:
            std_meta = {"entry_count": len(std_entries)}
        pkg_entries = build_package_entries(
            package_prefix,
            package_files,
            task=task,
            include_test_files=include_test_files,
        )
        entries = list(std_entries) + pkg_entries
        meta = {
            "task_id": str(task.get("task_id") or ""),
            "package": package_prefix,
            "std_entries": len(std_entries),
            "package_entries": len(pkg_entries),
            "total_entries": len(entries),
            "blood_repo": str(blood_repo),
            "std_cache_hit": bool(std_meta.get("cache_hit")),
            "indexed_packages": ["std", package_prefix],
            "gold_fields_read": False,
        }
        return cls(entries, metadata=meta)

    def rank(
        self,
        diagnostic: Mapping[str, Any],
        *,
        hint: Optional[str] = None,
        k: int = DEFAULT_K,
    ) -> Tuple[List[Tuple[SymbolEntry, float, str]], QuerySpec]:
        spec = extract_query(diagnostic, hint_override=hint)
        if not spec.all_tokens:
            return [], spec
        scored: List[Tuple[float, str, SymbolEntry]] = []
        for entry in self.entries:
            score, reason = _entry_score(entry, spec)
            if score <= 0.0:
                continue
            scored.append((score, reason, entry))
        scored.sort(
            key=lambda item: (
                -item[0],
                item[2].full_name,
                item[2].file,
                item[2].line,
                item[2].kind,
                item[2].signature,
            )
        )
        out = [(entry, score, reason) for score, reason, entry in scored[: max(0, int(k))]]
        return out, spec

    def lookup(
        self,
        diagnostic: Mapping[str, Any],
        *,
        hint: Optional[str] = None,
        k: int = DEFAULT_K,
        tokenizer: Any = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        body: Optional[str] = None,
        candidate_body: Optional[str] = None,
    ) -> LookupResult:
        """Lookup signatures for a failing diagnostic.

        ``body`` / ``candidate_body`` are accepted only for explicit zero-leak
        invariance checks and are deliberately never read or used.
        """
        _ = body, candidate_body
        ranked, spec = self.rank(diagnostic, hint=hint, k=k)
        entries = [e for e, _, _ in ranked]
        block, token_count, kept, counter = format_signature_block(
            entries, tokenizer=tokenizer, max_tokens=max_tokens
        )
        detail_entries = []
        score_by_id = {id(e): (s, r) for e, s, r in ranked}
        for e in kept:
            s, r = score_by_id.get(id(e), (0.0, ""))
            row = e.to_dict()
            row["score"] = round(float(s), 4)
            row["reason"] = r
            detail_entries.append(row)
        return LookupResult(
            k=int(k),
            query=spec.to_dict(),
            entries=detail_entries,
            block=block,
            token_count=int(token_count),
            token_counter=counter,
            token_budget=int(max_tokens),
        )


def write_lookup_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


__all__ = [
    "DEFAULT_BLOOD_REPO",
    "DEFAULT_K",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_STD_CACHE",
    "HEADER",
    "INDEX_SCHEMA",
    "BloodSymbolIndex",
    "LookupResult",
    "QuerySpec",
    "SymbolEntry",
    "build_file_entries",
    "build_package_entries",
    "build_std_entries",
    "extract_query",
    "format_signature_block",
    "load_std_entries",
]
