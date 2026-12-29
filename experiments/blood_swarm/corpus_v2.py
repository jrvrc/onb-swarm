"""EXP-010 Phase 1.5 CPU-only corpus expansion helpers.

Everything here is deterministic and CPU-only.  The module reuses the pinned
Blood v0.0.25 source tree and adds:

* workspace-aware package auditing (minimal dependency closure, preserved
  repo-relative paths, isolated temp sandbox);
* faster zero-teacher function-body task extraction with relaxed train caps;
* clean top-level-boundary Blood syntax chunks for Stage A CPT;
* idiom coverage and zero-leakage audit helpers.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import zlib
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from experiments.blood_swarm.dataset import (
    Item,
    _DECL_RE,
    _IMPL_RE,
    _NS_RE,
    _TEST_RE,
    _brace_pairs,
    _last_word_before,
    _line_offsets,
    _top_level_line_depths,
    body_hash,
    compact_item,
    discover_packages,
    is_test_file,
    normalize_body,
    package_sandbox_files,
    parse_top_level_items,
    percentile,
    sha256_file,
    sha256_text,
    summarize_tasks,
)

V2_SCHEMA = "onb.blood_corpus_v2"
V2_TASKS_SCHEMA = "onb.blood_train_tasks.v2"
V2_CPT_SCHEMA = "onb.blood_syntax_cpt.v2"

# Train-only relaxed caps (Phase 1: 1800 prompt / 900 body / 150 lines).
V2_MAX_TARGET_LINES = 250
V2_MIN_TARGET_LINES = 15
V2_BODY_TOKEN_CAP = 1400
V2_PROMPT_TOKEN_CAP = 2400
V2_TOTAL_TOKEN_CAP = 3072

# Syntax CPT chunking bounds.
CPT_MIN_TOKENS = 512
CPT_MAX_TOKENS = 2048
CPT_TARGET_TOTAL_TOKENS = 2_400_000
CPT_DIRS = ("std", "examples", "apps", "tools", "pkg")

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DEP_RE = re.compile(r"\bDep\s*\{")
_HELPER_MAX_HOPS = 3


def _find_body_brace_bounded(
    text: str, decl_start: int, limit: int, pairs: Mapping[int, int]
) -> int:
    pos = decl_start
    while pos < limit:
        brace = text.find("{", pos, limit)
        if brace < 0 or brace not in pairs:
            return -1
        word = _last_word_before(text, brace)
        if word in ("needs", "fails", "ensures", "from") and brace in pairs:
            pos = pairs[brace] + 1
            continue
        return brace
    return -1


def parse_top_level_items_v2(text: str) -> List[Item]:
    """Top-level items with correct end bounds for const/type declarations.

    The Phase 1 parser used the next ``{`` for every non-fn declaration, so a
    top-level ``const`` could swallow the following function's body.  This
    bounded parser keeps each item inside its own declaration span and prevents
    sibling bodies leaking into prompts.
    """
    starts, ends = _line_offsets(text)
    pairs, protected = _brace_pairs(text)
    depths = _top_level_line_depths(text, protected)
    # First pass: locate all declaration lines and attach contiguous docs/attrs.
    raw_items: List[Tuple[str, str, int, int, int, str]] = []
    current_ns = ""
    for i in range(len(starts)):
        if depths[i] != 0:
            continue
        line_start = starts[i]
        line_end = ends[i]
        line = text[line_start:line_end].strip()
        if (
            not line
            or line.startswith("//")
            or line.startswith("@")
            or line.startswith("}")
        ):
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
            continue
        doc_line = i
        j = i - 1
        while j >= 0:
            stripped = text[starts[j]:ends[j]].strip()
            if stripped.startswith("///") or stripped.startswith("@"):
                doc_line = j
                j -= 1
            else:
                break
        raw_items.append(
            (kind, line, i, starts[doc_line], line_start, line_end)
        )
    # Next non-overlapping declaration boundary (next item's doc_start).
    items: List[Item] = []
    used_until = -1
    for idx, (kind, line, line_idx, doc_start, decl_start, line_end) in enumerate(raw_items):
        if decl_start < used_until or line_idx == -1:
            continue
        next_doc = (
            raw_items[idx + 1][3]
            if idx + 1 < len(raw_items)
            else len(text)
        )
        limit = max(line_end + 1, next_doc)
        name = ""
        brace_open = -1
        brace_close = -1
        if kind == "namespace":
            m = re.search(r"namespace\s+([A-Za-z0-9_.]+)", line)
            name = m.group(1) if m else ""
            current_ns = name
            item_end = line_end
        elif kind == "test":
            m = re.search(r'test\s+"((?:[^"\\]|\\.)*)"', line)
            name = m.group(1) if m else ""
            b = text.find("{", decl_start, limit)
            if b >= 0 and b in pairs:
                brace_open = b
                brace_close = pairs[b]
                item_end = brace_close + 1
            else:
                item_end = line_end
        elif kind == "fn":
            m = re.search(r"\bfn\s+([A-Za-z_][A-Za-z0-9_.]*)", text[decl_start:line_end])
            name = m.group(1) if m else ""
            brace_open = _find_body_brace_bounded(text, decl_start, limit, pairs)
            if brace_open >= 0:
                brace_close = pairs[brace_open]
                item_end = brace_close + 1
            else:
                item_end = max(line_end, next_doc - 1)
                item_end = len(text[:item_end].rstrip())
        elif kind in ("const", "type"):
            m = re.search(rf"\b{kind}\s+([A-Za-z_][A-Za-z0-9_]*)", text[decl_start:line_end])
            name = m.group(1) if m else ""
            # Const/type has no trailing declaration block; stop before the next
            # top-level item's docs/attrs.
            slice_end = next_doc if idx + 1 < len(raw_items) else len(text)
            item_end = len(text[:slice_end].rstrip())
            # If a brace belongs to this initializer, retain it in signature.
            b = text.find("{", decl_start, max(line_end, item_end))
            if b >= 0 and b in pairs and pairs[b] < slice_end:
                brace_open = b
                brace_close = pairs[b]
        else:
            m = re.search(rf"\b{kind}\s+([A-Za-z_][A-Za-z0-9_]*)", text[decl_start:line_end])
            if kind == "impl":
                name = re.sub(r"\s+", " ", text[decl_start:line_end]).strip()
            else:
                name = m.group(1) if m else ""
            b = text.find("{", decl_start, limit)
            if b >= 0 and b in pairs:
                brace_open = b
                brace_close = pairs[b]
                item_end = brace_close + 1
            else:
                slice_end = next_doc if idx + 1 < len(raw_items) else len(text)
                item_end = len(text[:slice_end].rstrip())
        if kind == "namespace":
            signature = text[decl_start:item_end].strip()
        elif brace_open >= 0 and kind == "fn":
            signature = text[decl_start:brace_open].rstrip()
        elif brace_open >= 0:
            signature = text[decl_start:brace_open].rstrip()
        else:
            signature = text[decl_start:item_end].rstrip()
        items.append(
            Item(
                kind=kind,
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
        used_until = item_end
    return items


def compact_item_v2(item: Item, text: str, *, target: bool = False) -> str:
    """Same prompt compacting rules, but safe for bounded const items."""
    if item.kind in ("const", "type"):
        full = text[item.doc_start:item.end].rstrip()
        if len(full) > 600:
            return full[:560] + " ... // declaration truncated"
        return full
    return compact_item(item, text, target=target)


def _strip_comments(text: str) -> str:
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        nx = text[i + 1] if i + 1 < n else ""
        if c == "/" and nx == "/":
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        if c == "/" and nx == "*":
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if c in ('"', "'"):
            q = c
            j = i + 1
            esc = False
            while j < n:
                ch = text[j]
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == q:
                    j += 1
                    break
                j += 1
            out.append(text[i:j])
            i = j
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _package_name(package_text: str) -> str:
    clean = _strip_comments(package_text)
    m = re.search(r'\bPackage\s*\{.*?\bname:\s*"([^"]+)"', clean, re.S)
    return m.group(1) if m else ""


def parse_dep_specs(package_text: str) -> List[Tuple[str, Optional[str]]]:
    """Return ``(dep_name, source_path)`` for all Dep blocks (deps + test_deps)."""
    text = _strip_comments(package_text)
    out: List[Tuple[str, Optional[str]]] = []
    for match in _DEP_RE.finditer(text):
        start = match.end() - 1
        depth = 0
        i = start
        n = len(text)
        quote: Optional[str] = None
        esc = False
        while i < n:
            ch = text[i]
            if quote:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == quote:
                    quote = None
            else:
                if ch in ('"', "'"):
                    quote = ch
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        break
            i += 1
        block = text[start + 1:i]
        nm = re.search(r'\bname:\s*"([^"]+)"', block)
        src = re.search(
            r'\bsource:\s*\.Path\s*\{\s*path:\s*"([^"]+)"', block
        )
        if nm:
            out.append((nm.group(1), src.group(1) if src else None))
    return out


@dataclass
class PackageIndex:
    repo: Path
    packages: List[Dict[str, Any]]
    by_prefix: Dict[str, Dict[str, Any]]
    name_map: Dict[str, List[str]]
    deps: Dict[str, List[Tuple[str, Optional[str]]]]

    @classmethod
    def build(cls, repo: Path, packages: Optional[Sequence[Mapping[str, Any]]] = None) -> "PackageIndex":
        pkgs = [dict(p) for p in (packages or discover_packages(repo))]
        by_prefix = {str(p["prefix"]): p for p in pkgs}
        name_map: Dict[str, List[str]] = defaultdict(list)
        deps: Dict[str, List[Tuple[str, Optional[str]]]] = {}
        for p in pkgs:
            prefix = str(p["prefix"])
            manifest = (Path(p["dir"]) / "package.blood").read_text(
                encoding="utf-8", errors="replace"
            )
            p["name"] = _package_name(manifest)
            name_map[p["name"]].append(prefix)
            deps[prefix] = parse_dep_specs(manifest)
        return cls(Path(repo), pkgs, by_prefix, dict(name_map), deps)

    def resolve_dep(self, pkg: Mapping[str, Any], dep: str, src: Optional[str]) -> Optional[str]:
        if src:
            target_dir = (Path(pkg["dir"]) / src).resolve()
            for q in self.packages:
                if Path(q["dir"]).resolve() == target_dir:
                    return str(q["prefix"])
            return None
        candidates = self.name_map.get(dep, [])
        if len(candidates) == 1:
            return candidates[0]
        non_root = [c for c in candidates if c != "."]
        if len(non_root) == 1:
            return non_root[0]
        return None

    def closure(self, prefix: str) -> Tuple[List[str], List[Tuple[str, str, Optional[str]]]]:
        seen: Set[str] = set()
        order: List[str] = []
        q: deque[str] = deque([prefix])
        missing: List[Tuple[str, str, Optional[str]]] = []
        while q:
            cur = q.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            order.append(cur)
            pkg = self.by_prefix[cur]
            for dep, src in self.deps.get(cur, []):
                resolved = self.resolve_dep(pkg, dep, src)
                if resolved is None:
                    missing.append((cur, dep, src))
                elif resolved not in seen:
                    q.append(resolved)
        return sorted(order), missing


def is_excluded_prefix(prefix: str, excluded: Sequence[str]) -> bool:
    """True when prefix is equal-to, inside, or an ancestor of a dev/test prefix."""
    for ex in excluded:
        if (
            prefix == ex
            or prefix.startswith(ex + "/")
            or ex.startswith(prefix + "/")
        ):
            return True
    return False


def _kill_process_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


def _sandbox_parent() -> Path:
    parent = Path(
        os.environ.get("BLOOD_ORACLE_TMPDIR")
        or (Path.home() / ".cache" / "exp010_blood" / "tmp")
    )
    parent.mkdir(parents=True, exist_ok=True)
    return parent


def write_workspace_sandbox(
    index: PackageIndex,
    prefix: str,
    work: Path,
    *,
    max_files: int = 5000,
    max_bytes: int = 80_000_000,
) -> Dict[str, Any]:
    """Materialize a repo-relative minimal workspace closure under ``work``."""
    closure, missing = index.closure(prefix)
    work.mkdir(parents=True, exist_ok=True)
    members = sorted(closure)
    members_text = ", ".join(json.dumps(m) for m in members)
    (work / "workspace.blood").write_text(
        f"Workspace {{\n    members: [{members_text}]\n}}\n", encoding="utf-8"
    )
    files_written = 0
    bytes_written = 0
    for member in closure:
        pkg = index.by_prefix[member]
        files = package_sandbox_files(pkg, index.repo)
        for rel, text in files.items():
            if rel == "package.blood":
                target = work / member / "package.blood" if member != "." else work / "package.blood"
            else:
                target = work / member / rel if member != "." else work / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            data = text.encode("utf-8", errors="replace")
            files_written += 1
            bytes_written += len(data)
            if files_written > max_files or bytes_written > max_bytes:
                raise ValueError(
                    f"workspace closure too large for {prefix}: "
                    f"files>{max_files} or bytes>{max_bytes}"
                )
            target.write_bytes(data)
    return {
        "closure": closure,
        "missing_deps": missing,
        "files": files_written,
        "bytes": bytes_written,
    }


def _run_workspace_command(
    work: Path,
    sandbox: Path,
    blood_bin: str,
    args: Sequence[str],
    timeout_s: float,
) -> Dict[str, Any]:
    home = sandbox / "home"
    cache = home / ".cache"
    tmp = sandbox / "tmp"
    db = sandbox / "db"
    for d in (home, cache, tmp, db):
        d.mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(home),
        "TMPDIR": str(tmp),
        "XDG_CACHE_HOME": str(cache),
        "BLOOD_DB": str(db),
        "BLOOD_NO_VERDICT_CACHE": "1",
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
        "HTTP_PROXY": "http://127.0.0.1:9",
        "HTTPS_PROXY": "http://127.0.0.1:9",
        "ALL_PROXY": "http://127.0.0.1:9",
        "NO_PROXY": "",
    }
    proc = subprocess.Popen(
        [blood_bin, *args],
        cwd=str(work),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_group(proc)
        try:
            stdout, stderr = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
    payload: Optional[Dict[str, Any]] = None
    parse_error = ""
    if stdout and stdout.strip():
        try:
            loaded = json.loads(stdout)
            if isinstance(loaded, dict):
                payload = loaded
            else:
                parse_error = "json_not_object"
        except ValueError as exc:
            parse_error = f"invalid_json:{exc}"
    else:
        parse_error = "empty_stdout"
    return {
        "timed_out": timed_out,
        "returncode": proc.returncode if not timed_out else None,
        "payload": payload,
        "parse_error": parse_error,
        "stdout_head": (stdout or "")[:1200],
        "stderr_head": (stderr or "")[:1200],
    }


def _classify_refusal(payload: Mapping[str, Any], rc: Optional[int]) -> Dict[str, str]:
    error = str(payload.get("error") or "")
    message = str(payload.get("message") or "")
    diags = [str(x) for x in (payload.get("diagnostics") or [])]
    if diags and not message:
        message = diags[0]
    code = ""
    if diags:
        m = re.search(r"rejected\s+([A-Za-z0-9_.-]+)", diags[0])
        if m:
            code = m.group(1)
    if error == "workspace_refused":
        reason = "workspace_refused"
    elif payload.get("ok"):
        reason = "ok"
    elif code:
        reason = f"check_fail:{code}"
    elif error:
        reason = f"error:{error}"
    elif rc not in (0, None):
        reason = f"check_fail:rc{rc}"
    else:
        reason = "check_fail:unknown"
    return {"reason": reason, "error": error, "code": code, "message": message[:400]}


def audit_package_workspace(
    index: PackageIndex,
    prefix: str,
    blood_bin: str,
    *,
    timeout_s: float = 90.0,
    run_lint: bool = False,
) -> Dict[str, Any]:
    """Run workspace-aware ``blood check`` (and optional lint) for one package."""
    started = time.monotonic()
    try:
        closure, missing = index.closure(prefix)
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "package": prefix,
            "ok": False,
            "reason": "closure_error",
            "error": repr(exc),
            "seconds": round(time.monotonic() - started, 3),
        }
    if missing:
        return {
            "package": prefix,
            "ok": False,
            "reason": "missing_dep",
            "error": str(missing[:6]),
            "closure": closure,
            "seconds": round(time.monotonic() - started, 3),
        }
    sandbox = Path(tempfile.mkdtemp(prefix="pkg_v2_", dir=_sandbox_parent()))
    try:
        work = sandbox / "work"
        try:
            materialized = write_workspace_sandbox(index, prefix, work)
        except ValueError as exc:
            return {
                "package": prefix,
                "ok": False,
                "reason": "closure_too_large",
                "error": str(exc),
                "seconds": round(time.monotonic() - started, 3),
            }
        run = _run_workspace_command(
            work,
            sandbox,
            blood_bin,
            ("check", "--json", "--no-color"),
            timeout_s,
        )
        if run["timed_out"]:
            return {
                "package": prefix,
                "ok": False,
                "reason": "timeout",
                "timeout_s": timeout_s,
                **materialized,
                "seconds": round(time.monotonic() - started, 3),
            }
        payload = run["payload"] or {}
        if run["payload"] is None:
            return {
                "package": prefix,
                "ok": False,
                "reason": "check_json_parse",
                "error": run["parse_error"],
                "returncode": run["returncode"],
                "stdout_head": run["stdout_head"],
                "stderr_head": run["stderr_head"],
                **materialized,
                "seconds": round(time.monotonic() - started, 3),
            }
        classified = _classify_refusal(payload, run["returncode"])
        out: Dict[str, Any] = {
            "package": prefix,
            "ok": bool(payload.get("ok")),
            **classified,
            "returncode": run["returncode"],
            **materialized,
            "seconds": round(time.monotonic() - started, 3),
        }
        if out["ok"] and run_lint:
            lint_run = _run_workspace_command(
                work,
                sandbox,
                blood_bin,
                ("lint", "--json", "--no-color"),
                timeout_s,
            )
            lint_payload = lint_run["payload"] or {}
            lint_errors = int(lint_payload.get("errors") or 0)
            out["lint_ok"] = bool(
                not lint_run["timed_out"]
                and lint_run["payload"] is not None
                and lint_errors == 0
            )
            out["lint_errors"] = lint_errors
        return out
    finally:
        shutil.rmtree(sandbox, ignore_errors=True)


def verify_package_tests_workspace(
    index: PackageIndex,
    prefix: str,
    test_names: Sequence[str],
    blood_bin: str,
    *,
    timeout_s: float = 120.0,
) -> Dict[str, Any]:
    """Run selected tests for a package in a workspace-aware sandbox.

    Returns ``{"executed": bool, "passed": {name: bool}, "failed": [...],
    "timed_out": bool, "error": str, "seconds": float}``.
    """
    started = time.monotonic()
    names = [str(n) for n in test_names if str(n).strip()]
    if not names:
        return {
            "executed": True,
            "passed": {},
            "failed": [],
            "timed_out": False,
            "error": "",
            "seconds": 0.0,
        }
    sandbox = Path(tempfile.mkdtemp(prefix="pkg_test_", dir=_sandbox_parent()))
    try:
        work = sandbox / "work"
        try:
            write_workspace_sandbox(index, prefix, work)
        except Exception as exc:
            return {
                "executed": False,
                "passed": {},
                "failed": [],
                "timed_out": False,
                "error": f"sandbox:{exc}",
                "seconds": round(time.monotonic() - started, 3),
            }
        args = (
            "test",
            "--engine",
            "vm",
            "--json",
            "--no-color",
            *names,
        )
        run = _run_workspace_command(work, sandbox, blood_bin, args, timeout_s)
        if run["timed_out"]:
            return {
                "executed": False,
                "passed": {},
                "failed": [],
                "timed_out": True,
                "error": "timeout",
                "seconds": round(time.monotonic() - started, 3),
            }
        payload = run["payload"]
        if payload is None:
            return {
                "executed": False,
                "passed": {},
                "failed": [],
                "timed_out": False,
                "error": run.get("parse_error") or "missing_payload",
                "stdout_head": run.get("stdout_head"),
                "stderr_head": run.get("stderr_head"),
                "seconds": round(time.monotonic() - started, 3),
            }
        passed_map: Dict[str, bool] = {}
        failed: List[str] = []
        for choice in payload.get("choices") or []:
            if not isinstance(choice, Mapping):
                continue
            name = str(choice.get("name") or "")
            obs = choice.get("observation")
            obs = obs if isinstance(obs, Mapping) else {}
            stop = str(obs.get("stop") or "")
            refusal = str(choice.get("refusal") or "")
            ok = (not refusal) and stop in ("Complete", "Passed")
            if name:
                passed_map[name] = ok
                if not ok:
                    failed.append(name)
        refused_tests = [
            str(r.get("test") or r.get("name") or r)
            for r in (payload.get("refusals") or [])
        ]
        executed = bool(
            not run["timed_out"] and (passed_map or refused_tests)
        )
        return {
            "executed": executed,
            "passed": passed_map,
            "failed": failed,
            "refused": refused_tests,
            "returncode": run.get("returncode"),
            "payload_ok": bool(payload.get("ok")),
            "executed_count": int(payload.get("executed") or 0),
            "passed_count": int(payload.get("passed") or 0),
            "failed_count": int(payload.get("failed") or 0),
            "seconds": round(time.monotonic() - started, 3),
            "error": "" if executed else "no_test_results",
        }
    finally:
        shutil.rmtree(sandbox, ignore_errors=True)


def audit_packages_workspace(
    index: PackageIndex,
    prefixes: Sequence[str],
    blood_bin: str,
    *,
    timeout_s: float = 90.0,
    workers: int = 1,
    cache_path: Optional[Path] = None,
    run_lint: bool = False,
    progress: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Audit packages with resume cache; returns prefix -> result."""
    results: Dict[str, Dict[str, Any]] = {}
    if cache_path and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("schema") == V2_SCHEMA:
                for p, item in (cached.get("packages") or {}).items():
                    if isinstance(item, dict):
                        results[p] = item
        except Exception:
            results = {}
    todo = [p for p in prefixes if p not in results]
    started = time.monotonic()

    def save() -> None:
        if not cache_path:
            return
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "schema": V2_SCHEMA,
                    "updated_unix": time.time(),
                    "packages": dict(sorted(results.items())),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

    if workers <= 1:
        for i, prefix in enumerate(todo, 1):
            try:
                res = audit_package_workspace(
                    index, prefix, blood_bin, timeout_s=timeout_s, run_lint=run_lint
                )
            except Exception as exc:  # pragma: no cover
                res = {
                    "package": prefix,
                    "ok": False,
                    "reason": "audit_exception",
                    "error": repr(exc),
                }
            results[prefix] = res
            if progress and (i % 10 == 0 or i == len(todo)):
                print(
                    f"[audit-v2] {i}/{len(todo)} {time.monotonic()-started:.1f}s "
                    f"last={prefix} ok={res.get('ok')} reason={res.get('reason')}",
                    flush=True,
                )
                save()
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            future_map = {
                ex.submit(
                    audit_package_workspace,
                    index,
                    prefix,
                    blood_bin,
                    timeout_s=timeout_s,
                    run_lint=run_lint,
                ): prefix
                for prefix in todo
            }
            for i, fut in enumerate(concurrent.futures.as_completed(future_map), 1):
                prefix = future_map[fut]
                try:
                    res = fut.result()
                except Exception as exc:  # pragma: no cover
                    res = {
                        "package": prefix,
                        "ok": False,
                        "reason": "audit_exception",
                        "error": repr(exc),
                    }
                results[prefix] = res
                if progress and (i % 10 == 0 or i == len(todo)):
                    print(
                        f"[audit-v2] {i}/{len(todo)} {time.monotonic()-started:.1f}s "
                        f"last={prefix} ok={res.get('ok')} reason={res.get('reason')}",
                        flush=True,
                    )
                    save()
    save()
    return results


# ---------------------------------------------------------------------------
# Task extraction v2
# ---------------------------------------------------------------------------


@dataclass
class _TestBlock:
    file: str
    title: str
    namespace: str
    full_name: str
    text: str
    expanded: str
    item: Item


def _helper_compact_and_full(
    rel: str, text: str, items: Sequence[Item], target_name: str
) -> Tuple[List[str], str]:
    """Compact declarations + recursively expanded source for referenced helpers."""
    by_name: Dict[str, Item] = {}
    for it in items:
        if it.kind in ("test", "namespace"):
            continue
        tail = it.name.split(".")[-1] if it.name else ""
        if tail:
            by_name.setdefault(tail, it)
    found: List[Item] = []
    seen_names: Set[str] = set()
    current_text = target_name
    frontier = set(_IDENT_RE.findall(current_text))
    for _ in range(_HELPER_MAX_HOPS):
        new_names = [n for n in sorted(frontier) if n in by_name and n not in seen_names]
        if not new_names:
            break
        for n in new_names:
            seen_names.add(n)
            found.append(by_name[n])
        for it in found:
            frontier |= set(_IDENT_RE.findall(text[it.doc_start:it.end]))
            frontier |= set(_IDENT_RE.findall(it.name or ""))
        frontier -= seen_names
    # Preserve source order and include compact declarations for prompt context.
    found_sorted = sorted(found, key=lambda it: it.doc_start)
    compact = [compact_item_v2(it, text) for it in found_sorted]
    full = "\n".join(text[it.doc_start:it.end] for it in found)
    return compact, full


class _TokenCounter:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self._cache: Dict[str, int] = {}

    def __call__(self, text: str) -> int:
        key = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
        val = self._cache.get(key)
        if val is None:
            val = len(self.tokenizer(text, add_special_tokens=False)["input_ids"])
            self._cache[key] = val
        return val


def build_task_candidates_v2(
    repo: Path,
    packages: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    prompt_token_cap: int = V2_PROMPT_TOKEN_CAP,
    body_token_cap: int = V2_BODY_TOKEN_CAP,
    total_token_cap: int = V2_TOTAL_TOKEN_CAP,
    min_lines: int = V2_MIN_TARGET_LINES,
    max_lines: int = V2_MAX_TARGET_LINES,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Extract function-body tasks using an optimized index (same prompt schema)."""
    drops: Counter = Counter()
    candidates: List[Dict[str, Any]] = []
    n_tokens = _TokenCounter(tokenizer)

    for pkg in packages:
        prefix = str(pkg["prefix"])
        pkg_dir: Path = pkg["dir"]
        sandbox_files = package_sandbox_files(pkg, repo)
        prod_rels = [
            rel
            for rel in sorted(sandbox_files)
            if rel != "package.blood"
            and not is_test_file(Path(rel), sandbox_files[rel])
        ]
        test_rels = [
            rel
            for rel in sorted(sandbox_files)
            if rel != "package.blood" and rel not in prod_rels
        ]
        if not prod_rels:
            continue
        parsed: Dict[str, Tuple[str, List[Item]]] = {}
        for rel, text in sandbox_files.items():
            parsed[rel] = (text, parse_top_level_items_v2(text))
        compact_cache: Dict[Tuple[str, int], str] = {}
        for rel, (text, items) in parsed.items():
            for idx, item in enumerate(items):
                compact_cache[(rel, idx)] = compact_item_v2(item, text)

        # Test blocks from test files and any test blocks embedded in prod files.
        test_blocks: List[_TestBlock] = []
        for rel in test_rels + prod_rels:
            text, items = parsed[rel]
            for item in items:
                if item.kind != "test":
                    continue
                ns = item.namespace
                full_name = f"{ns}.{item.title}" if ns else item.title
                tb_text = text[item.doc_start:item.end].strip()
                _helper_compact, helper_full = _helper_compact_and_full(
                    rel, text, items, tb_text
                )
                expanded = tb_text + ("\n" + helper_full if helper_full else "")
                test_blocks.append(
                    _TestBlock(
                        file=rel,
                        title=item.title,
                        namespace=ns,
                        full_name=full_name,
                        text=tb_text,
                        expanded=expanded,
                        item=item,
                    )
                )
        # Inverted index: identifier -> test block indices.
        test_index: Dict[str, List[int]] = defaultdict(list)
        for tb_idx, tb in enumerate(test_blocks):
            words = set(_IDENT_RE.findall(tb.expanded))
            for w in words:
                test_index[w].append(tb_idx)
        expanded_lens = [len(tb.expanded) for tb in test_blocks]
        # Cache helper compact declarations per test file (inline reachable).
        test_helper_compact: Dict[int, List[str]] = {}
        for idx, tb in enumerate(test_blocks):
            text, items = parsed[tb.file]
            compact, _full = _helper_compact_and_full(
                tb.file, text, items, tb.text
            )
            test_helper_compact[idx] = compact

        # Inverted index for sibling declarations (support blocks).
        decl_index: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
        item_declared: Dict[Tuple[str, int], Set[str]] = {}
        namespace_lines: Dict[str, str] = {}
        for rel in prod_rels:
            text, items = parsed[rel]
            for idx, item in enumerate(items):
                if item.kind == "namespace":
                    namespace_lines[rel] = text[item.decl_start:item.end].strip()
                    continue
                if item.kind == "test":
                    continue
                declared: Set[str] = set()
                if item.name:
                    declared.add(item.name)
                    declared.update(item.name.split("."))
                    if item.kind == "fn":
                        declared.add(item.name.split(".")[-1])
                if item.kind == "impl":
                    declared.update(_IDENT_RE.findall(item.name))
                item_declared[(rel, idx)] = declared
                for name in declared:
                    if name:
                        decl_index[name].append((rel, idx))

        # Precompute file item order and non-test compact items.
        prod_item_indices: Dict[str, List[int]] = {}
        for rel in prod_rels:
            _text, items = parsed[rel]
            prod_item_indices[rel] = [
                idx for idx, it in enumerate(items) if it.kind != "test"
            ]

        for rel in prod_rels:
            text, items = parsed[rel]
            non_test_indices = prod_item_indices[rel]
            for target_idx, target in enumerate(items):
                if target.kind != "fn":
                    continue
                if target.brace_open < 0 or target.brace_close < 0:
                    drops["fn_without_body"] += 1
                    continue
                body = text[target.brace_open + 1:target.brace_close]
                line_count = body.count("\n") + 1
                if not (min_lines <= line_count <= max_lines):
                    drops["target_lines_out_of_range"] += 1
                    continue
                body_tokens = n_tokens(body)
                if body_tokens > body_token_cap:
                    drops["target_body_too_long_tokens"] += 1
                    continue
                target_tail = target.name.split(".")[-1]
                # Target file context with target body elided.
                parts: List[str] = []
                for idx in non_test_indices:
                    if idx == target_idx:
                        parts.append(compact_item_v2(target, text, target=True))
                    else:
                        parts.append(compact_cache[(rel, idx)])
                target_file_context = "\n\n".join(parts)
                base_identifiers = set(_IDENT_RE.findall(target_file_context))
                base_identifiers.update(_IDENT_RE.findall(target.name))
                # Matching tests (inverted index lookup).
                matched = test_index.get(target_tail, [])
                ranked_tests = sorted(
                    set(matched),
                    key=lambda i: (expanded_lens[i], test_blocks[i].full_name),
                )[:6]

                instruction = (
                    f"Complete the Blood v0.0.25 function `{target.name}`. "
                    "Return ONLY the missing body statements (no outer braces, no "
                    "function signature, no markdown fences).\n\n"
                )
                lens = f"\n\nTarget function length: {line_count} lines."
                max_prompt_tokens = min(
                    prompt_token_cap, total_token_cap - body_tokens
                )
                if max_prompt_tokens <= 0:
                    drops["total_too_long"] += 1
                    continue
                base_prompt_instruction = (
                    instruction + "Module context:\n" + target_file_context
                )
                min_possible_prompt = (
                    base_prompt_instruction
                    + "\n\nNo unit tests are attached (compile-only task)."
                    + lens
                )
                if n_tokens(min_possible_prompt) > max_prompt_tokens:
                    drops["prompt_too_long"] += 1
                    continue
                # Helper test context builder; trims helper declarations if huge.
                def build_tests_section(selected_indices: Sequence[int]) -> str:
                    if not selected_indices:
                        return "\n\nNo unit tests are attached (compile-only task)."
                    parts_tc: List[str] = []
                    seen_files: Set[str] = set()
                    for tb_idx in selected_indices:
                        tb = test_blocks[tb_idx]
                        if tb.file not in seen_files:
                            seen_files.add(tb.file)
                            helpers = test_helper_compact[tb_idx]
                            if helpers:
                                helper_text = "\n\n".join(helpers)
                                # Keep helper declarations bounded to 1200 chars;
                                # test bodies/spec remain exact.
                                if len(helper_text) > 1200:
                                    helper_text = helper_text[:1200] + "\n// ..."
                                parts_tc.append(
                                    f"// Test helpers from {tb.file}\n{helper_text}"
                                )
                        parts_tc.append(f"// Test: {tb.full_name}\n{tb.text}")
                    return (
                        "\n\nTests (use these as the specification):\n"
                        + "\n\n".join(parts_tc)
                    )

                selected_tests: List[int] = []
                tests_section = build_tests_section([])
                # Try matching tests, trimming to fit prompt/total budget.
                if ranked_tests:
                    chosen: List[int] = []
                    for tb_idx in ranked_tests[:3]:
                        trial_chosen = chosen + [tb_idx]
                        trial_section = build_tests_section(trial_chosen)
                        trial_prompt = base_prompt_instruction + trial_section + lens
                        if n_tokens(trial_prompt) <= max_prompt_tokens:
                            chosen = trial_chosen
                        elif not chosen:
                            # try just this one; if still too large, leave compile-only
                            pass
                    if chosen:
                        selected_tests = chosen
                        tests_section = build_tests_section(selected_tests)
                    else:
                        drops["tests_did_not_fit_prompt"] += 1
                # Update identifiers from selected tests.
                for tb_idx in selected_tests:
                    base_identifiers.update(
                        _IDENT_RE.findall(test_blocks[tb_idx].text)
                    )
                # Candidate supporting blocks from inverted declaration index.
                hit_items: Set[Tuple[str, int]] = set()
                for ident in base_identifiers:
                    for pair in decl_index.get(ident, ()):
                        if pair[0] != rel:
                            hit_items.add(pair)
                by_file: Dict[str, List[int]] = defaultdict(list)
                for srel, idx in hit_items:
                    by_file[srel].append(idx)
                support_blocks: List[str] = []
                for srel in sorted(by_file):
                    idxs = sorted(set(by_file[srel]))
                    stext, _sitems = parsed[srel]
                    block_parts = [compact_cache[(srel, idx)] for idx in idxs]
                    ns_line = namespace_lines.get(srel, "")
                    block = "\n".join(([ns_line] if ns_line else []) + block_parts)
                    support_blocks.append(
                        f"// Supporting declarations from {srel}\n{block}"
                    )

                def make_prompt(support_selected: Sequence[str]) -> str:
                    sections = [instruction + "Module context:\n" + target_file_context]
                    if support_selected:
                        sections.append(
                            "Package declarations referenced by this module:\n"
                            + "\n\n".join(support_selected)
                        )
                    sections.append(tests_section.strip())
                    return "\n\n".join(sections) + lens

                prompt = make_prompt([])
                prompt_tokens = n_tokens(prompt)
                if prompt_tokens > max_prompt_tokens:
                    # Target file context alone exceeds budget; drop.
                    drops["prompt_too_long"] += 1
                    continue
                selected_support: List[str] = []
                for block in support_blocks:
                    # We count delta with cache; small BPE boundary error handled below.
                    delta = n_tokens(
                        "\n\nPackage declarations referenced by this module:\n"
                        + block
                        if not selected_support
                        else "\n\n" + block
                    )
                    if prompt_tokens + delta <= max_prompt_tokens:
                        selected_support.append(block)
                        prompt = make_prompt(selected_support)
                        prompt_tokens = n_tokens(prompt)
                        if prompt_tokens > max_prompt_tokens:
                            selected_support.pop()
                            prompt = make_prompt(selected_support)
                            prompt_tokens = n_tokens(prompt)
                # Final exact prompt token count.
                prompt_tokens = n_tokens(prompt)
                if prompt_tokens > max_prompt_tokens:
                    # Trim support blocks until it fits exactly.
                    while selected_support and prompt_tokens > max_prompt_tokens:
                        selected_support.pop()
                        prompt = make_prompt(selected_support)
                        prompt_tokens = n_tokens(prompt)
                if prompt_tokens > max_prompt_tokens:
                    drops["prompt_too_long"] += 1
                    continue
                if prompt_tokens + body_tokens > total_token_cap:
                    drops["total_too_long"] += 1
                    continue
                gold_norm = normalize_body(body)
                if len(gold_norm) >= 16 and gold_norm in re.sub(r"\s+", " ", prompt):
                    drops["prompt_body_leak"] += 1
                    continue
                test_names = [
                    test_blocks[i].full_name for i in selected_tests
                ]
                mode = "test" if test_names else "compile"
                task_id = f"{prefix}::{rel}::{target.name}::{target.decl_start}"
                candidates.append(
                    {
                        "task_id": task_id,
                        "package": prefix,
                        "source_dir": prefix.split("/", 1)[0] if "/" in prefix else prefix,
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
                        "total_tokens": prompt_tokens + body_tokens,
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


def dedupe_tasks_v2(
    candidates: Sequence[Mapping[str, Any]],
    *,
    forbidden_hashes: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Dedupe whitespace-normalized bodies and drop any dev/test body hashes."""
    forbidden = forbidden_hashes or set()
    seen: Dict[str, str] = {}
    kept: List[Dict[str, Any]] = []
    dropped_raw = 0
    dropped_norm = 0
    dropped_devtest = 0
    seen_raw: Set[str] = set()
    for task in sorted(candidates, key=lambda t: t["task_id"]):
        raw_hash = hashlib.sha256(
            str(task.get("gold_body") or "").encode("utf-8", errors="replace")
        ).hexdigest()
        h = str(task.get("gold_body_sha256") or body_hash(str(task.get("gold_body") or "")))
        if h in forbidden:
            dropped_devtest += 1
            continue
        if h in seen:
            if raw_hash in seen_raw:
                dropped_raw += 1
            else:
                dropped_norm += 1
            continue
        seen[h] = str(task["task_id"])
        seen_raw.add(raw_hash)
        kept.append(dict(task))
    return kept, {
        "duplicate_raw_body_dropped": dropped_raw,
        "duplicate_normalized_body_dropped": dropped_norm,
        "devtest_body_hash_dropped": dropped_devtest,
        "kept": len(kept),
    }


# ---------------------------------------------------------------------------
# Syntax CPT chunking
# ---------------------------------------------------------------------------


def _chunk_tokens(text: str, tokenizer: Any) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def build_file_chunks(
    rel_path: str,
    text: str,
    tokenizer: Any,
    *,
    min_tokens: int = CPT_MIN_TOKENS,
    max_tokens: int = CPT_MAX_TOKENS,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Chunk a file at top-level item boundaries within [min,max] target size."""
    items = [
        it for it in parse_top_level_items_v2(text) if it.kind != "namespace"
    ]
    if not items:
        return [], {"files_no_items": 1}
    chunks: List[Dict[str, Any]] = []
    stats = Counter()

    def slice_text(indices: Sequence[int]) -> str:
        if not indices:
            return ""
        return text[items[indices[0]].doc_start:items[indices[-1]].end].strip()

    def joined_text(indices: Sequence[int]) -> str:
        return "\n\n".join(
            text[items[i].doc_start:items[i].end].strip() for i in indices
        )

    def emit(indices: Sequence[int]) -> None:
        if not indices:
            return
        chunk_text = slice_text(indices)
        toks = _chunk_tokens(chunk_text, tokenizer)
        if toks > max_tokens:
            # Gaps / unparsed top-level text can inflate a slice; fall back to
            # joining only the selected top-level items.
            chunk_text = joined_text(indices)
            toks = _chunk_tokens(chunk_text, tokenizer)
        if toks > max_tokens and len(indices) > 1:
            mid = len(indices) // 2
            emit(indices[:mid])
            emit(indices[mid:])
            return
        if toks > max_tokens:
            stats["oversize_item_skipped"] += 1
            return
        chunks.append(
            {
                "text": chunk_text,
                "tokens": toks,
                "file": rel_path,
                "item_count": len(indices),
            }
        )

    current_indices: List[int] = []
    current_tokens = 0
    for idx, item in enumerate(items):
        unit = text[item.doc_start:item.end].strip()
        utok = _chunk_tokens(unit, tokenizer)
        if utok > max_tokens:
            stats["oversize_item_skipped"] += 1
            if current_indices:
                emit(current_indices)
                current_indices = []
                current_tokens = 0
            continue
        if current_indices and current_tokens + utok > max_tokens:
            emit(current_indices)
            current_indices = []
            current_tokens = 0
        current_indices.append(idx)
        current_tokens += utok
    if current_indices:
        emit(current_indices)
    stats["chunks"] = len(chunks)
    for ch in chunks:
        if ch["tokens"] < min_tokens:
            stats["chunks_below_min"] += 1
    return chunks, dict(stats)


def _chunk_norm_hash(text: str) -> str:
    return hashlib.sha256(
        re.sub(r"\s+", " ", text.strip()).encode("utf-8", errors="replace")
    ).hexdigest()


def _chunk_token_norm_hash(text: str) -> str:
    stripped = _strip_comments(text)
    tokens = re.findall(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|[A-Za-z_][A-Za-z0-9_]*|\d+u?\d*|\S', stripped)
    return hashlib.sha256("\x1f".join(tokens).encode("utf-8", errors="replace")).hexdigest()


def _chunk_shingles(text: str, k: int = 5) -> Set[int]:
    stripped = _strip_comments(text)
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|\S", stripped)
    if len(tokens) < k:
        return {zlib.crc32(" ".join(tokens).encode("utf-8", errors="replace"))}
    return {
        zlib.crc32(" ".join(tokens[i:i + k]).encode("utf-8", errors="replace"))
        for i in range(len(tokens) - k + 1)
    }


def _simhash64(shingles: Set[int]) -> int:
    acc = [0] * 64
    for sh in shingles:
        for bit in range(64):
            if (sh >> bit) & 1:
                acc[bit] += 1
            else:
                acc[bit] -= 1
    out = 0
    for bit, val in enumerate(acc):
        if val > 0:
            out |= 1 << bit
    return out


def select_chunks_to_budget(
    chunks: Sequence[Mapping[str, Any]],
    *,
    target_tokens: int = CPT_TARGET_TOTAL_TOKENS,
    max_total_tokens: int = 3_000_000,
    floor_tokens: int = 120_000,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Deterministically sample clean chunks to ~1M-3M tokens, covering dirs."""
    by_dir: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ch in chunks:
        by_dir[str(ch.get("source_dir") or "")].append(dict(ch))
    # Deterministic order inside each dir (stable hash then path/index).
    for d in by_dir:
        by_dir[d].sort(
            key=lambda c: (
                hashlib.sha256(
                    f"{c.get('package')}::{c.get('file')}::{c.get('chunk_index')}".encode(
                        "utf-8"
                    )
                ).hexdigest(),
                str(c.get("package")),
                str(c.get("file")),
                int(c.get("chunk_index") or 0),
            )
        )
    avail = {
        d: sum(int(c.get("tokens") or 0) for c in rows)
        for d, rows in by_dir.items()
    }
    total = sum(avail.values())
    quotas: Dict[str, int] = {d: avail[d] for d in by_dir}
    if total > max_total_tokens:
        dirs = sorted(by_dir)
        floors = {d: min(avail[d], floor_tokens) for d in dirs}
        remaining = max(0, target_tokens - sum(floors.values()))
        extra_base = {
            d: max(0, avail[d] - floors[d]) for d in dirs
        }
        extra_total = sum(extra_base.values())
        quotas = {}
        for d in dirs:
            share = (
                int(remaining * extra_base[d] / extra_total)
                if extra_total > 0
                else 0
            )
            quotas[d] = min(avail[d], floors[d] + share)
        # Fill rounding residue deterministically by available tokens.
        residue = max(0, target_tokens - sum(quotas.values()))
        for d in sorted(dirs, key=lambda x: (-extra_base[x], x)):
            if residue <= 0:
                break
            add = min(residue, avail[d] - quotas[d])
            quotas[d] += add
            residue -= add
    selected: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {
        "available_tokens_total": total,
        "available_chunks_total": len(chunks),
        "target_tokens": target_tokens,
        "max_total_tokens": max_total_tokens,
        "sampled": bool(total > max_total_tokens),
        "by_dir": {},
    }
    for d in sorted(by_dir):
        quota = int(quotas.get(d, 0))
        taken: List[Dict[str, Any]] = []
        toks = 0
        for ch in by_dir[d]:
            ctoks = int(ch.get("tokens") or 0)
            if toks + ctoks > quota and taken:
                # Allow the final chunk if it does not overshoot too much and
                # overall remains under 3M.
                break
            if toks + ctoks > quota and not taken:
                continue
            taken.append(ch)
            toks += ctoks
        selected.extend(taken)
        stats["by_dir"][d] = {
            "available_chunks": len(by_dir[d]),
            "available_tokens": avail[d],
            "selected_chunks": len(taken),
            "selected_tokens": toks,
            "quota_tokens": quota,
        }
    selected.sort(
        key=lambda c: (
            str(c.get("source_dir")),
            str(c.get("package")),
            str(c.get("file")),
            int(c.get("chunk_index") or 0),
        )
    )
    stats["selected_chunks_total"] = len(selected)
    stats["selected_tokens_total"] = sum(int(c.get("tokens") or 0) for c in selected)
    return selected, stats


def dedupe_chunks(
    chunks: Sequence[Mapping[str, Any]],
    *,
    near_dup_max_hamming: int = 4,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    seen_exact: Set[str] = set()
    seen_token_norm: Set[str] = set()
    # LSH bands over 64-bit SimHash (4 x 16-bit) avoid quadratic comparison.
    buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    simhashes: List[int] = []
    kept: List[Dict[str, Any]] = []
    stats = Counter()
    for ch in sorted(
        chunks,
        key=lambda c: (str(c.get("source_dir", "")), str(c.get("package", "")), str(c.get("file", "")), int(c.get("chunk_index", 0))),
    ):
        text = str(ch["text"])
        h_text = _chunk_norm_hash(text)
        if h_text in seen_exact:
            stats["exact_duplicate_chunks_dropped"] += 1
            continue
        h_tok = _chunk_token_norm_hash(text)
        if h_tok in seen_token_norm:
            stats["near_duplicate_token_norm_chunks_dropped"] += 1
            seen_exact.add(h_text)
            continue
        # Near-exact dedupe via SimHash for larger chunks.
        near = False
        candidate_ids: Set[int] = set()
        sh = 0
        if len(text) >= 2000:
            sh = _simhash64(_chunk_shingles(text))
            for band in range(4):
                key = (band, (sh >> (band * 16)) & 0xFFFF)
                candidate_ids.update(buckets.get(key, ()))
            for idx in candidate_ids:
                if (sh ^ simhashes[idx]).bit_count() <= near_dup_max_hamming:
                    near = True
                    break
            if near:
                stats["near_duplicate_simhash_chunks_dropped"] += 1
                seen_exact.add(h_text)
                seen_token_norm.add(h_tok)
                continue
            simhashes.append(sh)
            idx = len(simhashes) - 1
            for band in range(4):
                key = (band, (sh >> (band * 16)) & 0xFFFF)
                buckets[key].append(idx)
        seen_exact.add(h_text)
        seen_token_norm.add(h_tok)
        kept.append(dict(ch))
    stats["kept"] = len(kept)
    return kept, dict(stats)


# ---------------------------------------------------------------------------
# Audits: idioms, prompt leakage, zero leak v2
# ---------------------------------------------------------------------------


IDIOM_PATTERNS: Dict[str, str] = {
    "dot_Ok": r"\.Ok\(",
    "dot_Err": r"\.Err\(",
    "bare_Ok": r"(?<![A-Za-z0-9_.])Ok\(",
    "bare_Err": r"(?<![A-Za-z0-9_.])Err\(",
    "mut_param_mode": r"\bmut\s+[A-Za-z_][A-Za-z0-9_]*\s*:",
    "move_param_mode": r"\bmove\s+[A-Za-z_][A-Za-z0-9_]*\s*:",
    "fails_block": r"\bfails\s*\{",
    "service": r"\bservice\s+[A-Za-z_]",
    "layer": r"\blayer\s+[A-Za-z_]",
    "provide": r"\bprovide\s*\{",
    "derive": r"@derive\b",
    "test_blocks": r'(?m)^\s*test\s+"',
    "assertions": r"\bassert\b",
    "rust_lifetime": r"<'[A-Za-z_][A-Za-z0-9_]*>",
    "rust_impl_trait": r"(?:->|:)\s*impl\s+[A-Z][A-Za-z0-9_]*\b",
}


def _code_only_no_strings(text: str) -> str:
    """Drop comments and string/char literal contents for stale-Rust checks."""
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        nx = text[i + 1] if i + 1 < n else ""
        if c == "/" and nx == "/":
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        if c == "/" and nx == "*":
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if c in ('"', "'"):
            q = c
            j = i + 1
            esc = False
            while j < n:
                ch = text[j]
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == q:
                    j += 1
                    break
                elif ch == "\n":
                    break
                j += 1
            out.append(" ")
            i = j
            continue
        out.append(c)
        i += 1
    return "".join(out)


def count_idioms_texts(texts: Iterable[str]) -> Dict[str, int]:
    counts = {k: 0 for k in IDIOM_PATTERNS}
    compiled = {k: re.compile(pat) for k, pat in IDIOM_PATTERNS.items()}
    code_only_keys = {"rust_lifetime", "rust_impl_trait"}
    for text in texts:
        s = str(text or "")
        code_s = _code_only_no_strings(s) if any(
            compiled[k].search(s) for k in code_only_keys
        ) else ""
        for k, rx in compiled.items():
            haystack = code_s if k in code_only_keys else s
            if k in code_only_keys and not haystack:
                continue
            counts[k] += len(rx.findall(haystack))
    return counts


def count_idioms_tasks(rows: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    texts: List[str] = []
    for r in rows:
        texts.append(str(r.get("prompt") or ""))
        texts.append(str(r.get("gold_body") or ""))
    return count_idioms_texts(texts)


def count_idioms_chunks(rows: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    return count_idioms_texts(str(r.get("text") or "") for r in rows)


def prompt_body_leak_failures(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    failures: List[str] = []
    for r in rows:
        norm = normalize_body(str(r.get("gold_body") or ""))
        prompt_norm = re.sub(r"\s+", " ", str(r.get("prompt") or ""))
        if len(norm) >= 16 and norm in prompt_norm:
            failures.append(str(r.get("task_id")))
    return failures


def zero_leakage_audit_v2(
    *,
    data_dir: Path,
    train_tasks: Sequence[Mapping[str, Any]],
    train_syntax_chunks: Sequence[Mapping[str, Any]],
    compiler_chunks: Sequence[Mapping[str, Any]],
    phase1_manifest_path: Path,
    dev_hash_expected: str,
    test_hash_expected: str,
) -> Dict[str, Any]:
    dev_path = data_dir / "dev.jsonl"
    test_path = data_dir / "test.jsonl"
    dev_hash = sha256_file(dev_path)
    test_hash = sha256_file(test_path)
    phase1_manifest = json.loads(phase1_manifest_path.read_text(encoding="utf-8"))
    manifest_hashes = phase1_manifest.get("split_hashes_sha256") or {}
    dev_rows = [json.loads(l) for l in dev_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    test_rows = [json.loads(l) for l in test_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    devtest_rows = dev_rows + test_rows

    devtest_packages = sorted({str(r["package"]) for r in devtest_rows})
    devtest_files = sorted({f"{r['package']}/{r['file']}" for r in devtest_rows})
    devtest_body_hashes = {str(r["gold_body_sha256"]) for r in devtest_rows}
    devtest_bodies_norm = [
        normalize_body(str(r.get("gold_body") or ""))
        for r in devtest_rows
    ]
    devtest_bodies_norm = [b for b in devtest_bodies_norm if b]

    def shared_packages(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        pkgs = {str(x.get("package") or x.get("source_package") or "") for x in items}
        pkgs.discard("")
        exact = sorted(pkgs & set(devtest_packages))
        nested = sorted(
            p
            for p in pkgs
            if any(p == d or p.startswith(d + "/") or d.startswith(p + "/") for d in devtest_packages)
        )
        return {"exact": exact, "nested_or_prefix": nested, "count": len(exact) + len(nested)}

    def shared_files(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        files = set()
        for x in items:
            pkg = str(x.get("package") or x.get("source_package") or "")
            rel = str(x.get("file") or x.get("repo_path") or "")
            if rel.startswith(pkg + "/"):
                rp = rel
            else:
                rp = f"{pkg}/{rel}" if pkg else rel
            files.add(rp)
        found = sorted(files & set(devtest_files))
        return {"count": len(found), "shared": found[:20]}

    def task_body_hashes(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        hashes = {str(x.get("gold_body_sha256") or "") for x in items}
        hashes.discard("")
        found = sorted(hashes & devtest_body_hashes)
        return {"count": len(found), "shared": found[:20]}

    def body_substring_hits(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        hits: List[Dict[str, str]] = []
        for item in items:
            text = str(item.get("text") or item.get("prompt") or "")
            norm_text = re.sub(r"\s+", " ", text)
            for body in devtest_bodies_norm:
                if len(body) >= 16 and (body in text or body in norm_text):
                    hits.append(
                        {
                            "id": str(item.get("chunk_id") or item.get("task_id") or item.get("file")),
                            "body_norm_prefix": body[:80],
                        }
                    )
                    break
        return {"count": len(hits), "examples": hits[:10]}

    prompt_leaks = prompt_body_leak_failures(train_tasks)
    result = {
        "dev_jsonl_sha256": dev_hash,
        "test_jsonl_sha256": test_hash,
        "phase1_manifest_dev_sha256": manifest_hashes.get("dev"),
        "phase1_manifest_test_sha256": manifest_hashes.get("test"),
        "dev_hash_unchanged": dev_hash
        == manifest_hashes.get("dev")
        == dev_hash_expected,
        "test_hash_unchanged": test_hash
        == manifest_hashes.get("test")
        == test_hash_expected,
        "devtest_packages": devtest_packages,
        "train_tasks_package_overlap": shared_packages(train_tasks),
        "train_tasks_file_overlap": shared_files(train_tasks),
        "train_tasks_body_hash_overlap": task_body_hashes(train_tasks),
        "train_tasks_prompt_body_leak_failures": len(prompt_leaks),
        "train_tasks_prompt_body_leak_examples": prompt_leaks[:10],
        "train_tasks_devtest_body_substring_hits": body_substring_hits(train_tasks),
        "train_syntax_package_overlap": shared_packages(train_syntax_chunks),
        "train_syntax_file_overlap": shared_files(train_syntax_chunks),
        "train_syntax_devtest_body_substring_hits": body_substring_hits(train_syntax_chunks),
        "train_compiler_package_overlap": shared_packages(compiler_chunks),
        "train_compiler_file_overlap": shared_files(compiler_chunks),
        "train_compiler_devtest_body_substring_hits": body_substring_hits(compiler_chunks),
    }
    all_zero = True
    for key, val in result.items():
        if key.endswith(("_overlap", "_failures", "_hits")):
            if isinstance(val, dict):
                if int(val.get("count", 0)) != 0:
                    all_zero = False
            elif int(val or 0) != 0:
                all_zero = False
    if not result["dev_hash_unchanged"] or not result["test_hash_unchanged"]:
        all_zero = False
    result["zero_leakage_pass"] = bool(all_zero)
    return result
