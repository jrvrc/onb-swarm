"""Sandboxed Blood compiler/test :class:`~onb_swarm.oracle.Oracle` implementation.

Mirrors :class:`onb_swarm.sql_oracle.SqlOracle` and
:class:`onb_swarm.code_oracle.CodeTestOracle`: candidate Blood source is written
to a fresh temporary directory and evaluated with the pinned ``blood`` binary
using ``blood check``, ``blood lint --json`` and ``blood test --engine vm
--json``.  Nothing is written outside the sandbox, every subprocess has a hard
wall-clock timeout and a dedicated process group that is killed on timeout, and
the binary is invoked directly (never through a shell).

Deterministic monotonic ranks compatible with ``rollback_on_regress``:

* ``0.00`` — syntax/parse error, missing binary, empty/invalid output or timeout
* ``0.25`` — parses, fails type/ownership/mode/effect/name check
* ``0.60`` — compiles cleanly, fails unit test(s) or has lint errors (compile-only)
* ``1.00`` — compiles cleanly and passes all unit tests (or clean check + zero
  lint errors for compile-only tasks)

State shape::

    {
        "files": {"package.blood": "...", "main.blood": "..."},  # or bare map
        "mode": "auto",         # auto | compile | test
        "tests": ["hello.greets"],  # optional targeted test names
        "timeout_s": 10.0,      # optional per-call timeout override
    }

If ``package.blood`` is omitted a minimal manifest is generated from the first
``namespace`` declaration so single-file tasks can be checked in isolation.
``blame_ids`` carry concise ``code:file:line:col`` (or ``test:<name>:<code>``)
tokens and ``feedback["diagnostics"]`` carries structured repairer-ready
summaries with rule code, line/column, message, suggestion/hint and raw text.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .oracle import (
    ORACLE_SCHEMA,
    STATUS_PARSE_FAIL,
    STATUS_VERIFIED,
    Verdict,
)

BLOOD_ORACLE_SCHEMA = "onb.blood_oracle.v1"

STATUS_SYNTAX_ERROR = "syntax_error"
STATUS_CHECK_ERROR = "check_error"
STATUS_LINT_ERROR = "lint_error"
STATUS_TEST_FAILED = "test_failed"
STATUS_TIMEOUT = "timeout"

RANK_SYNTAX = 0.0
RANK_CHECK_ERROR = 0.25
RANK_TEST_FAILED = 0.60
RANK_VERIFIED = 1.0

MAX_FILES = 256
MAX_TOTAL_BYTES = 2_000_000
_DEFAULT_BLOOD_FALLBACK = Path.home() / ".cache" / "exp010_blood" / "bin" / "blood"
_DEFAULT_TMP_FALLBACK = Path.home() / ".cache" / "exp010_blood" / "tmp"

_DIAG_HEAD_RE = re.compile(
    r"^\[(?P<stage>[A-Za-z0-9_.-]+)\]\s+(?:rejected\s+)?(?P<label>[^:\n]+):\s*(?P<rest>.*)$",
    re.S,
)
_DIAG_LOC_RE = re.compile(
    r"\bat\s+(?P<file>[^\s:`]+):(?P<line>\d+):(?P<col>\d+)", re.S
)
_TEST_BLOCK_RE = re.compile(r"^\s*test\s+\"", re.M)
_NAMESPACE_RE = re.compile(r"^\s*namespace\s+([A-Za-z0-9_.]+)", re.M)
_HINT_RE = re.compile(r"^\s*hint:\s*(.+)$", re.M)

_SYNTAX_CODE_RE = re.compile(
    r"(?:parse|syntax|unclosed|unterminated|unexpected|expected|invalid_token|"
    r"invalid_char|invalid_escape|invalid_number|unclosed_delimiter|"
    r"let_mut_marker_follows|parse_brace_rest)",
    re.I,
)


def _truncate(text: Any, limit: int = 1600) -> str:
    value = str(text or "")
    if len(value) <= limit:
        return value
    return value[: limit - 3] + "..."


def _resolve_blood_binary(explicit: Optional[str] = None) -> Optional[str]:
    candidates = [
        explicit,
        os.environ.get("BLOOD_BIN"),
        shutil.which("blood"),
        str(_DEFAULT_BLOOD_FALLBACK) if _DEFAULT_BLOOD_FALLBACK.is_file() else None,
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _sandbox_parent() -> Optional[str]:
    explicit = os.environ.get("BLOOD_ORACLE_TMPDIR")
    if explicit:
        Path(explicit).mkdir(parents=True, exist_ok=True)
        return explicit
    if _DEFAULT_TMP_FALLBACK.parent.exists():
        _DEFAULT_TMP_FALLBACK.mkdir(parents=True, exist_ok=True)
        return str(_DEFAULT_TMP_FALLBACK)
    return None


def _normalize_filename(key: str) -> str:
    raw = str(key).replace("\\", "/").strip()
    if not raw:
        raise ValueError("empty filename")
    if raw.startswith("/") or raw.startswith("~") or "\x00" in raw:
        raise ValueError(f"unsafe filename: {key!r}")
    parts = [part for part in raw.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise ValueError(f"path traversal not allowed: {key!r}")
    if not parts:
        raise ValueError(f"invalid filename: {key!r}")
    filename = "/".join(parts)
    suffix = Path(filename).suffix
    if suffix not in (".blood",) and Path(filename).name not in (
        "package.blood",
        "workspace.blood",
    ):
        raise ValueError(f"BloodOracle only accepts .blood files: {key!r}")
    return filename


def _package_name(namespace: str) -> str:
    root = (namespace.split(".") or ["blood"])[0]
    name = re.sub(r"[^A-Za-z0-9_]", "_", root or "blood")
    if not name or name[0].isdigit():
        name = "p_" + name
    return name


def _write_sandbox_files(
    state: Mapping[str, Any], root: Path
) -> Tuple[Dict[str, str], str]:
    files_raw = state.get("files")
    if files_raw is None:
        if state and all(isinstance(v, str) for k, v in state.items() if k not in ("mode", "tests", "timeout_s", "blood_bin")):
            files_raw = {
                k: v
                for k, v in state.items()
                if k not in ("mode", "tests", "timeout_s", "blood_bin")
            }
        else:
            raise ValueError("state must include a 'files' mapping of filename -> source")
    if not isinstance(files_raw, Mapping) or not files_raw:
        raise ValueError("state['files'] must be a non-empty mapping")
    if len(files_raw) > MAX_FILES:
        raise ValueError(f"too many files ({len(files_raw)} > {MAX_FILES})")
    written: Dict[str, str] = {}
    total_bytes = 0
    resolved_root = root.resolve()
    for key, source in files_raw.items():
        if not isinstance(source, str):
            raise ValueError(f"source for {key!r} must be a string")
        rel = _normalize_filename(str(key))
        total_bytes += len(source.encode("utf-8", errors="replace"))
        if total_bytes > MAX_TOTAL_BYTES:
            raise ValueError(f"file payload exceeds {MAX_TOTAL_BYTES} bytes")
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            dest.resolve().relative_to(resolved_root)
        except ValueError:
            raise ValueError(f"refusing to write outside sandbox: {key!r}")
        dest.write_text(source, encoding="utf-8")
        written[rel] = source
    if "package.blood" not in written and "workspace.blood" not in written:
        namespace = ""
        for source in written.values():
            match = _NAMESPACE_RE.search(source)
            if match:
                namespace = match.group(1)
                break
        (root / "package.blood").write_text(
            f'Package {{\n    name: "{_package_name(namespace)}"\n}}\n',
            encoding="utf-8",
        )
        written["package.blood"] = (root / "package.blood").read_text(encoding="utf-8")
    return written, str(files_raw)


def _parse_diagnostic(raw: str) -> Dict[str, Any]:
    text = str(raw or "")
    first_line = text.splitlines()[0] if text else ""
    head = _DIAG_HEAD_RE.match(first_line)
    stage = head.group("stage") if head else "unknown"
    if head:
        code = re.sub(r"\s+", "_", head.group("label").strip()) or "diagnostic"
        rest = head.group("rest")
    else:
        code = "diagnostic"
        rest = first_line
    message = rest
    if head:
        # Message is the prose after the code; collapse to the first line.
        message = rest.splitlines()[0].strip()
    loc = _DIAG_LOC_RE.search(text)
    file_name = loc.group("file") if loc else ""
    line = int(loc.group("line")) if loc else 0
    col = int(loc.group("col")) if loc else 0
    hint_match = _HINT_RE.search(text)
    hint = hint_match.group(1).strip() if hint_match else ""
    return {
        "stage": stage,
        "code": code,
        "file": file_name,
        "line": line,
        "col": col,
        "message": _truncate(message, 500),
        "hint": _truncate(hint, 400),
        "raw": _truncate(text, 1200),
    }


def _is_syntax_diagnostic(diag: Mapping[str, Any]) -> bool:
    code = str(diag.get("code") or "")
    message = str(diag.get("message") or "")
    stage = str(diag.get("stage") or "").lower()
    if _SYNTAX_CODE_RE.search(code):
        return True
    if stage == "load" and re.search(
        r"\b(expected|unclosed|unterminated|unexpected|missing `|parse)\b", message, re.I
    ):
        return True
    return False


def _blame_id(diag: Mapping[str, Any]) -> str:
    code = str(diag.get("code") or "diagnostic")
    file_name = str(diag.get("file") or "")
    line = int(diag.get("line") or 0)
    col = int(diag.get("col") or 0)
    if file_name and line:
        return f"{code}:{file_name}:{line}:{col}"
    if file_name:
        return f"{code}:{file_name}"
    return code


def _parse_lint_findings(payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for finding in payload.get("findings") or []:
        if not isinstance(finding, Mapping):
            continue
        span = finding.get("span") if isinstance(finding.get("span"), Mapping) else {}
        out.append(
            {
                "rule": str(finding.get("rule") or "lint"),
                "severity": str(finding.get("severity") or "warning"),
                "tier": str(finding.get("tier") or ""),
                "file": str(span.get("file") or ""),
                "line": int(span.get("line") or 0),
                "col": int(span.get("col") or 0),
                "message": _truncate(finding.get("message") or "", 500),
                "suggestion": _truncate(finding.get("suggestion") or "", 400),
                "fixable": bool(finding.get("fixable", False)),
                "def_name": str(finding.get("def_name") or ""),
            }
        )
    return out


def _kill_process_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


@dataclass(frozen=True)
class BloodOracle:
    """Deterministic sandboxed Blood compile/lint/test oracle."""

    name: str = "blood_oracle"
    timeout_s: float = 10.0
    blood_bin: Optional[str] = None
    schema: str = BLOOD_ORACLE_SCHEMA
    oracle_schema: str = ORACLE_SCHEMA

    def _run(
        self,
        project: Path,
        sandbox: Path,
        args: Sequence[str],
        *,
        timeout_s: float,
    ) -> Dict[str, Any]:
        binary = _resolve_blood_binary(self.blood_bin)
        if not binary:
            return {
                "ok": False,
                "status": STATUS_PARSE_FAIL,
                "blame_ids": ("blood_binary",),
                "feedback": {"error": "pinned blood binary not found (set BLOOD_BIN)"},
            }
        home = sandbox / "home"
        cache_dir = home / ".cache"
        tmp_dir = sandbox / "tmp"
        home.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(home),
            "TMPDIR": str(tmp_dir),
            "XDG_CACHE_HOME": str(cache_dir),
            "BLOOD_DB": str(sandbox / "db"),
            "BLOOD_NO_VERDICT_CACHE": "1",
            "LC_ALL": "C.UTF-8",
            "LANG": "C.UTF-8",
            "HTTP_PROXY": "http://127.0.0.1:9",
            "HTTPS_PROXY": "http://127.0.0.1:9",
            "ALL_PROXY": "http://127.0.0.1:9",
            "NO_PROXY": "",
        }
        command = [binary, *args]
        try:
            proc = subprocess.Popen(
                command,
                cwd=str(project),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
        except OSError as exc:
            return {
                "ok": False,
                "status": STATUS_PARSE_FAIL,
                "blame_ids": ("blood_binary",),
                "feedback": {"error": f"could not start blood: {exc}"},
            }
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
        if timed_out:
            return {
                "ok": False,
                "status": STATUS_TIMEOUT,
                "blame_ids": ("timeout",),
                "feedback": {
                    "schema": self.schema,
                    "command": list(args[:2]),
                    "timeout_s": float(timeout_s),
                    "timed_out": True,
                    "stdout": _truncate(stdout, 800),
                    "stderr": _truncate(stderr, 800),
                },
            }
        payload: Optional[Dict[str, Any]] = None
        parse_error = ""
        raw = (stdout or "").strip()
        if not raw:
            parse_error = "empty stdout"
        else:
            try:
                loaded = json.loads(raw)
                if isinstance(loaded, Mapping):
                    payload = dict(loaded)
                else:
                    parse_error = "JSON root is not an object"
            except ValueError as exc:
                parse_error = f"invalid JSON: {exc}"
        return {
            "ok": True,
            "returncode": proc.returncode,
            "payload": payload,
            "parse_error": parse_error,
            "stdout": _truncate(stdout, 1200),
            "stderr": _truncate(stderr, 1200),
        }

    def check(self, state: Mapping[str, Any]) -> Verdict:
        if not isinstance(state, Mapping):
            return Verdict(
                status=STATUS_PARSE_FAIL,
                rank=RANK_SYNTAX,
                blame_ids=("$",),
                feedback={"error": "state must be a mapping", "schema": self.schema},
            )
        requested_timeout = state.get("timeout_s", self.timeout_s)
        try:
            timeout_s = float(requested_timeout)
        except (TypeError, ValueError):
            timeout_s = float(self.timeout_s)
        timeout_s = max(0.05, min(timeout_s, 120.0))
        mode = str(state.get("mode") or "auto").strip().lower()
        if mode not in ("auto", "compile", "test"):
            return Verdict(
                status=STATUS_PARSE_FAIL,
                rank=RANK_SYNTAX,
                blame_ids=("mode",),
                feedback={"error": f"unsupported mode {mode!r}", "schema": self.schema},
            )

        with tempfile.TemporaryDirectory(
            prefix="onb_blood_oracle_", dir=_sandbox_parent()
        ) as tmp:
            sandbox = Path(tmp)
            project = sandbox / "work"
            project.mkdir(parents=True, exist_ok=True)
            try:
                written, _ = _write_sandbox_files(state, project)
            except ValueError as exc:
                return Verdict(
                    status=STATUS_PARSE_FAIL,
                    rank=RANK_SYNTAX,
                    blame_ids=("$",),
                    feedback={"error": str(exc), "schema": self.schema},
                )
            db = str(sandbox / "db")
            run_tests = mode == "test" or (
                mode == "auto"
                and any(_TEST_BLOCK_RE.search(src) for src in written.values())
            )

            check_out = self._run(
                project,
                sandbox,
                ("check", "--json", "--db", db, "--no-color"),
                timeout_s=timeout_s,
            )
            if not check_out.get("ok"):
                return Verdict(
                    status=check_out.get("status", STATUS_PARSE_FAIL),
                    rank=RANK_SYNTAX,
                    blame_ids=tuple(check_out.get("blame_ids") or ("blood_binary",)),
                    feedback=dict(check_out.get("feedback") or {}),
                )
            payload = check_out.get("payload")
            if payload is None:
                return Verdict(
                    status=STATUS_PARSE_FAIL,
                    rank=RANK_SYNTAX,
                    blame_ids=("compiler_output",),
                    feedback={
                        "schema": self.schema,
                        "stage": "check",
                        "returncode": check_out.get("returncode"),
                        "error": check_out.get("parse_error") or "missing check JSON",
                        "stdout": check_out.get("stdout"),
                        "stderr": check_out.get("stderr"),
                    },
                )
            if not payload.get("ok"):
                raw_diags = [str(x) for x in (payload.get("diagnostics") or [])]
                if not raw_diags:
                    err = str(payload.get("message") or payload.get("error") or "check failed")
                    raw_diags = [err]
                diagnostics = [_parse_diagnostic(x) for x in raw_diags]
                if any(d.get("stage") == "unknown" for d in diagnostics):
                    return Verdict(
                        status=STATUS_PARSE_FAIL,
                        rank=RANK_SYNTAX,
                        blame_ids=("compiler_fault",),
                        feedback={
                            "schema": self.schema,
                            "stage": "check",
                            "ok": False,
                            "diagnostics": diagnostics[:12],
                            "returncode": check_out.get("returncode"),
                        },
                    )
                syntax = any(_is_syntax_diagnostic(d) for d in diagnostics)
                status = STATUS_SYNTAX_ERROR if syntax else STATUS_CHECK_ERROR
                rank = RANK_SYNTAX if syntax else RANK_CHECK_ERROR
                return Verdict(
                    status=status,
                    rank=rank,
                    blame_ids=tuple(dict.fromkeys(_blame_id(d) for d in diagnostics))[:16],
                    feedback={
                        "schema": self.schema,
                        "stage": "check",
                        "ok": False,
                        "diagnostics": diagnostics[:12],
                        "returncode": check_out.get("returncode"),
                    },
                )

            if run_tests:
                test_args: List[str] = [
                    "test",
                    "--engine",
                    "vm",
                    "--json",
                    "--db",
                    db,
                    "--no-color",
                ]
                targets = state.get("tests") or ()
                if isinstance(targets, str):
                    targets = [targets]
                test_args.extend(str(t) for t in targets)
                test_out = self._run(project, sandbox, test_args, timeout_s=timeout_s)
                if not test_out.get("ok"):
                    return Verdict(
                        status=test_out.get("status", STATUS_PARSE_FAIL),
                        rank=RANK_SYNTAX,
                        blame_ids=tuple(test_out.get("blame_ids") or ("timeout",)),
                        feedback=dict(test_out.get("feedback") or {}),
                    )
                test_payload = test_out.get("payload")
                if test_payload is None:
                    return Verdict(
                        status=STATUS_PARSE_FAIL,
                        rank=RANK_SYNTAX,
                        blame_ids=("test_output",),
                        feedback={
                            "schema": self.schema,
                            "stage": "test",
                            "returncode": test_out.get("returncode"),
                            "error": test_out.get("parse_error") or "missing test JSON",
                            "stdout": test_out.get("stdout"),
                            "stderr": test_out.get("stderr"),
                        },
                    )
                choices = [
                    dict(c) for c in (test_payload.get("choices") or []) if isinstance(c, Mapping)
                ]
                refusals = [
                    dict(r)
                    for r in (test_payload.get("refusals") or [])
                    if isinstance(r, Mapping)
                ]
                # A refusal that starts with a compiler check/load diagnostic is
                # a compile failure even if standalone `check` was clean.
                refusal_diags = []
                for refusal in refusals:
                    why = str(refusal.get("why") or "")
                    if why.startswith("[check]") or why.startswith("[load]"):
                        refusal_diags.append(_parse_diagnostic(why))
                if refusal_diags:
                    syntax = any(_is_syntax_diagnostic(d) for d in refusal_diags)
                    return Verdict(
                        status=STATUS_SYNTAX_ERROR if syntax else STATUS_CHECK_ERROR,
                        rank=RANK_SYNTAX if syntax else RANK_CHECK_ERROR,
                        blame_ids=tuple(
                            dict.fromkeys(_blame_id(d) for d in refusal_diags)
                        )[:16],
                        feedback={
                            "schema": self.schema,
                            "stage": "test_refusal",
                            "diagnostics": refusal_diags[:12],
                            "returncode": test_out.get("returncode"),
                        },
                    )
                executed = int(test_payload.get("executed") or 0)
                passed = int(test_payload.get("passed") or 0)
                failed = int(test_payload.get("failed") or 0)
                refused = int(test_payload.get("refused") or 0)
                skipped = int(test_payload.get("skipped") or 0)
                test_failures: List[Dict[str, Any]] = []
                for choice in choices:
                    name = str(choice.get("name") or "test")
                    observation = (
                        choice.get("observation")
                        if isinstance(choice.get("observation"), Mapping)
                        else None
                    )
                    refusal = str(choice.get("refusal") or "")
                    if observation and observation.get("stop") not in (None, "Complete", "Passed"):
                        detail = str(observation.get("detail") or observation.get("stop") or "failed")
                        code = detail.split(":", 1)[0].strip() or "test_failed"
                        test_failures.append(
                            {
                                "test": name,
                                "code": code,
                                "detail": _truncate(detail, 500),
                                "stop": str(observation.get("stop") or ""),
                                "steps": int(observation.get("steps") or 0),
                            }
                        )
                    elif refusal:
                        code = "refused"
                        match = re.search(r"([a-zA-Z0-9_]+):", refusal)
                        if match:
                            code = match.group(1)
                        test_failures.append(
                            {
                                "test": name,
                                "code": code,
                                "detail": _truncate(refusal, 500),
                                "stop": "Refused",
                                "steps": 0,
                            }
                        )
                all_ok = bool(
                    test_payload.get("ok")
                    and int(test_payload.get("exit_code") or 0) == 0
                    and failed == 0
                    and refused == 0
                    and executed > 0
                    and passed == executed
                )
                feedback: Dict[str, Any] = {
                    "schema": self.schema,
                    "stage": "test",
                    "engine": "vm",
                    "ok": all_ok,
                    "listed": int(test_payload.get("listed") or 0),
                    "picked": int(test_payload.get("picked") or 0),
                    "executed": executed,
                    "passed": passed,
                    "failed": failed,
                    "refused": refused,
                    "skipped": skipped,
                    "tests": [
                        {
                            "name": str(c.get("name") or ""),
                            "stop": str(
                                (c.get("observation") or {}).get("stop")
                                if isinstance(c.get("observation"), Mapping)
                                else ""
                            ),
                            "detail": _truncate(
                                (c.get("observation") or {}).get("detail")
                                if isinstance(c.get("observation"), Mapping)
                                else c.get("refusal"),
                                400,
                            ),
                        }
                        for c in choices[:20]
                    ],
                    "failures": test_failures[:12],
                    "returncode": test_out.get("returncode"),
                    "stdout": _truncate(test_out.get("stdout"), 600),
                    "stderr": _truncate(test_out.get("stderr"), 600),
                    "check": {"ok": True, "defs": int(payload.get("defs") or 0)},
                }
                if all_ok:
                    return Verdict(
                        status=STATUS_VERIFIED,
                        rank=RANK_VERIFIED,
                        blame_ids=(),
                        feedback=feedback,
                    )
                if not test_failures:
                    if executed == 0 and refused == 0:
                        test_failures.append(
                            {
                                "test": "tests",
                                "code": "no_tests_executed",
                                "detail": "check passed but no test executed",
                                "stop": "Empty",
                                "steps": 0,
                            }
                        )
                    else:
                        test_failures.append(
                            {
                                "test": "tests",
                                "code": "test_failed",
                                "detail": "test suite did not pass",
                                "stop": "Failed",
                                "steps": 0,
                            }
                        )
                    feedback["failures"] = test_failures[:12]
                blame = tuple(
                    dict.fromkeys(
                        f"test:{f['test']}:{f['code']}" for f in test_failures
                    )
                )[:16]
                return Verdict(
                    status=STATUS_TEST_FAILED,
                    rank=RANK_TEST_FAILED,
                    blame_ids=blame,
                    feedback=feedback,
                )

            # Compile-only path: clean check + zero lint errors (warnings allowed).
            lint_out = self._run(
                project,
                sandbox,
                ("lint", "--json", "--db", db, "--no-color"),
                timeout_s=timeout_s,
            )
            if not lint_out.get("ok"):
                return Verdict(
                    status=lint_out.get("status", STATUS_PARSE_FAIL),
                    rank=RANK_SYNTAX,
                    blame_ids=tuple(lint_out.get("blame_ids") or ("timeout",)),
                    feedback=dict(lint_out.get("feedback") or {}),
                )
            lint_payload = lint_out.get("payload")
            if lint_payload is None:
                return Verdict(
                    status=STATUS_PARSE_FAIL,
                    rank=RANK_SYNTAX,
                    blame_ids=("lint_output",),
                    feedback={
                        "schema": self.schema,
                        "stage": "lint",
                        "returncode": lint_out.get("returncode"),
                        "error": lint_out.get("parse_error") or "missing lint JSON",
                        "stdout": lint_out.get("stdout"),
                        "stderr": lint_out.get("stderr"),
                    },
                )
            if "schema_version" not in lint_payload:
                # lint fell back to a check/load refusal object
                raw_diags = [str(x) for x in (lint_payload.get("diagnostics") or [])]
                if not raw_diags:
                    raw_diags = [
                        str(lint_payload.get("message") or lint_payload.get("error") or "lint failed")
                    ]
                diagnostics = [_parse_diagnostic(x) for x in raw_diags]
                syntax = any(_is_syntax_diagnostic(d) for d in diagnostics)
                return Verdict(
                    status=STATUS_SYNTAX_ERROR if syntax else STATUS_CHECK_ERROR,
                    rank=RANK_SYNTAX if syntax else RANK_CHECK_ERROR,
                    blame_ids=tuple(dict.fromkeys(_blame_id(d) for d in diagnostics))[:16],
                    feedback={
                        "schema": self.schema,
                        "stage": "lint",
                        "ok": False,
                        "diagnostics": diagnostics[:12],
                        "returncode": lint_out.get("returncode"),
                    },
                )
            findings = _parse_lint_findings(lint_payload)
            error_findings = [f for f in findings if f.get("severity") == "error"]
            lint_errors = int(lint_payload.get("errors") or 0)
            if not error_findings and lint_errors:
                error_findings = [f for f in findings if f.get("severity") in ("error", "Error")]
            if lint_errors > 0 or error_findings:
                blame = tuple(
                    dict.fromkeys(
                        f"{f['rule']}:{f['file']}:{f['line']}:{f['col']}"
                        for f in error_findings
                    )
                )[:16]
                if not blame:
                    blame = ("lint_error",)
                return Verdict(
                    status=STATUS_LINT_ERROR,
                    rank=RANK_TEST_FAILED,
                    blame_ids=blame,
                    feedback={
                        "schema": self.schema,
                        "stage": "lint",
                        "ok": False,
                        "errors": lint_errors,
                        "warnings": int(lint_payload.get("warnings") or 0),
                        "advice": int(lint_payload.get("advice") or 0),
                        "findings": error_findings[:12],
                        "returncode": lint_out.get("returncode"),
                    },
                )
            return Verdict(
                status=STATUS_VERIFIED,
                rank=RANK_VERIFIED,
                blame_ids=(),
                feedback={
                    "schema": self.schema,
                    "stage": "compile",
                    "ok": True,
                    "check": {"ok": True, "defs": int(payload.get("defs") or 0)},
                    "lint": {
                        "schema_version": int(lint_payload.get("schema_version") or 0),
                        "count": int(lint_payload.get("count") or 0),
                        "errors": lint_errors,
                        "warnings": int(lint_payload.get("warnings") or 0),
                        "advice": int(lint_payload.get("advice") or 0),
                    },
                    "findings": findings[:12],
                    "returncode": lint_out.get("returncode"),
                },
            )


__all__ = [
    "BLOOD_ORACLE_SCHEMA",
    "RANK_CHECK_ERROR",
    "RANK_SYNTAX",
    "RANK_TEST_FAILED",
    "RANK_VERIFIED",
    "STATUS_CHECK_ERROR",
    "STATUS_LINT_ERROR",
    "STATUS_SYNTAX_ERROR",
    "STATUS_TEST_FAILED",
    "STATUS_TIMEOUT",
    "BloodOracle",
]
