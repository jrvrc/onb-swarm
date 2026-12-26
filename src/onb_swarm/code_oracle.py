"""Tiny CPU-only code-test :class:`~onb_swarm.oracle.Oracle` implementation.

Runs untrusted Python state (source files + tests) in a fresh temporary
directory with a hard timeout, a minimal environment, and Python-socket network
calls disabled through ``sitecustomize``.  It supports stdlib ``unittest`` and
``doctest`` out of the box; ``pytest`` is used only when explicitly requested
and installed.

State shape::

    {
        "files": {"calc": "def add(a, b): ...", "test_calc": "..."},
        "runner": "auto",        # auto | unittest | doctest | pytest
        "tests": ["test_calc"],  # optional target files/modules
        "timeout_s": 5.0,        # optional per-call timeout override
    }

Bare file keys without an extension are treated as Python module names
(``calc`` -> ``calc.py``); keys that already include an extension are written
verbatim.  ``rank`` is the passing-test ratio ``passed / total`` (monotonic in
``[0, 1]``), ``blame_ids`` contains failing test identifiers, and ``feedback``
carries test counts, runner name, and truncated diagnostics.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .oracle import (
    ORACLE_SCHEMA,
    STATUS_FAILED,
    STATUS_PARSE_FAIL,
    STATUS_VERIFIED,
    Verdict,
)

CODE_ORACLE_SCHEMA = "onb.code_oracle.v1"
STATUS_TIMEOUT = "timeout"

_RUNNER_NAME = "_onb_runner.py"
_RESULT_NAME = "_onb_result.json"
_SITECUSTOMIZE_NAME = "sitecustomize.py"
_RESERVED_NAMES = frozenset({_RUNNER_NAME, _RESULT_NAME, _SITECUSTOMIZE_NAME})


def _truncate(text: Any, limit: int = 1600) -> str:
    value = str(text or "")
    if len(value) <= limit:
        return value
    return value[: limit - 3] + "..."


def _normalize_filename(key: str) -> str:
    """Map a bare module key to ``.py`` and validate a safe relative path."""
    raw = str(key).replace("\\", "/").strip()
    if not raw:
        raise ValueError("empty filename")
    if raw.startswith("/") or raw.startswith("~"):
        raise ValueError(f"absolute path not allowed: {key!r}")
    parts = [part for part in raw.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise ValueError(f"path traversal not allowed: {key!r}")
    if not parts:
        raise ValueError(f"invalid filename: {key!r}")
    filename = "/".join(parts)
    if Path(filename).suffix == "":
        filename += ".py"
    if Path(filename).name in _RESERVED_NAMES:
        raise ValueError(f"reserved filename: {filename!r}")
    return filename


def _write_sitecustomize(root: Path) -> None:
    (root / _SITECUSTOMIZE_NAME).write_text(
        "class _OnbNetworkBlocked(OSError):\n"
        "    pass\n"
        "def _blocked(*args, **kwargs):\n"
        "    raise _OnbNetworkBlocked('network is disabled inside CodeTestOracle sandbox')\n"
        "try:\n"
        "    import socket\n"
        "    socket.socket.connect = _blocked\n"
        "    socket.socket.connect_ex = _blocked\n"
        "    socket.create_connection = _blocked\n"
        "except Exception:\n"
        "    pass\n",
        encoding="utf-8",
    )


_RUNNER_SCRIPT = r'''
from __future__ import annotations
import contextlib
import glob
import importlib
import io
import json
import os
import sys
import traceback
import unittest

ROOT = os.getcwd()
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
RESULT_PATH = os.path.join(ROOT, "_onb_result.json")


def write_result(payload):
    with open(RESULT_PATH, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)


def flatten(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from flatten(test)
        else:
            yield test


def run_unittest(config):
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=ROOT, pattern="test*.py", top_level_dir=ROOT)
    tests = list(flatten(suite))
    passed_ids = []
    failed_ids = []
    skipped_ids = []
    notes = []
    for test in tests:
        stream = io.StringIO()
        result = unittest.TestResult()
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            test(result)
        test_id = str(test.id())
        if result.wasSuccessful():
            passed_ids.append(test_id)
        else:
            if result.skipped:
                skipped_ids.append(test_id)
            if result.failures or result.errors:
                failed_ids.append(test_id)
                for _case, tb in (result.failures + result.errors):
                    notes.append(str(tb)[-1200:])
            elif test_id not in skipped_ids:
                failed_ids.append(test_id)
    if not tests:
        notes.append("no unittest tests discovered (pattern test*.py)")
    return {
        "runner": "unittest",
        "total": len(tests),
        "passed": len(passed_ids),
        "passed_ids": passed_ids,
        "failed_ids": failed_ids,
        "skipped_ids": skipped_ids,
        "notes": notes,
    }


def run_doctest(config):
    import doctest

    targets = config.get("tests") or []
    if not targets:
        targets = []
        for path in sorted(glob.glob(os.path.join(ROOT, "*.py"))):
            name = os.path.basename(path)
            if name.startswith("_") or name == "sitecustomize.py":
                continue
            targets.append(name)
    passed = 0
    total = 0
    failed_ids = []
    skipped_ids = []
    notes = []
    for target in targets:
        name = str(target)
        if name.endswith(".py"):
            name = os.path.splitext(os.path.basename(name))[0]
        try:
            module = importlib.import_module(name)
        except Exception:
            total += 1
            failed_ids.append(name)
            notes.append(traceback.format_exc()[-1200:])
            continue
        finder = doctest.DocTestFinder()
        for test in finder.find(module):
            if not test.examples:
                continue
            runner = doctest.DocTestRunner(verbose=False)
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                result = runner.run(test, out=stream.write)
            total += int(result.attempted)
            failed = int(result.failed)
            passed += max(0, int(result.attempted) - failed)
            if failed:
                failed_ids.append(f"{test.name or module.__name__}:{test.lineno}")
                notes.append(stream.getvalue()[-1200:])
    if total == 0:
        notes.append("no doctest examples discovered")
    return {
        "runner": "doctest",
        "total": total,
        "passed": passed,
        "passed_ids": [],
        "failed_ids": failed_ids,
        "skipped_ids": skipped_ids,
        "notes": notes,
    }


def run_pytest(config):
    try:
        import pytest
    except Exception as exc:
        return {
            "runner": "pytest",
            "total": 0,
            "passed": 0,
            "passed_ids": [],
            "failed_ids": [],
            "skipped_ids": [],
            "notes": [f"pytest unavailable: {type(exc).__name__}: {exc}"],
        }

    class Collector:
        def __init__(self):
            self.passed = []
            self.failed = []
            self.skipped = []
            self.notes = []

        @pytest.hookimpl(hookwrapper=True)
        def pytest_runtest_makereport(self, item, call):
            outcome = yield
            rep = outcome.get_result()
            nodeid = str(item.nodeid)
            if rep.when == "call":
                if rep.passed:
                    self.passed.append(nodeid)
                elif rep.skipped:
                    self.skipped.append(nodeid)
                elif rep.failed:
                    self.failed.append(nodeid)
                    self.notes.append(str(rep.longrepr)[-1200:])
            elif rep.when in ("setup", "teardown") and rep.failed:
                if nodeid not in self.failed:
                    self.failed.append(nodeid)
                    self.notes.append(str(rep.longrepr)[-1200:])

    collector = Collector()
    args = ["-q", "-p", "no:cacheprovider", "--tb=short"]
    args.extend(str(x) for x in (config.get("tests") or []))
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        pytest.main(args, plugins=[collector])
    dedup_passed = sorted(set(collector.passed) - set(collector.failed))
    dedup_failed = sorted(set(collector.failed) - set(dedup_passed))
    dedup_skipped = sorted(set(collector.skipped) - set(dedup_passed) - set(dedup_failed))
    total = len(dedup_passed) + len(dedup_failed) + len(dedup_skipped)
    if total == 0:
        collector.notes.append("no pytest tests discovered: " + stream.getvalue()[-800:])
    return {
        "runner": "pytest",
        "total": total,
        "passed": len(dedup_passed),
        "passed_ids": dedup_passed,
        "failed_ids": dedup_failed,
        "skipped_ids": dedup_skipped,
        "notes": collector.notes,
    }


config = {}
try:
    config_path = os.path.join(ROOT, "_onb_config.json")
    if os.path.isfile(config_path):
        with open(config_path, "r", encoding="utf-8") as fh:
            config = json.load(fh)
    runner = str(config.get("runner") or "unittest")
    if runner == "unittest":
        payload = run_unittest(config)
    elif runner == "doctest":
        payload = run_doctest(config)
    elif runner == "pytest":
        payload = run_pytest(config)
    else:
        payload = {
            "runner": runner,
            "total": 0,
            "passed": 0,
            "passed_ids": [],
            "failed_ids": [],
            "skipped_ids": [],
            "notes": [f"unknown runner {runner!r}"],
        }
except BaseException:
    payload = {
        "runner": str(config.get("runner") or "unittest"),
        "total": 0,
        "passed": 0,
        "passed_ids": [],
        "failed_ids": [],
        "skipped_ids": [],
        "notes": [traceback.format_exc()[-1600:]],
    }
write_result(payload)
'''


def _copy_files(
    state: Mapping[str, Any], root: Path
) -> Tuple[Dict[str, str], Dict[str, str]]:
    files_raw = state.get("files")
    if files_raw is None:
        # Convenience: a mapping of filename -> source strings.
        if state and all(isinstance(v, str) for v in state.values()):
            files_raw = state
        else:
            raise ValueError("state must include a 'files' mapping of filename -> source")
    if not isinstance(files_raw, Mapping) or not files_raw:
        raise ValueError("state['files'] must be a non-empty mapping")
    written: Dict[str, str] = {}
    sources: Dict[str, str] = {}
    for key, source in files_raw.items():
        if not isinstance(source, str):
            raise ValueError(f"source for {key!r} must be a string")
        rel = _normalize_filename(str(key))
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        resolved_root = root.resolve()
        try:
            dest.resolve().relative_to(resolved_root)
        except ValueError:
            raise ValueError(f"refusing to write outside sandbox: {key!r}")
        dest.write_text(source, encoding="utf-8")
        written[str(key)] = rel
        sources[rel] = source
    return written, sources


def _choose_runner(state: Mapping[str, Any], files: Mapping[str, str]) -> str:
    explicit = state.get("runner")
    explicit_s = str(explicit).strip().lower() if explicit is not None else "auto"
    if explicit_s and explicit_s != "auto":
        return explicit_s
    names = [Path(path).name for path in files]
    if any(name.startswith("test") or name.endswith("_test.py") for name in names):
        return "unittest"
    if any(">>>" in source for source in files.values()):
        return "doctest"
    return "unittest"


@dataclass(frozen=True)
class CodeTestOracle:
    """Sandboxed Python test oracle (stdlib unittest / doctest, optional pytest)."""

    name: str = "code_test_oracle"
    timeout_s: float = 5.0
    schema: str = CODE_ORACLE_SCHEMA
    oracle_schema: str = ORACLE_SCHEMA

    def check(self, state: Mapping[str, Any]) -> Verdict:
        if not isinstance(state, Mapping):
            return Verdict(
                status=STATUS_PARSE_FAIL,
                rank=0.0,
                blame_ids=("$",),
                feedback={"error": "state must be a mapping"},
            )
        requested_timeout = state.get("timeout_s", self.timeout_s)
        try:
            timeout_s = float(requested_timeout)
        except (TypeError, ValueError):
            timeout_s = float(self.timeout_s)
        timeout_s = max(0.05, min(timeout_s, 300.0))

        with tempfile.TemporaryDirectory(prefix="onb_code_oracle_") as tmp:
            root = Path(tmp)
            try:
                written, sources = _copy_files(state, root)
                runner = _choose_runner(state, sources)
            except ValueError as exc:
                return Verdict(
                    status=STATUS_PARSE_FAIL,
                    rank=0.0,
                    blame_ids=("$",),
                    feedback={"error": str(exc), "runner": str(state.get("runner") or "auto")},
                )
            _write_sitecustomize(root)
            (root / _RUNNER_NAME).write_text(_RUNNER_SCRIPT, encoding="utf-8")
            config: Dict[str, Any] = {"runner": runner}
            if state.get("tests"):
                config["tests"] = list(state.get("tests") or [])
            (root / "_onb_config.json").write_text(
                json.dumps(config, sort_keys=True), encoding="utf-8"
            )

            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(root),
                "TMPDIR": str(root),
                "PYTHONPATH": str(root),
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "LC_ALL": "C.UTF-8",
                "LANG": "C.UTF-8",
                # Best-effort network egress guards for Python stdlib clients.
                "HTTP_PROXY": "http://127.0.0.1:9",
                "HTTPS_PROXY": "http://127.0.0.1:9",
                "ALL_PROXY": "http://127.0.0.1:9",
                "NO_PROXY": "",
            }
            command = [sys.executable, _RUNNER_NAME]
            proc = subprocess.Popen(
                command,
                cwd=str(root),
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
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    proc.kill()
                try:
                    stdout, stderr = proc.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    stdout, stderr = "", ""
            returncode = proc.returncode

            if timed_out:
                return Verdict(
                    status=STATUS_TIMEOUT,
                    rank=0.0,
                    blame_ids=("timeout",),
                    feedback={
                        "schema": self.schema,
                        "runner": runner,
                        "timeout_s": timeout_s,
                        "timed_out": True,
                        "stdout": _truncate(stdout),
                        "stderr": _truncate(stderr),
                    },
                )

            result_path = root / _RESULT_NAME
            if not result_path.is_file():
                return Verdict(
                    status=STATUS_PARSE_FAIL,
                    rank=0.0,
                    blame_ids=("runner",),
                    feedback={
                        "schema": self.schema,
                        "runner": runner,
                        "returncode": returncode,
                        "error": "test runner did not produce a result file",
                        "stdout": _truncate(stdout),
                        "stderr": _truncate(stderr),
                    },
                )
            try:
                payload = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                return Verdict(
                    status=STATUS_PARSE_FAIL,
                    rank=0.0,
                    blame_ids=("runner",),
                    feedback={
                        "schema": self.schema,
                        "runner": runner,
                        "returncode": returncode,
                        "error": f"invalid runner result JSON: {exc}",
                        "stderr": _truncate(stderr),
                    },
                )

            total = int(payload.get("total", 0) or 0)
            passed = int(payload.get("passed", 0) or 0)
            failed_ids = [str(x) for x in (payload.get("failed_ids") or [])]
            skipped_ids = [str(x) for x in (payload.get("skipped_ids") or [])]
            notes = [_truncate(n) for n in (payload.get("notes") or [])]
            feedback: Dict[str, Any] = {
                "schema": self.schema,
                "runner": str(payload.get("runner", runner)),
                "total": total,
                "passed": passed,
                "failed": total - passed,
                "failed_ids": failed_ids,
                "skipped_ids": skipped_ids,
                "returncode": returncode,
                "failure_notes": notes[:8],
                "stdout": _truncate(stdout, 600),
                "stderr": _truncate(stderr, 600),
            }
            if total <= 0:
                feedback["error"] = notes[0] if notes else "no tests discovered"
                return Verdict(
                    status=STATUS_PARSE_FAIL,
                    rank=0.0,
                    blame_ids=("tests",),
                    feedback=feedback,
                )
            rank = float(passed) / float(total)
            if passed == total and not failed_ids:
                return Verdict(
                    status=STATUS_VERIFIED,
                    rank=rank,
                    blame_ids=(),
                    feedback=feedback,
                )
            blame = tuple(failed_ids) or tuple(skipped_ids) or ("tests",)
            return Verdict(
                status=STATUS_FAILED,
                rank=rank,
                blame_ids=blame,
                feedback=feedback,
            )


__all__ = [
    "CODE_ORACLE_SCHEMA",
    "STATUS_TIMEOUT",
    "CodeTestOracle",
]
