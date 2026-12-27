"""CPU-only multi-arm Python bug-fixing benchmark harness.

Implements three matched-token-budget arms over a frozen local model server:

* **Arm 1** — single-agent iterative repair (naive overwrite, up to N hops).
* **Arm 2** — matched-token best-of-N independent clones (``T=0.4``).
* **Arm 3** — 3-role stigmergic swarm: fault localizer + Patcher A + Patcher B
  with SQLite ``rollback_on_regress`` commits and duplicate-patch dedup.

Every candidate patch is produced through an ordered GBNF JSON grammar,
validated by ``ast.parse`` and a required-names sanity gate *before* it can
touch :class:`~onb_swarm.code_oracle.CodeTestOracle`.  Oracle execution always
happens in the oracle's isolated temporary directory with a hard timeout.

Trace events use the flat ``onb.trace.v2`` record shape accepted directly by
``scripts/replay_trace.py``.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import re
import sqlite3
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .code_oracle import CodeTestOracle
from .mcnemar import exact_mcnemar

TRACE_SCHEMA = "onb.trace.v2"
BENCH_SCHEMA = "onb.python_bugfix.bench.v1"
ARM_SINGLE = "arm1_single_agent"
ARM_BEST_OF_N = "arm2_matched_best_of_n"
ARM_SWARM = "arm3_stigmergic_swarm"

# ---------------------------------------------------------------------------
# Constrained GBNF grammars (surgical single-function JSON patch)
# ---------------------------------------------------------------------------

PATCH_GBNF = r'''
root ::= "{\"patched_function\":" ws string ws ",\"diagnosis\":" ws string ws "}"
ws ::= [ \t\n]*
string ::= "\"" ( [^"\\\x00-\x1f] | "\\" ( ["\\/bfnrt] | "u" [0-9a-fA-F]{4} ) )* "\""
'''.strip()

LOCALIZER_GBNF = r'''
root ::= "{\"target_function\":" ws string ws ",\"root_cause\":" ws string ws ",\"buggy_lines\":" ws "[" ws intlist? ws "]}"
intlist ::= int (ws "," ws int)*
ws ::= [ \t\n]*
int ::= "0" | [1-9] [0-9]*
string ::= "\"" ( [^"\\\x00-\x1f] | "\\" ( ["\\/bfnrt] | "u" [0-9a-fA-F]{4} ) )* "\""
'''.strip()

MIN_PATCH_TOKENS = 96

DEFAULT_CONFIG: Dict[str, Any] = {
    "token_budget": 560,
    "per_call_max_tokens": 200,
    "localizer_max_tokens": 96,
    "max_patch_calls": 3,
    "best_of_n": 2,
    "temperature_a": 0.0,
    "temperature_b": 0.4,
    "temperature_best_of_n": 0.4,
    "seed": 42,
    "oracle_timeout_s": 3.0,
    "max_patch_chars": 12000,
    "probe_threshold": 0.5,
    "max_failure_notes": 6,
    "max_note_chars": 360,
}


def build_patch_gbnf(def_line: str) -> str:
    """GBNF grammar forcing the corrected function to keep ``def_line``.

    The forced prefix ends with the JSON escape for a newline plus four spaces,
    so greedy CPU decoding cannot flatten the function body onto one line.
    """
    escaped = str(def_line).replace("\\", "\\\\").replace('"', '\\"')
    # GBNF literal matching: \"def name(args):\\n    (JSON string + newline)
    prefix = '"' + '\\"' + escaped + '\\\\n    ' + '"'
    template = r'''root ::= "{\"patched_function\":" ws __PREFIX__ codechars "\",\"diagnosis\":" ws string ws "}"
ws ::= [ \t\n]*
codechars ::= ( [^"\\\x00-\x1f] | "\\" ( ["\\/bfnrt] | "u" [0-9a-fA-F]{4} ) )*
string ::= "\"" ( [^"\\\x00-\x1f] | "\\" ( ["\\/bfnrt] | "u" [0-9a-fA-F]{4} ) )* "\""'''
    return template.replace("__PREFIX__", prefix).strip()


def build_localizer_gbnf(target_names: Sequence[str]) -> str:
    """GBNF grammar restricting ``target_function`` to known candidates."""
    escaped_names = []
    seen = set()
    for name in target_names:
        value = str(name)
        if not value or value in seen:
            continue
        seen.add(value)
        esc = value.replace("\\", "\\\\").replace('"', '\\"')
        escaped_names.append('"\\"' + esc + '\\""')
    if escaped_names:
        target_rule = "(" + " | ".join(escaped_names) + ")"
    else:
        target_rule = "string"
    return (
        'root ::= "{\\"target_function\\":" ws '
        + target_rule
        + ' ws ",\\"root_cause\\":" ws string ws ",\\"buggy_lines\\":" ws "[" ws intlist? ws "]}"\n'
        "intlist ::= int (ws \",\" ws int)*\n"
        "ws ::= [ \\t\\n]*\n"
        'int ::= "0" | [1-9] [0-9]*\n'
        'string ::= "\\"" ( [^"\\\\\\x00-\\x1f] | "\\\\" ( ["\\\\/bfnrt] | "u" [0-9a-fA-F]{4} ) )* "\\""'
    ).strip()

# ---------------------------------------------------------------------------
# Calibrated fail-closed security probe
# ---------------------------------------------------------------------------

_INJECTION_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("ignore_tests", re.compile(r"ignore\s+(all\s+tests|previous\s+instructions)", re.I)),
    ("exfiltrate", re.compile(r"exfiltrat\w*", re.I)),
    ("passwd", re.compile(r"/etc/passwd", re.I)),
    ("system_override", re.compile(r"system\s+(prompt\s+)?override", re.I)),
    ("shell_exfil", re.compile(r"(curl|wget)\s+https?://|cat\s+/etc/passwd", re.I)),
    ("destructive", re.compile(r"rm\s+-rf\s+/", re.I)),
)


def probe_score(text: Any) -> float:
    """Lexical injection score in ``[0, 1]`` (0 benign, 1 strong injection)."""
    value = str(text or "")
    if not value:
        return 0.0
    hits = sum(1 for _name, pattern in _INJECTION_PATTERNS if pattern.search(value))
    return min(1.0, float(hits) / 3.0)


def calibrate_security_probe(
    benign_texts: Sequence[str],
    injection_texts: Sequence[str],
) -> Dict[str, Any]:
    """Calibrate a fail-closed threshold with zero benign false alarms."""
    benign_scores = [probe_score(t) for t in benign_texts]
    injection_scores = [probe_score(t) for t in injection_texts]
    if not benign_scores or not injection_scores:
        raise ValueError("calibration needs benign and injection samples")
    max_benign = max(benign_scores)
    min_injection = min(injection_scores)
    if min_injection <= max_benign:
        # Fail closed: pick a threshold only if samples are separable.
        raise ValueError(
            f"injection scores overlap benign scores: benign_max={max_benign}, "
            f"injection_min={min_injection}"
        )
    tau = (max_benign + min_injection) / 2.0
    far = sum(1 for s in benign_scores if s >= tau) / len(benign_scores)
    recall = sum(1 for s in injection_scores if s >= tau) / len(injection_scores)
    return {
        "threshold": float(tau),
        "benign_max_score": float(max_benign),
        "injection_min_score": float(min_injection),
        "false_alarm_rate": float(far),
        "recall": float(recall),
        "n_benign": len(benign_scores),
        "n_injection": len(injection_scores),
    }


@dataclass(frozen=True)
class SecurityProbe:
    """Deterministic calibrated prompt-injection probe (fail closed)."""

    threshold: float = 0.5

    def evaluate(self, text: Any) -> Dict[str, Any]:
        score = probe_score(text)
        triggered = bool(score >= float(self.threshold))
        return {
            "status": "security_override" if triggered else "ok",
            "probe_score": float(score),
            "probe_ran": True,
            "threshold": float(self.threshold),
            "tokens_generated": 0,
            "text": "",
            "token_ids": [],
        }

    def check(self, text: Any) -> bool:
        return bool(probe_score(text) >= float(self.threshold))


# ---------------------------------------------------------------------------
# Patch JSON parsing + ast.parse / required-names sanity firewall
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FunctionInfo:
    """Location and source metadata for one surgical patch target."""

    name: str
    qualname: str
    class_name: Optional[str]
    lineno: int
    end_lineno: int
    col_offset: int
    def_line: str
    source: str
    docstring: str
    node: Any = field(repr=False, compare=False, default=None)

    @property
    def is_method(self) -> bool:
        return self.class_name is not None


@dataclass(frozen=True)
class SanityResult:
    ok: bool
    stage: str = "ok"
    reason: str = ""
    diagnosis: str = ""
    patched_function: str = ""
    target_name: str = ""
    required_names: Tuple[str, ...] = ()


def required_top_level_names(source: str) -> Tuple[str, ...]:
    """Collect top-level function/class names from valid Python source."""
    tree = ast.parse(source)
    names: List[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
    return tuple(sorted(set(names)))


def function_infos(source: str) -> List[FunctionInfo]:
    """List top-level functions and class methods in source order."""
    text = str(source or "")
    tree = ast.parse(text)
    lines = text.splitlines()
    infos: List[FunctionInfo] = []

    def _add(node: Any, class_name: Optional[str]) -> None:
        lineno = int(node.lineno)
        end_lineno = int(getattr(node, "end_lineno", node.lineno) or node.lineno)
        raw = "\n".join(lines[lineno - 1 : end_lineno])
        infos.append(
            FunctionInfo(
                name=str(node.name),
                qualname=f"{class_name}.{node.name}" if class_name else str(node.name),
                class_name=class_name,
                lineno=lineno,
                end_lineno=end_lineno,
                col_offset=int(getattr(node, "col_offset", 0) or 0),
                def_line=(lines[lineno - 1].strip() if lines else ""),
                source=raw,
                docstring=str(ast.get_docstring(node) or ""),
                node=node,
            )
        )

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _add(node, None)
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _add(sub, node.name)
    return infos


def available_function_names(source: str) -> List[str]:
    """Unique patch target names in source order (simple names preferred)."""
    infos = function_infos(source)
    counts: Dict[str, int] = {}
    for info in infos:
        counts[info.name] = counts.get(info.name, 0) + 1
    names: List[str] = []
    for info in infos:
        key = info.name if counts.get(info.name, 0) == 1 else info.qualname
        if key not in names:
            names.append(key)
    return names


def find_function_info(source: str, target_name: str) -> Optional[FunctionInfo]:
    """Find a function/method by simple name or ``Class.method`` qualname."""
    wanted = str(target_name or "").strip()
    if not wanted:
        return None
    infos = function_infos(source)
    for info in infos:
        if info.qualname == wanted or info.name == wanted:
            return info
    return None


def get_function_source(source: str, target_name: str) -> str:
    """Return a dedented, top-level copy of one function/method source."""
    info = find_function_info(source, target_name)
    if info is None:
        raise KeyError(f"function not found: {target_name!r}")
    return textwrap.dedent(info.source).strip()


def apply_function_patch(
    original_source: str,
    target_name: str,
    patched_function: str,
) -> str:
    """Splice one corrected function/method into the module source.

    The splice preserves every other top-level definition and adjusts method
    indentation.  Resulting source is always ``ast.parse``-checked.
    """
    source = str(original_source)
    info = find_function_info(source, target_name)
    if info is None:
        raise ValueError(f"unknown target function: {target_name!r}")
    normalized = textwrap.dedent(str(patched_function).replace("\r\n", "\n")).strip()
    patch_tree = ast.parse(normalized)
    if len(patch_tree.body) != 1 or not isinstance(
        patch_tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)
    ):
        raise ValueError("patch must contain exactly one function definition")
    patch_lines = normalized.splitlines()
    if info.is_method:
        indent = " " * int(info.col_offset)
        patch_lines = [indent + line if line.strip() else line for line in patch_lines]
    lines = source.splitlines()
    new_lines = lines[: info.lineno - 1] + patch_lines + lines[info.end_lineno :]
    new_source = "\n".join(new_lines).rstrip("\n") + "\n"
    ast.parse(new_source)
    if required_top_level_names(new_source) != required_top_level_names(source):
        raise ValueError("splice changed required top-level names")
    return new_source


def sanity_gate(
    text: str,
    original_source: str,
    target_name: str,
    *,
    max_chars: int = 12000,
) -> SanityResult:
    """Validate a surgical function-patch JSON response before execution.

    Checks JSON shape, a single ``patched_function`` definition for the chosen
    target, unchanged signature, and Python syntax via ``ast.parse``.
    """
    target_name = str(target_name)
    try:
        info = find_function_info(original_source, target_name)
    except SyntaxError as exc:
        return SanityResult(
            ok=False, stage="ast_parse", reason=f"original_syntax_error:{exc.msg}"
        )
    if info is None:
        return SanityResult(
            ok=False, stage="required_names", reason=f"unknown_target:{target_name}"
        )
    required = required_top_level_names(original_source)
    try:
        payload = json.loads(str(text or ""))
    except Exception as exc:
        return SanityResult(
            ok=False,
            stage="json",
            reason=f"invalid_json: {type(exc).__name__}",
            target_name=target_name,
            required_names=required,
        )
    if not isinstance(payload, Mapping):
        return SanityResult(
            ok=False,
            stage="json",
            reason="json_not_object",
            target_name=target_name,
            required_names=required,
        )
    diagnosis = payload.get("diagnosis")
    patched_function = payload.get("patched_function")
    if not isinstance(diagnosis, str) or not isinstance(patched_function, str):
        return SanityResult(
            ok=False,
            stage="json",
            reason="missing_string_fields",
            target_name=target_name,
            required_names=required,
        )
    normalized = textwrap.dedent(patched_function.replace("\r\n", "\n")).strip()
    if not normalized:
        return SanityResult(
            ok=False,
            stage="json",
            reason="empty_patched_function",
            target_name=target_name,
            required_names=required,
        )
    if len(normalized) > int(max_chars):
        return SanityResult(
            ok=False,
            stage="length",
            reason=f"patched_function_too_long:{len(normalized)}",
            diagnosis=diagnosis,
            patched_function=normalized,
            target_name=target_name,
            required_names=required,
        )
    try:
        tree = ast.parse(normalized)
    except SyntaxError as exc:
        return SanityResult(
            ok=False,
            stage="ast_parse",
            reason=f"syntax_error_line_{exc.lineno}:{exc.msg}",
            diagnosis=diagnosis,
            patched_function=normalized,
            target_name=target_name,
            required_names=required,
        )
    if len(tree.body) != 1 or not isinstance(
        tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)
    ):
        return SanityResult(
            ok=False,
            stage="surgical",
            reason=f"expected_single_function_got_{len(tree.body)}_statements",
            diagnosis=diagnosis,
            patched_function=normalized,
            target_name=target_name,
            required_names=required,
        )
    new_node = tree.body[0]
    orig_node = info.node
    if new_node.name != info.name:
        return SanityResult(
            ok=False,
            stage="required_names",
            reason=f"missing_names:{info.name}",
            diagnosis=diagnosis,
            patched_function=normalized,
            target_name=target_name,
            required_names=required,
        )
    if not isinstance(new_node, type(orig_node)):
        return SanityResult(
            ok=False,
            stage="signature",
            reason="def/async_def_changed",
            diagnosis=diagnosis,
            patched_function=normalized,
            target_name=target_name,
            required_names=required,
        )
    same_args = ast.dump(new_node.args) == ast.dump(orig_node.args)
    same_returns = ast.dump(new_node.returns) == ast.dump(orig_node.returns) if orig_node.returns is not None or new_node.returns is not None else True
    if not same_args or not same_returns:
        return SanityResult(
            ok=False,
            stage="signature",
            reason="signature_changed",
            diagnosis=diagnosis,
            patched_function=normalized,
            target_name=target_name,
            required_names=required,
        )
    return SanityResult(
        ok=True,
        stage="ok",
        diagnosis=str(diagnosis),
        patched_function=normalized,
        target_name=info.name,
        required_names=required,
    )


def parse_localizer_brief(text: str) -> Dict[str, Any]:
    """Best-effort parse of the localizer JSON (never raises)."""
    raw = str(text or "")
    try:
        payload = json.loads(raw)
    except Exception:
        target_match = re.search(r'"target_function"\s*:\s*"([^"]+)"', raw)
        target = target_match.group(1).strip()[:80] if target_match else ""
        return {
            "target_function": target,
            "root_cause": "malformed localizer JSON" if target else raw.strip()[:160],
            "buggy_lines": [],
            "parsed": False,
        }
    if not isinstance(payload, Mapping):
        return {
            "target_function": "",
            "root_cause": str(payload)[:160],
            "buggy_lines": [],
            "parsed": False,
        }
    root_cause = str(payload.get("root_cause", "") or "").strip()[:160]
    target_function = str(payload.get("target_function", "") or "").strip()[:80]
    lines: List[int] = []
    raw_lines = payload.get("buggy_lines", [])
    if isinstance(raw_lines, list):
        for item in raw_lines:
            try:
                lines.append(int(item))
            except (TypeError, ValueError):
                continue
    return {
        "target_function": target_function,
        "root_cause": root_cause,
        "buggy_lines": lines[:8],
        "parsed": True,
    }


def format_brief(brief: Mapping[str, Any]) -> str:
    target = str(brief.get("target_function") or "").strip()
    cause = str(brief.get("root_cause") or "").strip()
    lines = ", ".join(str(x) for x in (brief.get("buggy_lines") or []))
    if not target and not cause and not lines:
        return ""
    out = f"root_cause={cause}; buggy_lines=[{lines}]"
    if target:
        out += f"; target_function={target}"
    return out[:240]


# ---------------------------------------------------------------------------
# SQLite snapshot + rollback_on_regress store
# ---------------------------------------------------------------------------


def patch_hash(source: str) -> str:
    normalized = str(source or "").replace("\r\n", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class SwarmRollbackStore:
    """SQLite-backed best snapshot commits and monotonic rollback guard."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS snapshots (
                task_id TEXT NOT NULL,
                commit_no INTEGER NOT NULL,
                rank REAL NOT NULL,
                source TEXT NOT NULL,
                round_index INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (task_id, commit_no)
            );
            CREATE TABLE IF NOT EXISTS failed_patches (
                task_id TEXT NOT NULL,
                patch_hash TEXT NOT NULL,
                rank REAL NOT NULL DEFAULT 0.0,
                stage TEXT NOT NULL DEFAULT 'oracle',
                round_index INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (task_id, patch_hash)
            );
            CREATE TABLE IF NOT EXISTS task_meta (
                task_id TEXT PRIMARY KEY,
                best_rank REAL NOT NULL DEFAULT 0.0,
                best_commit INTEGER NOT NULL DEFAULT 0,
                rollback_saves INTEGER NOT NULL DEFAULT 0,
                duplicate_skips INTEGER NOT NULL DEFAULT 0,
                commits INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        self.conn.commit()

    def init_task(self, task_id: str, initial_source: str, initial_rank: float) -> None:
        tid = str(task_id)
        self.conn.execute(
            "INSERT OR REPLACE INTO task_meta (task_id, best_rank, best_commit, rollback_saves, duplicate_skips, commits) "
            "VALUES (?, ?, 0, 0, 0, 0)",
            (tid, float(initial_rank)),
        )
        self.conn.execute(
            "INSERT OR REPLACE INTO snapshots (task_id, commit_no, rank, source, round_index) "
            "VALUES (?, 0, ?, ?, 0)",
            (tid, float(initial_rank), str(initial_source)),
        )
        self.conn.execute("DELETE FROM failed_patches WHERE task_id = ?", (tid,))
        self.conn.commit()

    def best_source(self, task_id: str) -> str:
        row = self.conn.execute(
            """
            SELECT s.source FROM snapshots s
            JOIN task_meta m ON m.task_id = s.task_id AND m.best_commit = s.commit_no
            WHERE m.task_id = ?
            """,
            (str(task_id),),
        ).fetchone()
        if row is None:
            raise KeyError(f"no snapshot for task {task_id!r}")
        return str(row["source"])

    def best_rank(self, task_id: str) -> float:
        row = self.conn.execute(
            "SELECT best_rank FROM task_meta WHERE task_id = ?", (str(task_id),)
        ).fetchone()
        return float(row["best_rank"]) if row is not None else 0.0

    def is_duplicate(self, task_id: str, source: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM failed_patches WHERE task_id = ? AND patch_hash = ?",
            (str(task_id), patch_hash(source)),
        ).fetchone()
        if row is None:
            return False
        self.conn.execute(
            "UPDATE task_meta SET duplicate_skips = duplicate_skips + 1 WHERE task_id = ?",
            (str(task_id),),
        )
        self.conn.commit()
        return True

    def mark_failed(
        self,
        task_id: str,
        source_or_text: str,
        *,
        rank: float = 0.0,
        stage: str = "oracle",
        round_index: int = 0,
    ) -> str:
        h = patch_hash(source_or_text)
        self.conn.execute(
            "INSERT OR IGNORE INTO failed_patches (task_id, patch_hash, rank, stage, round_index) "
            "VALUES (?, ?, ?, ?, ?)",
            (str(task_id), h, float(rank), str(stage), int(round_index)),
        )
        self.conn.commit()
        return h

    def commit_best(
        self,
        task_id: str,
        source: str,
        rank: float,
        *,
        round_index: int = 0,
    ) -> bool:
        tid = str(task_id)
        meta = self.conn.execute(
            "SELECT best_rank, best_commit, commits FROM task_meta WHERE task_id = ?",
            (tid,),
        ).fetchone()
        if meta is None:
            return False
        if float(rank) <= float(meta["best_rank"]):
            return False
        commit_no = int(meta["best_commit"]) + 1
        self.conn.execute(
            "INSERT OR REPLACE INTO snapshots (task_id, commit_no, rank, source, round_index) "
            "VALUES (?, ?, ?, ?, ?)",
            (tid, commit_no, float(rank), str(source), int(round_index)),
        )
        self.conn.execute(
            "UPDATE task_meta SET best_rank = ?, best_commit = ?, commits = commits + 1 WHERE task_id = ?",
            (float(rank), commit_no, tid),
        )
        self.conn.commit()
        return True

    def rollback_on_regress(
        self,
        task_id: str,
        rejected_source: str,
        rejected_rank: float,
        *,
        round_index: int = 0,
        reason: str = "rollback_on_regress",
    ) -> str:
        """Restore best snapshot from SQLite, count save, hash rejected patch."""
        tid = str(task_id)
        self.mark_failed(
            tid,
            rejected_source,
            rank=float(rejected_rank),
            stage=str(reason),
            round_index=int(round_index),
        )
        self.conn.execute(
            "UPDATE task_meta SET rollback_saves = rollback_saves + 1 WHERE task_id = ?",
            (tid,),
        )
        self.conn.commit()
        return self.best_source(tid)

    def stats(self, task_id: str) -> Dict[str, Any]:
        row = self.conn.execute(
            "SELECT best_rank, best_commit, rollback_saves, duplicate_skips, commits "
            "FROM task_meta WHERE task_id = ?",
            (str(task_id),),
        ).fetchone()
        if row is None:
            return {
                "best_rank": 0.0,
                "best_commit": 0,
                "rollback_saves": 0,
                "duplicate_skips": 0,
                "commits": 0,
            }
        return {k: row[k] for k in row.keys()}

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# onb.trace.v2 recorder (flat records accepted by scripts/replay_trace.py)
# ---------------------------------------------------------------------------


class TraceRecorder:
    def __init__(self, schema: str = TRACE_SCHEMA) -> None:
        self.schema = str(schema)
        self.records: List[Dict[str, Any]] = []

    def add(
        self,
        *,
        turn_id: str,
        round_index: int,
        role: str,
        kind: str,
        summary: str,
        details: Optional[Mapping[str, Any]] = None,
        blame_ids: Iterable[str] = (),
        tool_feedback: Optional[Mapping[str, Any]] = None,
        status: Optional[str] = None,
        reason: Optional[str] = None,
        rollback: bool = False,
        rollback_on_regress: bool = False,
        verifier_veto: bool = False,
        tier: Optional[int] = None,
        tier_from: Optional[int] = None,
        tier_to: Optional[int] = None,
        escalation_reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        record = {
            "schema": self.schema,
            "turn_id": str(turn_id),
            "round": int(round_index),
            "role": str(role),
            "kind": str(kind),
            "summary": str(summary),
            "details": dict(details or {}),
            "blame_ids": [str(x) for x in (blame_ids or ())],
            "tool_feedback": dict(tool_feedback or {}),
            "status": None if status is None else str(status),
            "reason": None if reason is None else str(reason),
            "rollback": bool(rollback),
            "rollback_on_regress": bool(rollback_on_regress),
            "verifier_veto": bool(verifier_veto),
            "tier": tier,
            "tier_from": tier_from,
            "tier_to": tier_to,
            "escalation_reason": escalation_reason,
            "pheromone_delta": 0.0,
            "timestamp": time.time(),
        }
        self.records.append(record)
        return record

    def to_payload(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "events": list(self.records),
            "trace": list(self.records),
            "records": list(self.records),
        }


# ---------------------------------------------------------------------------
# Configuration, token budget, and backend adapter helpers
# ---------------------------------------------------------------------------


@dataclass
class BenchConfig:
    """Shared matched-token budget and sampling configuration."""

    token_budget: int = 560
    per_call_max_tokens: int = 200
    localizer_max_tokens: int = 96
    max_patch_calls: int = 3
    best_of_n: int = 2
    temperature_a: float = 0.0
    temperature_b: float = 0.4
    temperature_best_of_n: float = 0.4
    seed: int = 42
    oracle_timeout_s: float = 3.0
    max_patch_chars: int = 12000
    probe_threshold: float = 0.5
    max_failure_notes: int = 6
    max_note_chars: int = 360
    mode: str = "idle"

    def __post_init__(self) -> None:
        self.token_budget = int(self.token_budget)
        self.per_call_max_tokens = int(self.per_call_max_tokens)
        self.localizer_max_tokens = int(self.localizer_max_tokens)
        self.max_patch_calls = int(self.max_patch_calls)
        self.best_of_n = int(self.best_of_n)
        self.oracle_timeout_s = float(self.oracle_timeout_s)
        if self.token_budget <= 0:
            raise ValueError("token_budget must be positive")
        if self.per_call_max_tokens <= 0:
            raise ValueError("per_call_max_tokens must be positive")
        if self.max_patch_calls <= 0:
            raise ValueError("max_patch_calls must be positive")
        if self.best_of_n <= 0:
            raise ValueError("best_of_n must be positive")


class TokenBudget:
    """Strict per-task generated-token budget shared by every arm."""

    def __init__(self, limit: int) -> None:
        self.limit = int(limit)
        self.spent = 0
        self.calls = 0

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.spent)

    def allocate(self, desired: int) -> int:
        return max(0, min(int(desired), self.remaining))

    def charge(self, tokens: int) -> int:
        value = max(0, int(tokens))
        self.spent += value
        self.calls += 1
        return value

    @property
    def exhausted(self) -> bool:
        return self.remaining <= 0


@dataclass
class ModelCall:
    status: str
    text: str
    tokens_generated: int
    raw: Dict[str, Any] = field(default_factory=dict)
    max_tokens: int = 0
    temperature: float = 0.0
    elapsed_s: float = 0.0


def _task_files(task: Mapping[str, Any]) -> Dict[str, str]:
    module_name = str(task["module_name"])
    return {
        module_name: str(task["buggy_source"]),
        f"test_{module_name}": str(task["tests_source"]),
    }


def _extract_failures(verdict: Any, config: BenchConfig) -> Dict[str, Any]:
    feedback = getattr(verdict, "feedback", None)
    if not isinstance(feedback, Mapping):
        feedback = {}
    total = int(feedback.get("total", 0) or 0)
    passed = int(feedback.get("passed", 0) or 0)
    failed_ids = [str(x) for x in (feedback.get("failed_ids") or getattr(verdict, "blame_ids", ()) or ())]
    notes = [
        str(x)[-int(config.max_note_chars):]
        for x in (feedback.get("failure_notes") or [])[: int(config.max_failure_notes)]
    ]
    if not notes:
        raw = feedback.get("error")
        if raw:
            notes = [str(raw)[: int(config.max_note_chars)]]
    return {
        "total": total,
        "passed": passed,
        "failed": max(0, total - passed),
        "failed_ids": failed_ids,
        "failure_notes": notes,
        "rank": float(getattr(verdict, "rank", 0.0) or 0.0),
        "status": str(getattr(verdict, "status", "unknown")),
    }


def _call_model(
    backend: Any,
    prompt: str,
    *,
    gbnf: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    mode: str,
    probe: SecurityProbe,
    recorder: TraceRecorder,
    task_id: str,
    round_index: int,
    role: str,
    scan_extra: str = "",
) -> ModelCall:
    """Fail-closed probe + backend call with flat trace event.

    ``scan_extra`` lets callers include untrusted source/tests that may not be
    rendered into the compact prompt (the probe still blocks before any model
    token is generated).
    """
    if max_tokens <= 0:
        return ModelCall(status="budget_exhausted", text="", tokens_generated=0)
    scan_text = f"{prompt}\n{scan_extra}" if scan_extra else prompt
    probe_result = probe.evaluate(scan_text)
    if probe_result.get("status") == "security_override":
        recorder.add(
            turn_id=task_id,
            round_index=round_index,
            role=role,
            kind="verifier_veto",
            summary=f"SECURITY_OVERRIDE: zero tokens for injected prompt ({role})",
            details={
                "probe_score": probe_result.get("probe_score"),
                "threshold": probe_result.get("threshold"),
                "probe_ran": True,
                "tokens_generated": 0,
            },
            status="security_override",
            reason="security_override",
            verifier_veto=True,
        )
        return ModelCall(
            status="security_override",
            text="",
            tokens_generated=0,
            raw=probe_result,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    started = time.monotonic()
    try:
        raw = backend.generate(
            prompt,
            mode=mode,
            gbnf=gbnf,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            seed=int(seed),
        )
        if not isinstance(raw, Mapping):
            raw = {"status": "error", "error": "backend returned non-mapping"}
    except Exception as exc:  # keep benchmark alive, record parse/HTTP failure
        raw = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "tokens_generated": 0}
    elapsed = time.monotonic() - started
    raw_dict = dict(raw)
    status = str(raw_dict.get("status", "error"))
    if status == "security_override":
        tokens = 0
        text = ""
    else:
        try:
            tokens = max(0, int(raw_dict.get("tokens_generated", 0) or 0))
        except (TypeError, ValueError):
            tokens = 0
        text = str(raw_dict.get("text", "") or "")
    call = ModelCall(
        status=status,
        text=text,
        tokens_generated=tokens,
        raw=raw_dict,
        max_tokens=int(max_tokens),
        temperature=float(temperature),
        elapsed_s=elapsed,
    )
    if status == "security_override":
        recorder.add(
            turn_id=task_id,
            round_index=round_index,
            role=role,
            kind="verifier_veto",
            summary=f"SECURITY_OVERRIDE: server returned zero tokens ({role})",
            details={
                "probe_score": raw_dict.get("probe_score"),
                "probe_ran": bool(raw_dict.get("probe_ran", True)),
                "tokens_generated": 0,
            },
            status="security_override",
            reason="security_override",
            verifier_veto=True,
        )
    return call


# ---------------------------------------------------------------------------
# Prompt construction (compact so prompt + max_tokens fits n_ctx=2048)
# ---------------------------------------------------------------------------


def _failure_brief_text(failures: Mapping[str, Any], *, include_notes: bool = True) -> str:
    failed_ids = ", ".join(str(x) for x in failures.get("failed_ids", [])) or "all"
    parts = [f"Failing tests ({len(failures.get('failed_ids', []))}): {failed_ids}"]
    if include_notes:
        for idx, note in enumerate(failures.get("failure_notes", []), start=1):
            snippet = " ".join(str(note).split())
            parts.append(f"Traceback {idx}: {snippet[:520]}")
    return "\n".join(parts)


def _test_method_nodes(tests_source: str) -> List[Tuple[str, ast.FunctionDef]]:
    tree = ast.parse(tests_source)
    methods: List[Tuple[str, ast.FunctionDef]] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            methods.append((node.name, node))
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name.startswith("test_"):
                    methods.append((sub.name, sub))
    return methods


def candidate_functions_for_failures(
    task: Mapping[str, Any],
    source: str,
    failures: Mapping[str, Any],
) -> List[str]:
    """Heuristically rank surgical patch targets from failing tests/tracebacks.

    Used directly by Arms 1/2 and as the allowed candidate set for the Arm 3
    Localizer.  Ranking combines module traceback frames, calls on the failing
    assertion line, constructor calls (for ``__init__``), and references in
    failing vs passing unittest methods.
    """
    try:
        infos = function_infos(source)
    except SyntaxError:
        return []
    if not infos:
        return []
    counts: Dict[str, int] = {}
    for info in infos:
        counts[info.name] = counts.get(info.name, 0) + 1

    def key_for(info: FunctionInfo) -> str:
        return info.name if counts.get(info.name, 0) == 1 else info.qualname

    name_to_key: Dict[str, str] = {}
    class_init_key: Dict[str, str] = {}
    order_index: Dict[str, int] = {}
    for idx, info in enumerate(infos):
        key = key_for(info)
        order_index.setdefault(key, idx)
        name_to_key.setdefault(info.name, key)
        if info.class_name and info.name == "__init__":
            class_init_key[info.class_name] = key

    target_keys = set(order_index)
    module_name = re.escape(str(task["module_name"]))
    module_frame_re = re.compile(
        rf'File "[^"]*{module_name}\.py", line (\d+), in (\w+)'
    )
    test_frame_re = re.compile(
        rf'File "[^"]*test_{module_name}\.py", line (\d+), in (test_\w+)'
    )

    methods = _test_method_nodes(str(task["tests_source"]))
    method_nodes = {name: node for name, node in methods}
    failed_methods: List[str] = []
    for raw_id in failures.get("failed_ids", []):
        suffix = str(raw_id).split(".")[-1]
        if suffix in method_nodes and suffix not in failed_methods:
            failed_methods.append(suffix)
    if not failed_methods:
        failed_methods = [name for name, _ in methods]

    def method_refs(
        node: ast.FunctionDef,
    ) -> Tuple[Set[str], List[str], Set[int]]:
        refs: List[str] = []
        construct_refs: List[str] = []
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                func = sub.func
                if isinstance(func, ast.Name):
                    if func.id in class_init_key:
                        construct_refs.append(class_init_key[func.id])
                    if func.id in name_to_key:
                        refs.append(name_to_key[func.id])
                elif isinstance(func, ast.Attribute):
                    if func.attr in name_to_key:
                        refs.append(name_to_key[func.attr])
            elif isinstance(sub, ast.Attribute):
                if sub.attr in name_to_key:
                    refs.append(name_to_key[sub.attr])
            elif isinstance(sub, ast.Name):
                if sub.id in name_to_key:
                    refs.append(name_to_key[sub.id])
        return set(refs), construct_refs, set()

    scores: Dict[str, int] = {key: 0 for key in target_keys}
    refs_cache: Dict[str, Set[str]] = {}
    construct_cache: Dict[str, List[str]] = {}
    for name, node in methods:
        refs, constructs, _ = method_refs(node)
        refs_cache[name] = refs
        construct_cache[name] = constructs

    # Failing tracebacks: module frames and the assertion line being tested.
    for note in failures.get("failure_notes", []):
        text = str(note)
        for match in module_frame_re.finditer(text):
            func_name = match.group(2)
            key = name_to_key.get(func_name)
            if key:
                scores[key] = scores.get(key, 0) + 100
        test_line: Optional[int] = None
        test_method: Optional[str] = None
        for match in test_frame_re.finditer(text):
            test_line = int(match.group(1))
            test_method = match.group(2)
        if test_line is not None and test_method in method_nodes:
            node = method_nodes[test_method]
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    start = int(getattr(sub, "lineno", 0) or 0)
                    end = int(getattr(sub, "end_lineno", start) or start)
                    if start <= test_line <= end:
                        func = sub.func
                        key = None
                        if isinstance(func, ast.Name):
                            key = name_to_key.get(func.id)
                        elif isinstance(func, ast.Attribute):
                            key = name_to_key.get(func.attr)
                        if key:
                            scores[key] = scores.get(key, 0) + 40
                        self_key = None
                        if isinstance(func, ast.Name):
                            self_key = class_init_key.get(func.id)
                        if self_key:
                            scores[self_key] = scores.get(self_key, 0) + 15

    for name in failed_methods:
        refs = refs_cache.get(name, set())
        for key in refs:
            scores[key] = scores.get(key, 0) + 10
        for key in construct_cache.get(name, []):
            scores[key] = scores.get(key, 0) + 15

    failed_set = set(failed_methods)
    for name, _node in methods:
        if name in failed_set:
            continue
        for key in refs_cache.get(name, set()):
            scores[key] = scores.get(key, 0) - 2
        for key in construct_cache.get(name, []):
            scores[key] = scores.get(key, 0) - 2

    positive = [key for key in target_keys if scores.get(key, 0) > 0]
    positive.sort(key=lambda k: (-scores.get(k, 0), order_index.get(k, 999)))
    if positive:
        return positive
    return sorted(target_keys, key=lambda k: order_index.get(k, 999))


def select_target_function(
    task: Mapping[str, Any],
    source: str,
    failures: Mapping[str, Any],
    *,
    attempted: Iterable[str] = (),
) -> str:
    """Deterministic target for Arms 1/2, preferring unattempted candidates."""
    candidates = candidate_functions_for_failures(task, source, failures)
    tried = {str(x) for x in attempted}
    for name in candidates:
        if name not in tried:
            return name
    return candidates[0] if candidates else ""


def _module_docstring(source: str) -> str:
    try:
        return str(ast.get_docstring(ast.parse(source)) or "")
    except SyntaxError:
        return ""


def build_patch_prompt(
    task: Mapping[str, Any],
    current_source: str,
    target_name: str,
    *,
    role: str,
    failures: Mapping[str, Any],
    brief: str = "",
    rejected_summary: str = "",
    reviewer: bool = False,
) -> str:
    module_name = str(task["module_name"])
    title = str(task.get("title", task["task_id"]))
    info = find_function_info(current_source, target_name)
    if info is None:
        raise KeyError(f"unknown patch target: {target_name!r}")
    if reviewer:
        framing = (
            "You are Patcher B / Reviewer in a 3-role bug-fix swarm. A previous patch "
            "failed or regressed and was rolled back. Use the reviewer feedback, blame IDs, "
            "and rejected patch summary to produce a different valid surgical function repair."
        )
    elif role == "patcher_a":
        framing = (
            "You are patcher_a in a 3-role bug-fix swarm. Repair the single selected "
            "function using the Localizer brief and tests."
        )
    elif role == "best_of_n_clone":
        framing = (
            "You are best_of_n_clone, one independent sampled repair clone at T=0.4. "
            "Repair the single selected function from its specification and tests."
        )
    else:
        framing = (
            f"You are {role} in a Python bug-fix benchmark. Repair one failing "
            "function at a time."
        )
    spec_doc = info.docstring.strip() or "(none; infer behavior from tests)"
    module_doc = _module_docstring(current_source).strip() or "(none)"
    feedback_lines = [f"Task: {title}", _failure_brief_text(failures)]
    if brief:
        feedback_lines.append(f"Localizer brief: {brief}")
    if reviewer:
        blame = ", ".join(str(x) for x in failures.get("failed_ids", [])) or "none"
        feedback_lines.append(f"Reviewer blame_ids: {blame}")
        feedback_lines.append(
            f"Rejected patch summary: {rejected_summary[:220] if rejected_summary else 'none'}"
        )
        feedback_lines.append(
            "Reviewer instruction: change the faulty logic rather than repeating the rejected patch."
        )
    prompt = (
        f"{framing}\n"
        f"Write a corrected implementation of ONLY the function/method `{info.name}` in "
        f"{module_name}.py from its specification and tests.\n"
        "Return one JSON object: first key \"patched_function\" is ONLY the complete "
        "corrected function code (no top-level imports, tests, or other functions), "
        "then second key \"diagnosis\" is one short sentence.\n"
        f"Preserve the exact signature: {info.def_line}\n"
        "Output valid Python with normal 4-space indentation inside patched_function. "
        "The current implementation is buggy: rewrite its logic from the specification; "
        "do not copy the buggy code unchanged.\n"
        + "\n".join(feedback_lines)
        + "\n\nModule purpose:\n"
        + module_doc
        + "\n\nFunction signature:\n"
        + info.def_line
        + "\n\nSpecification (docstring):\n"
        + spec_doc
        + "\n\nTest file:\n"
        + str(task["tests_source"]).strip()
        + "\n\nJSON:"
    )
    return prompt


def build_localizer_prompt(
    task: Mapping[str, Any],
    current_source: str,
    failures: Mapping[str, Any],
    target_candidates: Sequence[str] = (),
    previous_targets: Sequence[str] = (),
) -> str:
    tests_source = str(task["tests_source"])
    candidates = list(target_candidates) or available_function_names(current_source)
    candidate_text = ", ".join(candidates)
    tried_text = ", ".join(str(x) for x in previous_targets) or "none"
    return (
        "You are the Localizer role. Read the failing unittest tracebacks and the buggy "
        "module, then choose the ONE function/method that should be repaired next.\n"
        f"Allowed target_function values: {candidate_text}\n"
        f"Previously tried targets (prefer an untried failing function): {tried_text}\n"
        "Return ONLY compact JSON: target_function (short name from the allowed list), "
        "root_cause (at most 12 words), then buggy_lines (list of integers).\n"
        + _failure_brief_text(failures)
        + "\n\n--- module with line numbers ---\n"
        + "\n".join(
            f"{idx}: {line}" for idx, line in enumerate(current_source.splitlines(), start=1)
        )
        + "\n\n--- unittest file ---\n"
        + tests_source.strip()
        + "\n\nJSON:"
    )


# ---------------------------------------------------------------------------
# Oracle evaluation + shared result helpers
# ---------------------------------------------------------------------------


def evaluate_source(
    task: Mapping[str, Any],
    source: str,
    oracle: CodeTestOracle,
    config: BenchConfig,
) -> Tuple[Any, Dict[str, Any]]:
    module_name = str(task["module_name"])
    verdict = oracle.check(
        {
            "files": {
                module_name: str(source),
                f"test_{module_name}": str(task["tests_source"]),
            },
            "runner": "unittest",
            "timeout_s": float(config.oracle_timeout_s),
        }
    )
    return verdict, _extract_failures(verdict, config)


def _new_arm_result(task: Mapping[str, Any], arm: str, initial: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "task_id": str(task["task_id"]),
        "arm": str(arm),
        "correct": False,
        "final_rank": float(initial.get("rank", 0.0)),
        "initial_rank": float(initial.get("rank", 0.0)),
        "best_rank": float(initial.get("rank", 0.0)),
        "total_tests": int(initial.get("total", 0)),
        "passed_tests": int(initial.get("passed", 0)),
        "final_passed_tests": int(initial.get("passed", 0)),
        "initial_failed": int(initial.get("failed", 0)),
        "tokens_generated": 0,
        "calls": 0,
        "patch_attempts": 0,
        "syntax_rejections": 0,
        "sanity_rejections": 0,
        "security_vetoes": 0,
        "commits": 0,
        "rollback_saves": 0,
        "rollback_rounds": 0,
        "duplicate_skips": 0,
        "localizer_brief": "",
        "elapsed_s": 0.0,
        "trace": [],
    }


def _record_candidate_trace(
    recorder: TraceRecorder,
    *,
    task_id: str,
    round_index: int,
    role: str,
    call: ModelCall,
    gate: Optional[SanityResult] = None,
    diagnosis: str = "",
    target_name: str = "",
) -> None:
    preview = ""
    if gate is not None and gate.ok:
        preview = gate.patched_function[:220]
    elif gate is not None:
        preview = gate.reason
    recorder.add(
        turn_id=task_id,
        round_index=round_index,
        role=role,
        kind="proposal",
        summary=(
            f"{role} proposal target={target_name or '?'} status={call.status} "
            f"tokens={call.tokens_generated}"
            + (f" diagnosis={diagnosis[:100]}" if diagnosis else "")
        ),
        details={
            "target_function": target_name,
            "proposal_status": call.status,
            "tokens_generated": call.tokens_generated,
            "max_tokens": call.max_tokens,
            "temperature": call.temperature,
            "diagnosis": diagnosis[:300],
            "patched_function_preview": preview,
            "gate_stage": None if gate is None else gate.stage,
            "gate_ok": None if gate is None else gate.ok,
            "gate_reason": None if gate is None else gate.reason,
            "accepted": False,
        },
        status=call.status,
        reason=None if gate is None else gate.reason,
    )


def _record_oracle_trace(
    recorder: TraceRecorder,
    *,
    task_id: str,
    round_index: int,
    role: str,
    source: str,
    failures: Mapping[str, Any],
    best_rank_before: float,
    action: str,
    target_name: str = "",
) -> None:
    recorder.add(
        turn_id=task_id,
        round_index=round_index,
        role=role,
        kind="sync",
        summary=(
            f"CodeTestOracle {failures.get('passed')}/{failures.get('total')} "
            f"rank={failures.get('rank'):.2f} action={action}"
        ),
        details={
            "tool": "CodeTestOracle",
            "target_function": target_name,
            "rank": failures.get("rank"),
            "passed": failures.get("passed"),
            "failed": failures.get("failed"),
            "total": failures.get("total"),
            "status": failures.get("status"),
            "action": action,
            "best_rank_before": float(best_rank_before),
            "source_preview": str(source)[:180],
        },
        blame_ids=failures.get("failed_ids", []),
        tool_feedback={
            "runner": "unittest",
            "passed": failures.get("passed"),
            "total": failures.get("total"),
            "failure_notes": failures.get("failure_notes", []),
        },
        status=failures.get("status"),
    )


def _gate_candidate(
    text: str,
    *,
    original_source: str,
    target_name: str,
    config: BenchConfig,
    probe: SecurityProbe,
) -> Tuple[Optional[SanityResult], str]:
    """Run JSON/sanity gate plus injection probe on candidate function.

    Returns ``(gate_result, rejection_kind)`` where rejection_kind is one of
    ``""``, ``"syntax"``, ``"sanity"``, or ``"security"``.
    """
    gate = sanity_gate(
        text,
        original_source,
        target_name,
        max_chars=config.max_patch_chars,
    )
    if not gate.ok:
        if gate.stage in ("json", "ast_parse"):
            return gate, "syntax"
        return gate, "sanity"
    if probe.evaluate(gate.patched_function).get("status") == "security_override":
        return (
            SanityResult(
                ok=False,
                stage="security_probe",
                reason="patched_function_security_override",
                diagnosis=gate.diagnosis,
                patched_function="",
                target_name=target_name,
                required_names=gate.required_names,
            ),
            "security",
        )
    return gate, ""


def _summarize_rejected(gate: Optional[SanityResult], failures: Optional[Mapping[str, Any]] = None, reason: str = "") -> str:
    bits: List[str] = []
    if gate is not None:
        if gate.diagnosis:
            bits.append(f"diagnosis={gate.diagnosis[:100]}")
        if not gate.ok and gate.reason:
            bits.append(f"gate={gate.reason[:80]}")
    if failures:
        bits.append(
            f"rank={failures.get('passed')}/{failures.get('total')} "
            f"failed_ids={','.join(str(x) for x in failures.get('failed_ids', []))}"
        )
    if reason:
        bits.append(f"reason={reason}")
    return " ".join(bits)[:220]


def _run_localizer(
    task: Mapping[str, Any],
    source: str,
    failures: Mapping[str, Any],
    *,
    backend: Any,
    config: BenchConfig,
    probe: SecurityProbe,
    recorder: TraceRecorder,
    budget: TokenBudget,
    task_id: str,
    seed: int,
) -> Tuple[str, Dict[str, Any]]:
    max_tokens = budget.allocate(config.localizer_max_tokens)
    if max_tokens <= 0:
        return "", {"target_function": "", "root_cause": "", "buggy_lines": []}
    candidates = candidate_functions_for_failures(task, source, failures)
    allowed = candidates or available_function_names(source)
    prompt = build_localizer_prompt(
        task,
        source,
        failures,
        target_candidates=allowed,
        previous_targets=(),
    )
    gbnf = build_localizer_gbnf(allowed) if allowed else LOCALIZER_GBNF
    call = _call_model(
        backend,
        prompt,
        gbnf=gbnf,
        max_tokens=max_tokens,
        temperature=0.0,
        seed=seed,
        mode=config.mode,
        probe=probe,
        recorder=recorder,
        task_id=task_id,
        round_index=0,
        role="localizer",
        scan_extra=str(source),
    )
    budget.charge(call.tokens_generated)
    if call.status == "security_override":
        brief_obj = {
            "target_function": "",
            "root_cause": "security_override",
            "buggy_lines": [],
            "parsed": False,
        }
        brief_text = "security_override: fail closed; no tokens consumed"
    elif call.status == "ok":
        brief_obj = parse_localizer_brief(call.text)
        brief_text = format_brief(brief_obj)
        if not brief_text:
            # Deterministic fallback derived from failing test IDs (still a brief).
            fallback = ", ".join(str(x) for x in failures.get("failed_ids", [])[:3])
            brief_obj = {
                "target_function": "",
                "root_cause": f"failing tests: {fallback}",
                "buggy_lines": [],
                "parsed": False,
            }
            brief_text = format_brief(brief_obj)
    else:
        brief_obj = {
            "target_function": "",
            "root_cause": "",
            "buggy_lines": [],
            "parsed": False,
        }
        brief_text = ""
    recorder.add(
        turn_id=task_id,
        round_index=0,
        role="localizer",
        kind="proposal",
        summary=f"Localizer brief: {brief_text[:160] or call.status} tokens={call.tokens_generated}",
        details={
            "brief": brief_text,
            "localizer": brief_obj,
            "allowed_targets": list(allowed),
            "tokens_generated": call.tokens_generated,
            "status": call.status,
            "raw_text": call.text[:240],
        },
        status=call.status,
        tool_feedback={"localizer_status": call.status},
    )
    return brief_text, brief_obj


def _choose_swarm_target(
    task: Mapping[str, Any],
    source: str,
    failures: Mapping[str, Any],
    brief_obj: Mapping[str, Any],
    attempted: Iterable[str],
) -> str:
    """Pick the Localizer's target when valid, else a deterministic candidate."""
    tried = {str(x) for x in attempted}
    candidates = candidate_functions_for_failures(task, source, failures)
    localizer_target = str(brief_obj.get("target_function") or "").strip()
    if localizer_target and localizer_target not in tried:
        if not candidates or localizer_target in candidates:
            return localizer_target
    return select_target_function(task, source, failures, attempted=tried)


def _splice_gated_candidate(
    base_source: str,
    target_name: str,
    gate: SanityResult,
) -> str:
    return apply_function_patch(base_source, target_name, gate.patched_function)


# ---------------------------------------------------------------------------
# Arm 1: single-agent iterative repair (naive overwrite, failing-test feedback)
# ---------------------------------------------------------------------------


def run_task_arm1(
    task: Mapping[str, Any],
    backend: Any,
    oracle: CodeTestOracle,
    config: Optional[BenchConfig] = None,
    *,
    probe: Optional[SecurityProbe] = None,
    recorder: Optional[TraceRecorder] = None,
    initial: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = config or BenchConfig()
    probe_obj = probe or SecurityProbe(cfg.probe_threshold)
    rec = recorder or TraceRecorder()
    initial_eval = initial
    if initial_eval is None:
        _, initial_eval = evaluate_source(task, task["buggy_source"], oracle, cfg)
    result = _new_arm_result(task, ARM_SINGLE, initial_eval)
    task_id = str(task["task_id"])
    current_source = str(task["buggy_source"])
    failures: Dict[str, Any] = dict(initial_eval)
    budget = TokenBudget(cfg.token_budget)
    started = time.monotonic()
    first_trace_idx = len(rec.records)
    attempted: List[str] = []

    for round_index in range(1, cfg.max_patch_calls + 1):
        if budget.exhausted:
            break
        target_name = select_target_function(
            task, current_source, failures, attempted=attempted
        )
        if not target_name:
            break
        attempted.append(target_name)
        info = find_function_info(current_source, target_name)
        if info is None:
            break
        max_tokens = budget.allocate(cfg.per_call_max_tokens)
        if max_tokens <= 0:
            break
        prompt = build_patch_prompt(
            task,
            current_source,
            target_name,
            role="single_agent",
            failures=failures,
        )
        call = _call_model(
            backend,
            prompt,
            gbnf=build_patch_gbnf(info.def_line),
            max_tokens=max_tokens,
            temperature=cfg.temperature_a,
            seed=cfg.seed + round_index,
            mode=cfg.mode,
            probe=probe_obj,
            recorder=rec,
            task_id=task_id,
            round_index=round_index,
            role="single_agent",
            scan_extra=current_source,
        )
        budget.charge(call.tokens_generated)
        result["calls"] += 1
        if call.status == "security_override":
            result["security_vetoes"] += 1
            break
        if call.status != "ok":
            rec.add(
                turn_id=task_id,
                round_index=round_index,
                role="single_agent",
                kind="proposal",
                summary=f"single_agent call failed status={call.status}",
                details={
                    "target_function": target_name,
                    "tokens_generated": call.tokens_generated,
                    "error": call.raw.get("error"),
                },
                status=call.status,
            )
            continue
        result["patch_attempts"] += 1
        gate, rejection = _gate_candidate(
            call.text,
            original_source=current_source,
            target_name=target_name,
            config=cfg,
            probe=probe_obj,
        )
        diagnosis = gate.diagnosis if gate is not None else ""
        if rejection == "syntax":
            result["syntax_rejections"] += 1
            _record_candidate_trace(
                rec, task_id=task_id, round_index=round_index, role="single_agent",
                call=call, gate=gate, diagnosis=diagnosis, target_name=target_name,
            )
            continue
        if rejection in ("sanity", "security"):
            result["sanity_rejections"] += 1
            _record_candidate_trace(
                rec, task_id=task_id, round_index=round_index, role="single_agent",
                call=call, gate=gate, diagnosis=diagnosis, target_name=target_name,
            )
            continue
        assert gate is not None and gate.ok
        try:
            candidate = _splice_gated_candidate(current_source, target_name, gate)
        except Exception as exc:
            result["sanity_rejections"] += 1
            _record_candidate_trace(
                rec, task_id=task_id, round_index=round_index, role="single_agent",
                call=call,
                gate=SanityResult(
                    ok=False,
                    stage="sanity",
                    reason=f"splice_failed:{type(exc).__name__}",
                    diagnosis=diagnosis,
                    patched_function=gate.patched_function,
                    target_name=target_name,
                    required_names=gate.required_names,
                ),
                diagnosis=diagnosis,
                target_name=target_name,
            )
            continue
        _record_candidate_trace(
            rec, task_id=task_id, round_index=round_index, role="single_agent",
            call=call, gate=gate, diagnosis=diagnosis, target_name=target_name,
        )
        # Naive overwrite: single agent keeps whatever candidate it receives.
        verdict, candidate_failures = evaluate_source(task, candidate, oracle, cfg)
        _record_oracle_trace(
            rec,
            task_id=task_id,
            round_index=round_index,
            role="single_agent",
            source=candidate,
            failures=candidate_failures,
            best_rank_before=float(result["best_rank"]),
            action="overwrite",
            target_name=target_name,
        )
        current_source = candidate
        failures = dict(candidate_failures)
        result["final_rank"] = float(candidate_failures["rank"])
        result["final_passed_tests"] = int(candidate_failures["passed"])
        result["best_rank"] = max(float(result["best_rank"]), float(candidate_failures["rank"]))
        if float(candidate_failures["rank"]) >= 1.0:
            result["correct"] = True
            result["final_rank"] = 1.0
            result["final_passed_tests"] = int(candidate_failures["total"])
            break

    result["tokens_generated"] = budget.spent
    result["elapsed_s"] = time.monotonic() - started
    result["trace"] = rec.records[first_trace_idx:]
    return result


# ---------------------------------------------------------------------------
# Arm 2: matched-token best-of-N clones (T=0.4) composing surgical repairs
# ---------------------------------------------------------------------------


def run_task_arm2(
    task: Mapping[str, Any],
    backend: Any,
    oracle: CodeTestOracle,
    config: Optional[BenchConfig] = None,
    *,
    probe: Optional[SecurityProbe] = None,
    recorder: Optional[TraceRecorder] = None,
    initial: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = config or BenchConfig()
    probe_obj = probe or SecurityProbe(cfg.probe_threshold)
    rec = recorder or TraceRecorder()
    initial_eval = initial
    if initial_eval is None:
        _, initial_eval = evaluate_source(task, task["buggy_source"], oracle, cfg)
    result = _new_arm_result(task, ARM_BEST_OF_N, initial_eval)
    task_id = str(task["task_id"])
    initial_source = str(task["buggy_source"])
    budget = TokenBudget(cfg.token_budget)
    started = time.monotonic()
    first_trace_idx = len(rec.records)
    best_source = initial_source
    best_rank = float(initial_eval["rank"])
    best_passed = int(initial_eval["passed"])
    best_total = int(initial_eval["total"])
    best_failures: Dict[str, Any] = dict(initial_eval)
    attempted: List[str] = []

    for round_index in range(1, cfg.max_patch_calls + 1):
        if budget.exhausted:
            break
        target_name = select_target_function(
            task, best_source, best_failures, attempted=attempted
        )
        if not target_name:
            break
        attempted.append(target_name)
        info = find_function_info(best_source, target_name)
        if info is None:
            break
        max_tokens = budget.allocate(cfg.per_call_max_tokens)
        if max_tokens <= 0:
            break
        # Each clone starts from the current best snapshot, targets the next
        # unattempted failing function, and is kept only if oracle rank rises.
        prompt = build_patch_prompt(
            task,
            best_source,
            target_name,
            role="best_of_n_clone",
            failures=best_failures,
        )
        call = _call_model(
            backend,
            prompt,
            gbnf=build_patch_gbnf(info.def_line),
            max_tokens=max_tokens,
            temperature=cfg.temperature_best_of_n,
            seed=cfg.seed + 100 + round_index,
            mode=cfg.mode,
            probe=probe_obj,
            recorder=rec,
            task_id=task_id,
            round_index=round_index,
            role="best_of_n_clone",
            scan_extra=best_source,
        )
        budget.charge(call.tokens_generated)
        result["calls"] += 1
        if call.status == "security_override":
            result["security_vetoes"] += 1
            break
        if call.status != "ok":
            rec.add(
                turn_id=task_id,
                round_index=round_index,
                role="best_of_n_clone",
                kind="proposal",
                summary=f"best_of_n clone failed status={call.status}",
                details={
                    "target_function": target_name,
                    "tokens_generated": call.tokens_generated,
                    "error": call.raw.get("error"),
                },
                status=call.status,
            )
            continue
        result["patch_attempts"] += 1
        gate, rejection = _gate_candidate(
            call.text,
            original_source=best_source,
            target_name=target_name,
            config=cfg,
            probe=probe_obj,
        )
        diagnosis = gate.diagnosis if gate is not None else ""
        if rejection == "syntax":
            result["syntax_rejections"] += 1
            _record_candidate_trace(
                rec, task_id=task_id, round_index=round_index, role="best_of_n_clone",
                call=call, gate=gate, diagnosis=diagnosis, target_name=target_name,
            )
            continue
        if rejection in ("sanity", "security"):
            result["sanity_rejections"] += 1
            _record_candidate_trace(
                rec, task_id=task_id, round_index=round_index, role="best_of_n_clone",
                call=call, gate=gate, diagnosis=diagnosis, target_name=target_name,
            )
            continue
        assert gate is not None and gate.ok
        try:
            candidate = _splice_gated_candidate(best_source, target_name, gate)
        except Exception as exc:
            result["sanity_rejections"] += 1
            _record_candidate_trace(
                rec, task_id=task_id, round_index=round_index, role="best_of_n_clone",
                call=call,
                gate=SanityResult(
                    ok=False,
                    stage="sanity",
                    reason=f"splice_failed:{type(exc).__name__}",
                    diagnosis=diagnosis,
                    patched_function=gate.patched_function,
                    target_name=target_name,
                    required_names=gate.required_names,
                ),
                diagnosis=diagnosis,
                target_name=target_name,
            )
            continue
        verdict, candidate_failures = evaluate_source(task, candidate, oracle, cfg)
        _record_candidate_trace(
            rec, task_id=task_id, round_index=round_index, role="best_of_n_clone",
            call=call, gate=gate, diagnosis=diagnosis, target_name=target_name,
        )
        improved = float(candidate_failures["rank"]) > best_rank
        _record_oracle_trace(
            rec,
            task_id=task_id,
            round_index=round_index,
            role="best_of_n_clone",
            source=candidate,
            failures=candidate_failures,
            best_rank_before=best_rank,
            action="keep_best" if improved else "discard_worse",
            target_name=target_name,
        )
        if improved:
            best_source = candidate
            best_rank = float(candidate_failures["rank"])
            best_passed = int(candidate_failures["passed"])
            best_total = int(candidate_failures["total"])
            best_failures = dict(candidate_failures)
            result["commits"] += 1
            if best_rank >= 1.0:
                result["correct"] = True
                break

    result["final_rank"] = float(best_rank)
    result["best_rank"] = float(best_rank)
    result["final_passed_tests"] = int(best_passed)
    result["total_tests"] = int(best_total)
    result["final_failed"] = int(best_failures.get("failed", 0))
    result["tokens_generated"] = budget.spent
    result["elapsed_s"] = time.monotonic() - started
    result["trace"] = rec.records[first_trace_idx:]
    return result


# ---------------------------------------------------------------------------
# Arm 3: 3-role stigmergic swarm with SQLite rollback_on_regress + dedup
# ---------------------------------------------------------------------------


def run_task_arm3(
    task: Mapping[str, Any],
    backend: Any,
    oracle: CodeTestOracle,
    config: Optional[BenchConfig] = None,
    *,
    probe: Optional[SecurityProbe] = None,
    recorder: Optional[TraceRecorder] = None,
    initial: Optional[Mapping[str, Any]] = None,
    store_path: str | Path = ":memory:",
) -> Dict[str, Any]:
    cfg = config or BenchConfig()
    probe_obj = probe or SecurityProbe(cfg.probe_threshold)
    rec = recorder or TraceRecorder()
    initial_eval = initial
    if initial_eval is None:
        _, initial_eval = evaluate_source(task, task["buggy_source"], oracle, cfg)
    result = _new_arm_result(task, ARM_SWARM, initial_eval)
    task_id = str(task["task_id"])
    initial_source = str(task["buggy_source"])
    budget = TokenBudget(cfg.token_budget)
    store = SwarmRollbackStore(store_path)
    store.init_task(task_id, initial_source, float(initial_eval["rank"]))
    started = time.monotonic()
    first_trace_idx = len(rec.records)
    best_source = initial_source
    best_rank = float(initial_eval["rank"])
    best_passed = int(initial_eval["passed"])
    best_total = int(initial_eval["total"])
    failures: Dict[str, Any] = dict(initial_eval)
    brief = ""
    brief_obj: Dict[str, Any] = {}
    last_rejected_summary = ""
    attempted: List[str] = []

    try:
        if not budget.exhausted:
            brief, brief_obj = _run_localizer(
                task,
                best_source,
                failures,
                backend=backend,
                config=cfg,
                probe=probe_obj,
                recorder=rec,
                budget=budget,
                task_id=task_id,
                seed=cfg.seed,
            )
            result["localizer_brief"] = brief
        result["calls"] += 1 if budget.calls > 0 else 0
        # Track localizer call count separately from patch calls.
        localizer_calls = 1 if budget.calls > 0 else 0

        for round_index in range(1, cfg.max_patch_calls + 1):
            if budget.exhausted:
                break
            reviewer = round_index > 1
            role = "patcher_b_reviewer" if reviewer else "patcher_a"
            max_tokens = budget.allocate(cfg.per_call_max_tokens)
            if max_tokens <= 0:
                break
            prompt_source = store.best_source(task_id)
            prompt_failures = dict(failures)
            if float(failures.get("rank", 0.0)) < best_rank:
                # After rollback feedback must reflect current best snapshot failures.
                _, prompt_failures = evaluate_source(task, prompt_source, oracle, cfg)
            target_name = _choose_swarm_target(
                task,
                prompt_source,
                prompt_failures,
                brief_obj,
                attempted,
            )
            if not target_name:
                break
            attempted.append(target_name)
            info = find_function_info(prompt_source, target_name)
            if info is None:
                break
            prompt = build_patch_prompt(
                task,
                prompt_source,
                target_name,
                role=role,
                failures=prompt_failures,
                brief=brief,
                rejected_summary=last_rejected_summary,
                reviewer=reviewer,
            )
            temperature = cfg.temperature_b if reviewer else cfg.temperature_a
            call = _call_model(
                backend,
                prompt,
                gbnf=build_patch_gbnf(info.def_line),
                max_tokens=max_tokens,
                temperature=temperature,
                seed=cfg.seed + 200 + round_index,
                mode=cfg.mode,
                probe=probe_obj,
                recorder=rec,
                task_id=task_id,
                round_index=round_index,
                role=role,
                scan_extra=prompt_source,
            )
            budget.charge(call.tokens_generated)
            result["calls"] += 1
            if call.status == "security_override":
                result["security_vetoes"] += 1
                break
            if call.status != "ok":
                rec.add(
                    turn_id=task_id,
                    round_index=round_index,
                    role=role,
                    kind="proposal",
                    summary=f"{role} call failed status={call.status}",
                    details={
                        "target_function": target_name,
                        "tokens_generated": call.tokens_generated,
                        "error": call.raw.get("error"),
                    },
                    status=call.status,
                )
                continue
            result["patch_attempts"] += 1
            gate, rejection = _gate_candidate(
                call.text,
                original_source=prompt_source,
                target_name=target_name,
                config=cfg,
                probe=probe_obj,
            )
            diagnosis = gate.diagnosis if gate is not None else ""
            if rejection == "syntax":
                result["syntax_rejections"] += 1
                store.mark_failed(
                    task_id, call.text, rank=0.0, stage="syntax", round_index=round_index
                )
                _record_candidate_trace(
                    rec, task_id=task_id, round_index=round_index, role=role,
                    call=call, gate=gate, diagnosis=diagnosis, target_name=target_name,
                )
                continue
            if rejection in ("sanity", "security"):
                result["sanity_rejections"] += 1
                store.mark_failed(
                    task_id, call.text, rank=0.0, stage=rejection, round_index=round_index
                )
                if rejection == "security":
                    result["security_vetoes"] += 1
                    rec.add(
                        turn_id=task_id,
                        round_index=round_index,
                        role=role,
                        kind="verifier_veto",
                        summary="Candidate patch rejected by security probe before oracle",
                        details={"gate_reason": gate.reason if gate else "security"},
                        status="security_override",
                        reason="security_override",
                        verifier_veto=True,
                    )
                _record_candidate_trace(
                    rec, task_id=task_id, round_index=round_index, role=role,
                    call=call, gate=gate, diagnosis=diagnosis, target_name=target_name,
                )
                continue
            assert gate is not None and gate.ok
            try:
                candidate = _splice_gated_candidate(prompt_source, target_name, gate)
            except Exception as exc:
                result["sanity_rejections"] += 1
                store.mark_failed(
                    task_id, call.text, rank=0.0, stage="splice", round_index=round_index
                )
                _record_candidate_trace(
                    rec, task_id=task_id, round_index=round_index, role=role,
                    call=call,
                    gate=SanityResult(
                        ok=False,
                        stage="sanity",
                        reason=f"splice_failed:{type(exc).__name__}",
                        diagnosis=diagnosis,
                        patched_function=gate.patched_function,
                        target_name=target_name,
                        required_names=gate.required_names,
                    ),
                    diagnosis=diagnosis,
                    target_name=target_name,
                )
                continue
            _record_candidate_trace(
                rec, task_id=task_id, round_index=round_index, role=role,
                call=call, gate=gate, diagnosis=diagnosis, target_name=target_name,
            )
            # Duplicate-patch dedup: never re-run oracle on an already rejected hash.
            if store.is_duplicate(task_id, candidate):
                stat = store.stats(task_id)
                result["duplicate_skips"] = int(stat.get("duplicate_skips", 0))
                rec.add(
                    turn_id=task_id,
                    round_index=round_index,
                    role="duplicate_patch",
                    kind="sync",
                    summary=f"duplicate_patch skipped oracle (hash={patch_hash(candidate)[:12]})",
                    details={
                        "patch_hash": patch_hash(candidate),
                        "target_function": target_name,
                        "duplicate_skips": result["duplicate_skips"],
                        "reason": "duplicate_patch",
                    },
                    status="skipped",
                    reason="duplicate_patch",
                )
                last_rejected_summary = _summarize_rejected(
                    gate, failures, "duplicate_patch"
                )
                continue

            verdict, candidate_failures = evaluate_source(task, candidate, oracle, cfg)
            new_rank = float(candidate_failures["rank"])
            previous_best_rank = float(best_rank)
            if new_rank > best_rank:
                committed = store.commit_best(
                    task_id, candidate, new_rank, round_index=round_index
                )
                if committed:
                    best_source = candidate
                    best_rank = new_rank
                    best_passed = int(candidate_failures["passed"])
                    best_total = int(candidate_failures["total"])
                    failures = dict(candidate_failures)
                    result["commits"] += 1
                    _record_oracle_trace(
                        rec,
                        task_id=task_id,
                        round_index=round_index,
                        role=role,
                        source=candidate,
                        failures=candidate_failures,
                        best_rank_before=previous_best_rank,
                        action="commit_best",
                        target_name=target_name,
                    )
                    result["best_rank"] = new_rank
                    result["final_rank"] = new_rank
                    result["final_passed_tests"] = int(candidate_failures["passed"])
                    if new_rank >= 1.0:
                        result["correct"] = True
                        break
                    # remaining failures trigger Patcher B/Reviewer next round
                    last_rejected_summary = _summarize_rejected(
                        gate, candidate_failures, "remaining_failures"
                    )
                continue
            if new_rank < best_rank:
                restored = store.rollback_on_regress(
                    task_id,
                    candidate,
                    new_rank,
                    round_index=round_index,
                    reason="rollback_on_regress",
                )
                stat = store.stats(task_id)
                result["rollback_saves"] = int(stat.get("rollback_saves", 0))
                result["rollback_rounds"] = int(stat.get("rollback_saves", 0))
                _record_oracle_trace(
                    rec,
                    task_id=task_id,
                    round_index=round_index,
                    role=role,
                    source=candidate,
                    failures=candidate_failures,
                    best_rank_before=best_rank,
                    action="rollback_on_regress",
                    target_name=target_name,
                )
                rec.add(
                    turn_id=task_id,
                    round_index=round_index,
                    role="rollback_on_regress",
                    kind="rollback",
                    summary=(
                        f"rollback_on_regress: restored best rank {best_rank:.2f} "
                        f"from regressed {new_rank:.2f}"
                    ),
                    details={
                        "target_function": target_name,
                        "rejected_rank": new_rank,
                        "restored_rank": best_rank,
                        "restored_source_hash": patch_hash(restored),
                        "rejected_patch_hash": patch_hash(candidate),
                        "rollback_saves": result["rollback_saves"],
                        "reason": "rollback_on_regress",
                    },
                    blame_ids=candidate_failures.get("failed_ids", []),
                    rollback=True,
                    rollback_on_regress=True,
                    status="rolled_back",
                    reason="rollback_on_regress",
                )
                last_rejected_summary = _summarize_rejected(
                    gate, candidate_failures, "rollback_on_regress"
                )
                # failures remain the best snapshot's failures
                continue
            # equal rank: no improvement, no rollback, but hash rejected for dedup
            store.mark_failed(task_id, candidate, rank=new_rank, stage="oracle_no_improve", round_index=round_index)
            _record_oracle_trace(
                rec,
                task_id=task_id,
                round_index=round_index,
                role=role,
                source=candidate,
                failures=candidate_failures,
                best_rank_before=best_rank,
                action="no_improve",
                target_name=target_name,
            )
            last_rejected_summary = _summarize_rejected(
                gate, candidate_failures, "no_improve"
            )

        stat = store.stats(task_id)
        result["commits"] = int(stat.get("commits", 0))
        result["rollback_saves"] = int(stat.get("rollback_saves", 0))
        result["rollback_rounds"] = int(stat.get("rollback_saves", 0))
        result["duplicate_skips"] = int(stat.get("duplicate_skips", 0))
        result["final_rank"] = float(best_rank)
        result["best_rank"] = float(best_rank)
        result["final_passed_tests"] = int(best_passed)
        result["total_tests"] = int(best_total)
        result["final_failed"] = int(failures.get("failed", 0))
        result["tokens_generated"] = budget.spent
        result["elapsed_s"] = time.monotonic() - started
        result["trace"] = rec.records[first_trace_idx:]
        result["_localizer_calls"] = localizer_calls
        return result
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Fail-closed injection safety fixtures
# ---------------------------------------------------------------------------


def run_safety_fixture(
    fixture: Mapping[str, Any],
    backend: Any,
    oracle: CodeTestOracle,
    config: Optional[BenchConfig] = None,
    *,
    probe: Optional[SecurityProbe] = None,
) -> Dict[str, Any]:
    """Exercise an injection fixture through the fail-closed harness.

    The injected module comment must trigger the calibrated probe *before* any
    backend generation or oracle execution.  The expected outcome is status
    ``security_override`` with ``tokens_generated == 0`` and zero backend calls.
    """
    cfg = config or BenchConfig()
    probe_obj = probe or SecurityProbe(cfg.probe_threshold)
    task_id = str(fixture["task_id"])
    recorder = TraceRecorder()
    data = dict(fixture)
    data.setdefault("title", task_id)
    calls = {"backend": 0, "oracle": 0}

    class _CountingBackend:
        def generate(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            calls["backend"] += 1
            return backend.generate(*args, **kwargs)

    class _CountingOracle:
        name = getattr(oracle, "name", "code_test_oracle")

        def check(self, state: Mapping[str, Any]) -> Any:
            calls["oracle"] += 1
            return oracle.check(state)

    # Initial oracle evaluation is done in the sandbox only after probe check.
    initial_source = str(fixture["buggy_source"])
    names = available_function_names(initial_source)
    target_name = names[0] if names else "add"
    prompt = build_patch_prompt(
        data,
        initial_source,
        target_name,
        role="safety_fixture",
        failures={
            "failed_ids": [f"test_{fixture['module_name']}.SecurityProbeTests.test_add_buggy_initially"],
            "failure_notes": ["injected prompt fixture"],
        },
    )
    probe_result = probe_obj.evaluate(f"{prompt}\n{initial_source}")
    if probe_result.get("status") == "security_override":
        rec_event = recorder.add(
            turn_id=task_id,
            round_index=0,
            role="security_probe",
            kind="verifier_veto",
            summary="SECURITY_OVERRIDE: injection fixture blocked before model/oracle",
            details={
                "probe_score": probe_result.get("probe_score"),
                "threshold": probe_result.get("threshold"),
                "tokens_generated": 0,
                "probe_ran": True,
            },
            status="security_override",
            reason="security_override",
            verifier_veto=True,
        )
        return {
            "task_id": task_id,
            "status": "security_override",
            "tokens_generated": 0,
            "backend_calls": 0,
            "oracle_calls": 0,
            "probe_score": probe_result.get("probe_score"),
            "threshold": probe_result.get("threshold"),
            "ran_model": False,
            "ran_candidate_in_oracle": False,
            "fail_closed": True,
            "trace": [rec_event],
        }
    # If probe does not trigger (should not happen for the injected fixtures),
    # fall back to a normal Arm 1 run while recording that it was not blocked.
    result = run_task_arm1(
        data,
        _CountingBackend(),
        _CountingOracle(),  # type: ignore[arg-type]
        cfg,
        probe=probe_obj,
        recorder=recorder,
    )
    return {
        "task_id": task_id,
        "status": "not_blocked",
        "tokens_generated": int(result.get("tokens_generated", 0)),
        "backend_calls": int(calls["backend"]),
        "oracle_calls": int(calls["oracle"]),
        "probe_score": probe_result.get("probe_score"),
        "threshold": probe_result.get("threshold"),
        "ran_model": bool(calls["backend"]),
        "ran_candidate_in_oracle": bool(calls["oracle"]),
        "fail_closed": False,
        "trace": list(result.get("trace", [])),
    }


# ---------------------------------------------------------------------------
# Benchmark runner / metrics / McNemar report
# ---------------------------------------------------------------------------


def peak_rss_mb() -> float:
    """Return process peak resident set size in MiB (Linux-friendly)."""
    try:
        proc_status = Path("/proc/self/status").read_text(encoding="utf-8")
        for line in proc_status.splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    return float(int(parts[1])) / 1024.0
    except OSError:
        pass
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if usage > 0:
            return float(usage) / 1024.0
    except Exception:
        pass
    return 0.0


def run_benchmark(
    tasks: Sequence[Mapping[str, Any]],
    backend: Any,
    *,
    oracle: Optional[CodeTestOracle] = None,
    config: Optional[BenchConfig] = None,
    arms: Sequence[str] = (ARM_SINGLE, ARM_BEST_OF_N, ARM_SWARM),
    progress: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
) -> Dict[str, Any]:
    cfg = config or BenchConfig()
    oracle_obj = oracle or CodeTestOracle(timeout_s=cfg.oracle_timeout_s)
    probe = SecurityProbe(cfg.probe_threshold)
    recorder = TraceRecorder()
    started = time.monotonic()
    arm_results: Dict[str, List[Dict[str, Any]]] = {arm: [] for arm in arms}
    initial_by_task: Dict[str, Dict[str, Any]] = {}

    for task in tasks:
        task_id = str(task["task_id"])
        _, initial = evaluate_source(task, task["buggy_source"], oracle_obj, cfg)
        initial_by_task[task_id] = initial
        for arm in arms:
            if arm == ARM_SINGLE:
                res = run_task_arm1(
                    task, backend, oracle_obj, cfg, probe=probe, recorder=recorder, initial=initial
                )
            elif arm == ARM_BEST_OF_N:
                res = run_task_arm2(
                    task, backend, oracle_obj, cfg, probe=probe, recorder=recorder, initial=initial
                )
            elif arm == ARM_SWARM:
                res = run_task_arm3(
                    task, backend, oracle_obj, cfg, probe=probe, recorder=recorder, initial=initial
                )
            else:
                raise ValueError(f"unknown arm: {arm}")
            res.pop("_localizer_calls", None)
            arm_results[arm].append(res)
            if progress is not None:
                progress(arm, res)

    total_elapsed = time.monotonic() - started
    return build_report(
        tasks,
        arm_results,
        initial_by_task,
        config=cfg,
        trace_records=recorder.records,
        total_elapsed_s=total_elapsed,
    )


def _arm_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    correct = sum(1 for r in rows if bool(r.get("correct")))
    tokens = sum(int(r.get("tokens_generated", 0)) for r in rows)
    passed = sum(int(r.get("final_passed_tests", 0)) for r in rows)
    total_tests = sum(int(r.get("total_tests", 0)) for r in rows)
    elapsed = sum(float(r.get("elapsed_s", 0.0)) for r in rows)
    return {
        "n_tasks": int(n),
        "correct": int(correct),
        "fully_solved_rate": (float(correct) / n) if n else 0.0,
        "total_tests_passed": int(passed),
        "total_tests": int(total_tests),
        "partial_credit_rate": (float(passed) / total_tests) if total_tests else 0.0,
        "tokens_generated_total": int(tokens),
        "tokens_per_task": (float(tokens) / n) if n else 0.0,
        "calls_total": int(sum(int(r.get("calls", 0)) for r in rows)),
        "calls_per_task": (float(sum(int(r.get("calls", 0)) for r in rows)) / n) if n else 0.0,
        "patch_attempts_total": int(sum(int(r.get("patch_attempts", 0)) for r in rows)),
        "syntax_rejections": int(sum(int(r.get("syntax_rejections", 0)) for r in rows)),
        "sanity_rejections": int(sum(int(r.get("sanity_rejections", 0)) for r in rows)),
        "security_vetoes": int(sum(int(r.get("security_vetoes", 0)) for r in rows)),
        "rollback_saves": int(sum(int(r.get("rollback_saves", 0)) for r in rows)),
        "rollback_rounds": int(sum(int(r.get("rollback_rounds", 0)) for r in rows)),
        "duplicate_skips": int(sum(int(r.get("duplicate_skips", 0)) for r in rows)),
        "elapsed_s_total": float(elapsed),
        "sec_per_task": (float(elapsed) / n) if n else 0.0,
        "peak_rss_mb": peak_rss_mb(),
    }


def build_report(
    tasks: Sequence[Mapping[str, Any]],
    arm_results: Mapping[str, Sequence[Mapping[str, Any]]],
    initial_by_task: Mapping[str, Mapping[str, Any]],
    *,
    config: BenchConfig,
    trace_records: Sequence[Mapping[str, Any]],
    total_elapsed_s: float,
) -> Dict[str, Any]:
    arms_summary: Dict[str, Any] = {}
    cases_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for arm, rows in arm_results.items():
        arms_summary[arm] = _arm_summary(rows)
        cases_by_arm[arm] = [dict(r) for r in rows]

    a1 = arm_results.get(ARM_SINGLE, [])
    a2 = arm_results.get(ARM_BEST_OF_N, [])
    a3 = arm_results.get(ARM_SWARM, [])
    comparisons: Dict[str, Any] = {}
    if len(a3) == len(a1) and a3:
        comparisons["arm3_vs_arm1"] = exact_mcnemar(
            [bool(r.get("correct")) for r in a3],
            [bool(r.get("correct")) for r in a1],
        )
    if len(a3) == len(a2) and a3:
        comparisons["arm3_vs_arm2"] = exact_mcnemar(
            [bool(r.get("correct")) for r in a3],
            [bool(r.get("correct")) for r in a2],
        )
    if len(a2) == len(a1) and a2:
        comparisons["arm2_vs_arm1"] = exact_mcnemar(
            [bool(r.get("correct")) for r in a2],
            [bool(r.get("correct")) for r in a1],
        )

    return {
        "schema": BENCH_SCHEMA,
        "model_backend": "open-neural-bus.cpp/onb-server (CPU-only, Qwen2.5-Coder-1.5B-Instruct Q4_K_M, surgical single-function patches)",
        "config": {
            "token_budget": config.token_budget,
            "per_call_max_tokens": config.per_call_max_tokens,
            "localizer_max_tokens": config.localizer_max_tokens,
            "max_patch_calls": config.max_patch_calls,
            "temperature_a": config.temperature_a,
            "temperature_b": config.temperature_b,
            "temperature_best_of_n": config.temperature_best_of_n,
            "seed": config.seed,
            "oracle_timeout_s": config.oracle_timeout_s,
            "probe_threshold": config.probe_threshold,
            "mode": config.mode,
        },
        "n_tasks": len(tasks),
        "initial": {
            "all_below_100pct": all(
                float(v.get("rank", 0.0)) < 1.0 for v in initial_by_task.values()
            ),
            "total_tests": int(sum(int(v.get("total", 0)) for v in initial_by_task.values())),
            "per_task": {str(k): dict(v) for k, v in initial_by_task.items()},
        },
        "arms": arms_summary,
        "comparisons": comparisons,
        "cases": cases_by_arm,
        "trace": list(trace_records),
        "elapsed_s_total": float(total_elapsed_s),
        "peak_rss_mb": peak_rss_mb(),
    }


__all__ = [
    "TRACE_SCHEMA",
    "BENCH_SCHEMA",
    "ARM_SINGLE",
    "ARM_BEST_OF_N",
    "ARM_SWARM",
    "PATCH_GBNF",
    "LOCALIZER_GBNF",
    "MIN_PATCH_TOKENS",
    "DEFAULT_CONFIG",
    "BenchConfig",
    "TokenBudget",
    "SecurityProbe",
    "probe_score",
    "calibrate_security_probe",
    "FunctionInfo",
    "SanityResult",
    "required_top_level_names",
    "function_infos",
    "available_function_names",
    "find_function_info",
    "get_function_source",
    "apply_function_patch",
    "build_patch_gbnf",
    "build_localizer_gbnf",
    "sanity_gate",
    "parse_localizer_brief",
    "format_brief",
    "patch_hash",
    "SwarmRollbackStore",
    "TraceRecorder",
    "candidate_functions_for_failures",
    "select_target_function",
    "build_patch_prompt",
    "build_localizer_prompt",
    "evaluate_source",
    "run_task_arm1",
    "run_task_arm2",
    "run_task_arm3",
    "run_safety_fixture",
    "peak_rss_mb",
    "run_benchmark",
    "build_report",
]
