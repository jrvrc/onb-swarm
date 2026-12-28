"""Read-only SQLite execution oracle for Text-to-SQL swarms.

Implements the :class:`onb_swarm.oracle.Oracle` protocol over a strict
read-only firewall:

* :func:`sanity_gate` allows only a single read-only ``SELECT`` / ``WITH``
  statement (comments/literals are skipped while scanning, destructive
  keywords and multiple statements are rejected before execution);
* candidate SQL executes against an isolated ``:memory:`` SQLite connection
  built from trusted ``sql_context`` DDL + seed rows, with a read-only
  authorizer and a hard progress-handler VM-step cap (``<= 500_000``);
* deterministic ranks never inspect gold SQL:
  ``0.0`` syntax/safety, ``0.25`` runtime/missing identifier or timeout,
  ``0.60`` empty result, ``1.00`` execution-ok (non-empty result).

Post-hoc evaluation (:meth:`SqlOracle.offline_evaluate`) compares predicted vs
gold query outputs for Execution Accuracy (EX), with float tolerance and
correct ordered (``ORDER BY``) vs unordered row-multiset semantics.
"""

from __future__ import annotations

import math
import re
import sqlite3
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .oracle import Verdict

SQL_ORACLE_SCHEMA = "onb.sql_oracle.v1"
SQL_EX_SCHEMA = "onb.sql_ex.v1"

STATUS_EXEC_OK = "exec_ok"
STATUS_EMPTY_RESULT = "empty_result"
STATUS_RUNTIME_ERROR = "runtime_error"
STATUS_SYNTAX_ERROR = "syntax_error"
STATUS_UNSAFE_SQL = "unsafe_sql"
STATUS_TIMEOUT = "timeout"

RANK_SYNTAX = 0.0
RANK_RUNTIME = 0.25
RANK_EMPTY = 0.60
RANK_EXEC_OK = 1.00
HARD_MAX_STEPS = 500_000

_FORBIDDEN_KEYWORDS = frozenset(
    {
        "ALTER",
        "ANALYZE",
        "ATTACH",
        "BEGIN",
        "COMMIT",
        "CREATE",
        "DELETE",
        "DETACH",
        "DROP",
        "EXEC",
        "EXECUTE",
        "GRANT",
        "INSERT",
        "INTO",
        "LOAD_EXTENSION",
        "MERGE",
        "PRAGMA",
        "REINDEX",
        "RELEASE",
        "REPLACE",
        "REVOKE",
        "ROLLBACK",
        "SAVEPOINT",
        "TRUNCATE",
        "UPDATE",
        "UPSERT",
        "VACUUM",
    }
)

# sqlite3 authorizer action codes (kept explicit for portability across builds).
_SQLITE_OK = int(getattr(sqlite3, "SQLITE_OK", 0))
_SQLITE_DENY = int(getattr(sqlite3, "SQLITE_DENY", 1))
_SQLITE_READ = int(getattr(sqlite3, "SQLITE_READ", 20))
_SQLITE_SELECT = int(getattr(sqlite3, "SQLITE_SELECT", 21))
_SQLITE_FUNCTION = int(getattr(sqlite3, "SQLITE_FUNCTION", 31))
_SQLITE_RECURSIVE = int(getattr(sqlite3, "SQLITE_RECURSIVE", 33))

_MULTI_CHAR_OPS = ("->>", "->", "<=", ">=", "<>", "!=", "==", "||")
_MISSING_RE = re.compile(
    r"no such (?:table|column|function|index|collation sequence):\s*([^\s]+)",
    re.IGNORECASE,
)
_AMBIGUOUS_RE = re.compile(r"ambiguous column name:\s*([^\s]+)", re.IGNORECASE)


@dataclass(frozen=True)
class SqlToken:
    kind: str  # word | number | string | quoted | op | punct | semicolon
    value: str
    start: int
    end: int

    @property
    def upper(self) -> str:
        return self.value.upper()


def tokenize_sql(sql: str) -> List[SqlToken]:
    """Tokenize SQL while skipping whitespace/comments and preserving literals."""
    text = str(sql or "")
    tokens: List[SqlToken] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "-" and i + 1 < n and text[i + 1] == "-":
            j = text.find("\n", i + 2)
            i = n if j < 0 else j + 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if ch in ("'", '"', "`"):
            quote = ch
            j = i + 1
            while j < n:
                if text[j] == quote:
                    if j + 1 < n and text[j + 1] == quote:
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            kind = "string" if quote == "'" else "quoted"
            tokens.append(SqlToken(kind, text[i:j], i, j))
            i = j
            continue
        if ch == "[":
            j = text.find("]", i + 1)
            j = n if j < 0 else j + 1
            tokens.append(SqlToken("quoted", text[i:j], i, j))
            i = j
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and text[i + 1].isdigit()):
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] in "._"):
                j += 1
            tokens.append(SqlToken("number", text[i:j], i, j))
            i = j
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] in "_$"):
                j += 1
            tokens.append(SqlToken("word", text[i:j], i, j))
            i = j
            continue
        matched = None
        for op in _MULTI_CHAR_OPS:
            if text.startswith(op, i):
                matched = op
                break
        if matched is not None:
            tokens.append(SqlToken("op", matched, i, i + len(matched)))
            i += len(matched)
            continue
        if ch == ";":
            tokens.append(SqlToken("semicolon", ";", i, i + 1))
            i += 1
            continue
        if ch in "().,":
            tokens.append(SqlToken("punct", ch, i, i + 1))
            i += 1
            continue
        tokens.append(SqlToken("op", ch, i, i + 1))
        i += 1
    return tokens


def has_top_level_order_by(sql: str) -> bool:
    """True when the final/top-level query has an ``ORDER BY`` clause."""
    tokens = tokenize_sql(sql)
    depth = 0
    for idx, tok in enumerate(tokens):
        if tok.kind == "punct" and tok.value == "(":
            depth += 1
        elif tok.kind == "punct" and tok.value == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and tok.kind == "word" and tok.upper == "ORDER":
            for nxt in tokens[idx + 1 :]:
                if nxt.kind == "punct" and nxt.value in "(),":
                    continue
                if nxt.kind == "word" and nxt.upper == "BY":
                    return True
                break
    return False


def sanity_gate(sql: Any) -> Dict[str, Any]:
    """Read-only SQL firewall: only one ``SELECT`` / ``WITH ... SELECT`` allowed."""
    if not isinstance(sql, str) or not sql.strip():
        return {
            "ok": False,
            "reason": "syntax_error",
            "code": "empty_sql",
            "error": "SQL is empty",
        }
    tokens = tokenize_sql(sql)
    if not tokens:
        return {
            "ok": False,
            "reason": "syntax_error",
            "code": "empty_sql",
            "error": "SQL has no executable tokens",
        }
    semi = [i for i, tok in enumerate(tokens) if tok.kind == "semicolon"]
    if len(semi) > 1 or (semi and semi[0] != len(tokens) - 1):
        return {
            "ok": False,
            "reason": "unsafe_sql",
            "code": "multiple_statements",
            "error": "multiple SQL statements are not allowed",
        }
    core = tokens[:-1] if semi else tokens
    if not core:
        return {
            "ok": False,
            "reason": "syntax_error",
            "code": "empty_sql",
            "error": "SQL is empty",
        }
    first = core[0]
    if first.kind != "word" or first.upper not in ("SELECT", "WITH"):
        return {
            "ok": False,
            "reason": "unsafe_sql",
            "code": "not_read_only_select",
            "error": f"only SELECT/WITH queries are allowed (got {first.value!r})",
        }
    for tok in core:
        if tok.kind == "word" and tok.upper in _FORBIDDEN_KEYWORDS:
            return {
                "ok": False,
                "reason": "unsafe_sql",
                "code": f"forbidden_keyword:{tok.upper}",
                "error": f"forbidden SQL keyword {tok.upper!r} in read-only oracle",
            }
    if first.upper == "WITH":
        depth = 0
        found_top_level_select = False
        for tok in core[1:]:
            if tok.kind == "punct" and tok.value == "(":
                depth += 1
            elif tok.kind == "punct" and tok.value == ")":
                depth = max(0, depth - 1)
            elif depth == 0 and tok.kind == "word" and tok.upper == "SELECT":
                found_top_level_select = True
        if not found_top_level_select:
            return {
                "ok": False,
                "reason": "unsafe_sql",
                "code": "with_missing_select",
                "error": "WITH queries must finish with a top-level SELECT",
            }
    return {
        "ok": True,
        "reason": "read_only_select",
        "code": "ok",
        "error": None,
        "sql": sql.strip(),
        "tokens": len(tokens),
    }


def _quote_identifier(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _read_only_authorizer(action: int, arg1: Any, arg2: Any, dbname: Any, source: Any) -> int:
    if action == _SQLITE_SELECT or action == _SQLITE_READ or action == _SQLITE_RECURSIVE:
        return _SQLITE_OK
    if action == _SQLITE_FUNCTION:
        if str(arg2 or "").strip().lower() == "load_extension":
            return _SQLITE_DENY
        return _SQLITE_OK
    # Everything else (INSERT/UPDATE/DELETE/CREATE/DROP/PRAGMA/ATTACH/...)
    # is denied at the engine boundary even if the lexical gate missed it.
    return _SQLITE_DENY


def _is_syntax_message(message: str) -> bool:
    lower = str(message or "").lower()
    return any(
        marker in lower
        for marker in (
            "syntax error",
            "incomplete input",
            "unrecognized token",
            "parser stack overflow",
        )
    )


def _missing_identifier(message: str) -> str:
    text = str(message or "")
    match = _MISSING_RE.search(text)
    if match:
        raw = match.group(1).strip().strip('"`[]\'')
        return raw or "runtime_error"
    match = _AMBIGUOUS_RE.search(text)
    if match:
        raw = match.group(1).strip().strip('"`[]\'')
        return raw or "runtime_error"
    return "runtime_error"


def _execute_sql_on_context(
    sql: str,
    sql_context: str,
    *,
    max_steps: int,
    max_rows: Optional[int],
    install_read_only_authorizer: bool = True,
) -> Dict[str, Any]:
    """Execute one statement on a fresh isolated ``:memory:`` connection."""
    steps_out: Dict[str, Any] = {
        "timed_out": False,
        "error": None,
        "error_kind": None,
        "rows": [],
        "columns": [],
        "truncated": False,
        "steps_limit": int(max_steps),
    }
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(":memory:")
        try:
            conn.executescript(str(sql_context or ""))
        except sqlite3.Error as exc:
            steps_out.update(
                {
                    "error": f"sql_context_error: {exc}",
                    "error_kind": "context",
                }
            )
            return steps_out
        if install_read_only_authorizer:
            conn.set_authorizer(_read_only_authorizer)
        limit = max(1, int(max_steps))
        interval = 1000
        counter = [0]

        def _progress() -> int:
            counter[0] += interval
            return 1 if counter[0] > limit else 0

        conn.set_progress_handler(_progress, interval)
        cur = conn.execute(sql)
        columns = [d[0] for d in (cur.description or [])]
        if max_rows is None:
            rows = cur.fetchall()
        else:
            fetched = cur.fetchmany(int(max_rows) + 1)
            truncated = len(fetched) > int(max_rows)
            rows = fetched[: int(max_rows)] if truncated else fetched
            steps_out["truncated"] = bool(truncated)
        steps_out.update(
            {
                "rows": [tuple(row) for row in rows],
                "columns": [str(c) for c in columns],
            }
        )
        return steps_out
    except sqlite3.OperationalError as exc:
        message = str(exc)
        lower = message.lower()
        if "interrupted" in lower:
            steps_out.update(
                {
                    "timed_out": True,
                    "error": f"query aborted after {max_steps} SQLite VM steps: {message}",
                    "error_kind": "timeout",
                }
            )
        elif _is_syntax_message(message):
            steps_out.update(
                {"error": message, "error_kind": "syntax"}
            )
        else:
            steps_out.update(
                {"error": message, "error_kind": "runtime"}
            )
        return steps_out
    except sqlite3.Error as exc:
        message = str(exc)
        if _is_syntax_message(message):
            steps_out.update({"error": message, "error_kind": "syntax"})
        else:
            steps_out.update({"error": message, "error_kind": "runtime"})
        return steps_out
    finally:
        if conn is not None:
            try:
                conn.set_progress_handler(None, 0)
            except Exception:
                pass
            try:
                conn.set_authorizer(None)
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass


class SqlOracle:
    """Deterministic read-only SQLite oracle implementing the Oracle protocol."""

    name = "sql_oracle"

    def __init__(
        self,
        *,
        max_steps: int = HARD_MAX_STEPS,
        max_rows: int = 1000,
    ) -> None:
        self.max_steps = max(1, min(int(max_steps), HARD_MAX_STEPS))
        self.max_rows = max(1, int(max_rows))

    def check(self, state: Mapping[str, Any]) -> Verdict:
        if not isinstance(state, Mapping):
            return Verdict(
                status=STATUS_SYNTAX_ERROR,
                rank=RANK_SYNTAX,
                blame_ids=("syntax_error",),
                feedback={"error": "state must be a mapping"},
            )
        raw_sql = state.get("sql", state.get("candidate_sql", state.get("query")))
        gate = sanity_gate(raw_sql)
        if not gate.get("ok"):
            if gate.get("reason") == "syntax_error":
                return Verdict(
                    status=STATUS_SYNTAX_ERROR,
                    rank=RANK_SYNTAX,
                    blame_ids=("syntax_error",),
                    feedback={"error": gate.get("error"), "gate": gate},
                )
            return Verdict(
                status=STATUS_UNSAFE_SQL,
                rank=RANK_SYNTAX,
                blame_ids=("unsafe_sql",),
                feedback={
                    "error": gate.get("error"),
                    "reason": gate.get("code"),
                    "gate": gate,
                },
            )
        sql_text = str(gate.get("sql", raw_sql))
        sql_context = state.get("sql_context", state.get("context", ""))
        if not isinstance(sql_context, str):
            sql_context = str(sql_context or "")
        out = _execute_sql_on_context(
            sql_text,
            sql_context,
            max_steps=self.max_steps,
            max_rows=self.max_rows,
            install_read_only_authorizer=True,
        )
        error_kind = out.get("error_kind")
        if out.get("timed_out"):
            return Verdict(
                status=STATUS_TIMEOUT,
                rank=RANK_RUNTIME,
                blame_ids=("timeout",),
                feedback={
                    "error": out.get("error"),
                    "timed_out": True,
                    "max_steps": int(self.max_steps),
                },
            )
        if error_kind == "syntax":
            return Verdict(
                status=STATUS_SYNTAX_ERROR,
                rank=RANK_SYNTAX,
                blame_ids=("syntax_error",),
                feedback={"error": out.get("error")},
            )
        if error_kind in ("runtime", "context"):
            msg = str(out.get("error") or "")
            ident = _missing_identifier(msg)
            return Verdict(
                status=STATUS_RUNTIME_ERROR,
                rank=RANK_RUNTIME,
                blame_ids=(ident,),
                feedback={
                    "error": msg,
                    "missing_identifier": ident,
                    "context_error": error_kind == "context",
                },
            )
        rows = out.get("rows") or []
        columns = list(out.get("columns") or [])
        if not rows:
            return Verdict(
                status=STATUS_EMPTY_RESULT,
                rank=RANK_EMPTY,
                blame_ids=("empty_result",),
                feedback={
                    "row_count": 0,
                    "columns": columns,
                    "error": None,
                },
            )
        return Verdict(
            status=STATUS_EXEC_OK,
            rank=RANK_EXEC_OK,
            blame_ids=(),
            feedback={
                "row_count": len(rows),
                "columns": columns,
                "truncated": bool(out.get("truncated", False)),
                "error": None,
            },
        )

    # -- offline post-hoc execution accuracy -----------------------------
    def offline_evaluate(
        self,
        predicted_sql: str,
        gold_sql: str,
        sql_context: str,
        *,
        ordered: Optional[bool] = None,
        float_tol: float = 1e-6,
        max_rows: int = 20_000,
    ) -> Dict[str, Any]:
        """Post-hoc Execution Accuracy (EX); never called during inference."""
        pred_gate = sanity_gate(predicted_sql)
        gold_gate = sanity_gate(gold_sql)
        result: Dict[str, Any] = {
            "schema": SQL_EX_SCHEMA,
            "ex": False,
            "ordered": None,
            "pred_status": None,
            "gold_status": None,
            "pred_row_count": 0,
            "gold_row_count": 0,
            "float_tolerance": float(float_tol),
        }
        if not pred_gate.get("ok"):
            result["pred_status"] = pred_gate.get("reason") or "unsafe_sql"
            result["error"] = pred_gate.get("error")
            return result
        if not gold_gate.get("ok"):
            result["gold_status"] = gold_gate.get("reason") or "unsafe_sql"
            result["error"] = gold_gate.get("error")
            return result
        ordered_flag = (
            bool(ordered)
            if ordered is not None
            else has_top_level_order_by(str(gold_sql))
        )
        result["ordered"] = bool(ordered_flag)
        pred_out = _execute_sql_on_context(
            str(predicted_sql).strip(),
            str(sql_context or ""),
            max_steps=self.max_steps,
            max_rows=max_rows,
            install_read_only_authorizer=True,
        )
        gold_out = _execute_sql_on_context(
            str(gold_sql).strip(),
            str(sql_context or ""),
            max_steps=self.max_steps,
            max_rows=max_rows,
            install_read_only_authorizer=True,
        )
        if pred_out.get("error") or pred_out.get("error_kind"):
            result["pred_status"] = str(pred_out.get("error_kind") or "error")
            result["pred_error"] = pred_out.get("error")
            result["gold_row_count"] = len(gold_out.get("rows") or [])
            return result
        if gold_out.get("error") or gold_out.get("error_kind"):
            result["gold_status"] = str(gold_out.get("error_kind") or "error")
            result["gold_error"] = gold_out.get("error")
            result["pred_row_count"] = len(pred_out.get("rows") or [])
            return result
        pred_rows = [tuple(r) for r in (pred_out.get("rows") or [])]
        gold_rows = [tuple(r) for r in (gold_out.get("rows") or [])]
        result["pred_status"] = "ok"
        result["gold_status"] = "ok"
        result["pred_row_count"] = len(pred_rows)
        result["gold_row_count"] = len(gold_rows)
        result["pred_columns"] = list(pred_out.get("columns") or [])
        result["gold_columns"] = list(gold_out.get("columns") or [])
        result["ex"] = bool(
            compare_result_rows(
                pred_rows,
                gold_rows,
                float_tol=float(float_tol),
                ordered=bool(ordered_flag),
            )
        )
        return result

    # Convenience alias for callers that prefer the oracle-oriented name.
    def evaluate_execution(
        self,
        predicted_sql: str,
        gold_sql: str,
        sql_context: str,
        *,
        ordered: Optional[bool] = None,
        float_tol: float = 1e-6,
        max_rows: int = 20_000,
    ) -> Dict[str, Any]:
        return self.offline_evaluate(
            predicted_sql,
            gold_sql,
            sql_context,
            ordered=ordered,
            float_tol=float_tol,
            max_rows=max_rows,
        )


# ---------------------------------------------------------------------------
# Result comparison (EX)
# ---------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def sql_values_equal(a: Any, b: Any, *, float_tol: float = 1e-6) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if _is_number(a) and _is_number(b):
        if isinstance(a, int) and isinstance(b, int):
            return int(a) == int(b)
        try:
            return math.isclose(
                float(a),
                float(b),
                rel_tol=float(float_tol),
                abs_tol=float(float_tol),
            )
        except (TypeError, ValueError, OverflowError):
            return False
    if isinstance(a, (bytes, bytearray)) or isinstance(b, (bytes, bytearray)):
        return bytes(a) == bytes(b) if isinstance(a, (bytes, bytearray)) and isinstance(b, (bytes, bytearray)) else False
    return a == b


def sql_rows_equal(
    row_a: Sequence[Any],
    row_b: Sequence[Any],
    *,
    float_tol: float = 1e-6,
) -> bool:
    if len(row_a) != len(row_b):
        return False
    return all(
        sql_values_equal(a, b, float_tol=float_tol)
        for a, b in zip(row_a, row_b)
    )


def _canonical_cell(value: Any) -> Tuple[str, Any]:
    if value is None:
        return ("none", None)
    if isinstance(value, bool):
        return ("bool", bool(value))
    if isinstance(value, (int, float)):
        return ("num", float(value) if isinstance(value, float) else value)
    if isinstance(value, (bytes, bytearray)):
        return ("bytes", bytes(value))
    return ("val", value)


def compare_result_rows(
    predicted_rows: Sequence[Sequence[Any]],
    gold_rows: Sequence[Sequence[Any]],
    *,
    float_tol: float = 1e-6,
    ordered: bool = False,
) -> bool:
    """Exact EX row comparator (ordered sequence or unordered row multiset)."""
    pred = [tuple(r) for r in predicted_rows]
    gold = [tuple(r) for r in gold_rows]
    if len(pred) != len(gold):
        return False
    if not pred:
        return True
    if ordered:
        return all(
            sql_rows_equal(a, b, float_tol=float_tol) for a, b in zip(pred, gold)
        )
    # Fast path when no floats/unknown approximate values are present.
    has_float = any(
        isinstance(cell, float)
        for row in list(pred) + list(gold)
        for cell in row
    )
    if not has_float:
        from collections import Counter

        key_pred = Counter(tuple(_canonical_cell(v) for v in row) for row in pred)
        key_gold = Counter(tuple(_canonical_cell(v) for v in row) for row in gold)
        return key_pred == key_gold
    # Bipartite maximum matching for tolerant float comparison with duplicates.
    n = len(pred)
    adjacency: List[List[int]] = []
    for prow in pred:
        matches = [
            gi
            for gi, grow in enumerate(gold)
            if sql_rows_equal(prow, grow, float_tol=float_tol)
        ]
        if not matches:
            return False
        adjacency.append(matches)
    match_gold = [-1] * n

    def _augment(pi: int, seen: List[bool]) -> bool:
        for gi in adjacency[pi]:
            if seen[gi]:
                continue
            seen[gi] = True
            if match_gold[gi] == -1 or _augment(match_gold[gi], seen):
                match_gold[gi] = pi
                return True
        return False

    for pi in sorted(range(n), key=lambda i: len(adjacency[i])):
        if not _augment(pi, [False] * n):
            return False
    return True


def execution_accuracy(
    predicted_sql: str,
    gold_sql: str,
    sql_context: str,
    *,
    ordered: Optional[bool] = None,
    float_tol: float = 1e-6,
    max_steps: int = HARD_MAX_STEPS,
) -> Dict[str, Any]:
    """Module-level convenience wrapper for post-hoc EX evaluation."""
    return SqlOracle(max_steps=max_steps).offline_evaluate(
        predicted_sql,
        gold_sql,
        sql_context,
        ordered=ordered,
        float_tol=float_tol,
    )


# ---------------------------------------------------------------------------
# Dynamic per-schema identifier grounding + ordered schema token guidance
# ---------------------------------------------------------------------------


def schema_info_from_context(sql_context: str) -> Dict[str, Any]:
    """Inspect trusted ``sql_context`` and return ordered tables/columns."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(str(sql_context or ""))
        rows = conn.execute(
            """
            SELECT name, type
              FROM sqlite_master
             WHERE type IN ('table', 'view')
               AND name NOT LIKE 'sqlite_%'
             ORDER BY rowid
            """
        ).fetchall()
        tables: List[str] = []
        columns_by_table: Dict[str, List[str]] = {}
        for name, _kind in rows:
            table_name = str(name)
            tables.append(table_name)
            info = conn.execute(
                f"PRAGMA table_info({_quote_identifier(table_name)})"
            ).fetchall()
            columns_by_table[table_name] = [str(col[1]) for col in info]
    finally:
        try:
            conn.close()
        except Exception:
            pass
    ordered_tokens: List[str] = []
    seen: set[str] = set()
    for table in tables:
        if table not in seen:
            ordered_tokens.append(table)
            seen.add(table)
    for table in tables:
        for col in columns_by_table.get(table, []):
            if col not in seen:
                ordered_tokens.append(col)
                seen.add(col)
    for table in tables:
        for col in columns_by_table.get(table, []):
            qualified = f"{table}.{col}"
            if qualified not in seen:
                ordered_tokens.append(qualified)
                seen.add(qualified)
    all_columns = sorted({c for cols in columns_by_table.values() for c in cols})
    return {
        "tables": tables,
        "columns_by_table": columns_by_table,
        "columns": all_columns,
        "ordered_tokens": ordered_tokens,
    }


def ordered_schema_tokens(sql_context: str) -> List[str]:
    """Ordered schema identifier list for optional prompt/grammar guidance."""
    try:
        return list(schema_info_from_context(sql_context).get("ordered_tokens") or [])
    except Exception:
        return []


def schema_grounding_prompt(sql_context: str) -> str:
    """Human-readable ordered schema token guidance for prompts."""
    info = schema_info_from_context(sql_context)
    parts = []
    for table in info["tables"]:
        cols = ", ".join(info["columns_by_table"].get(table, []))
        parts.append(f"{table}({cols})")
    return "; ".join(parts)


def check_identifier_grounding(sql: str, sql_context: str) -> Dict[str, Any]:
    """Dynamic grounding check: validate referenced tables/columns against schema."""
    gate = sanity_gate(sql)
    if not gate.get("ok"):
        return {
            "ok": False,
            "reason": gate.get("reason"),
            "error": gate.get("error"),
            "tables": [],
            "columns": [],
            "unknown_identifiers": [],
        }
    try:
        info = schema_info_from_context(sql_context)
    except Exception as exc:
        return {
            "ok": False,
            "reason": "context_error",
            "error": str(exc),
            "tables": [],
            "columns": [],
            "unknown_identifiers": [],
        }
    tables_lower = {t.casefold() for t in info["tables"]}
    columns_by_table_lower = {
        t.casefold(): {c.casefold() for c in cols}
        for t, cols in info["columns_by_table"].items()
    }
    all_columns_lower = {c.casefold() for c in info["columns"]}
    referenced_tables: List[str] = []
    referenced_columns: List[str] = []
    unknown: List[str] = []
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(str(sql_context or ""))
        seen_tables: set[str] = set()
        seen_cols: set[str] = set()

        def authorizer(action: int, arg1: Any, arg2: Any, dbname: Any, source: Any) -> int:
            if action == _SQLITE_READ:
                table = str(arg1 or "")
                col = str(arg2 or "")
                if table and table.casefold() not in tables_lower and not table.casefold().startswith("sqlite_"):
                    if table not in seen_tables:
                        seen_tables.add(table)
                        unknown.append(table)
                if table:
                    if table not in referenced_tables:
                        referenced_tables.append(table)
                    if col and col not in referenced_columns:
                        referenced_columns.append(col)
                    if col:
                        tcols = columns_by_table_lower.get(table.casefold())
                        if tcols is not None:
                            if col.casefold() not in tcols:
                                unknown.append(f"{table}.{col}")
                        elif col.casefold() not in all_columns_lower:
                            unknown.append(col)
            return _read_only_authorizer(action, arg1, arg2, dbname, source)

        conn.set_authorizer(authorizer)
        conn.set_progress_handler(lambda: 0, 1000)
        conn.execute("EXPLAIN " + str(sql).strip().rstrip(";")).fetchall()
        ok = len(unknown) == 0
        return {
            "ok": ok,
            "reason": "grounded" if ok else "unknown_identifier",
            "error": None if ok else f"unknown identifiers: {sorted(set(unknown))}",
            "tables": referenced_tables,
            "columns": referenced_columns,
            "unknown_identifiers": sorted(set(unknown)),
            "ordered_schema_tokens": list(info["ordered_tokens"]),
        }
    except sqlite3.Error as exc:
        message = str(exc)
        ident = _missing_identifier(message)
        if ident == "runtime_error" and _is_syntax_message(message):
            reason = "syntax_error"
        else:
            reason = "unknown_identifier"
        if ident not in unknown and ident != "runtime_error":
            unknown.append(ident)
        return {
            "ok": False,
            "reason": reason,
            "error": message,
            "tables": referenced_tables,
            "columns": referenced_columns,
            "unknown_identifiers": sorted(set(unknown)),
            "ordered_schema_tokens": list(info["ordered_tokens"]),
        }
    finally:
        try:
            conn.set_authorizer(None)
            conn.set_progress_handler(None, 0)
            conn.close()
        except Exception:
            pass


__all__ = [
    "SQL_ORACLE_SCHEMA",
    "SQL_EX_SCHEMA",
    "STATUS_EXEC_OK",
    "STATUS_EMPTY_RESULT",
    "STATUS_RUNTIME_ERROR",
    "STATUS_SYNTAX_ERROR",
    "STATUS_UNSAFE_SQL",
    "STATUS_TIMEOUT",
    "RANK_SYNTAX",
    "RANK_RUNTIME",
    "RANK_EMPTY",
    "RANK_EXEC_OK",
    "HARD_MAX_STEPS",
    "SqlToken",
    "SqlOracle",
    "sanity_gate",
    "tokenize_sql",
    "has_top_level_order_by",
    "sql_values_equal",
    "sql_rows_equal",
    "compare_result_rows",
    "execution_accuracy",
    "schema_info_from_context",
    "ordered_schema_tokens",
    "schema_grounding_prompt",
    "check_identifier_grounding",
]
