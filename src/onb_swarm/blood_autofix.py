"""Deterministic, zero-LLM compiler quick-fixes for Blood v0.0.25.

Only unambiguous single-span edits driven by pinned ``blood`` diagnostics are
attempted:

* ``did you mean <X>?`` diagnostics on the exact diagnostic span;
* foreign-syntax ``Ok(x)`` / ``Err(x)`` hint ``.Ok(x)`` / ``.Err(x)``;
* ``moved_read_param`` when the compiler hint explicitly suggests
  ``<param>.clone()``;
* fixable ``blood lint`` findings whose suggestion is an unambiguous copy
  removal / ``get_cloned`` -> ``get_view`` rewrite.

Every candidate is re-checked in the existing :class:`BloodOracle` sandbox and
accepted only under the strict monotonic rule::

    new_rank > old_rank
    OR (new_rank == old_rank and new_errors < old_errors and new_rank < 0.60)

Rejected candidates are rolled back immediately; no fix can ever lower rank.
The module uses zero LLM tokens and never reads gold target bodies or
``test.jsonl``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

AUTOFIX_SCHEMA = "onb.blood_autofix.v1"
AUTOFIX_MAX_FIXES = 4
AUTOFIX_MAX_ATTEMPTS = 16
RANK_EPS = 1e-9

_IDENT_CHARS = r"[A-Za-z0-9_]"


def _rank(verdict: Any) -> float:
    try:
        return float(getattr(verdict, "rank", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _status(verdict: Any) -> str:
    return str(getattr(verdict, "status", "") or "")


def _feedback(verdict: Any) -> Mapping[str, Any]:
    fb = getattr(verdict, "feedback", None)
    return fb if isinstance(fb, Mapping) else {}


def verdict_error_count(verdict: Any) -> int:
    """Structured error count used by the monotonic equal-rank acceptance rule."""
    fb = _feedback(verdict)
    stage = str(fb.get("stage") or "").lower()
    # A verified/clean verdict may still carry non-error lint findings (warnings
    # or advice) in feedback; those are not errors.
    if fb.get("ok") is True:
        return 0
    if isinstance(fb.get("diagnostics"), list):
        return int(len(fb.get("diagnostics") or []))
    if isinstance(fb.get("failures"), list) and fb.get("failures"):
        return int(len(fb.get("failures") or []))
    if isinstance(fb.get("findings"), list) and fb.get("findings"):
        # Only error-severity findings count when the verdict is not ok.
        error_findings = [
            f for f in fb.get("findings") or []
            if isinstance(f, Mapping)
            and str(f.get("severity") or "").lower() in ("error", "lint_error")
        ]
        return int(len(error_findings) or len(fb.get("findings") or []))
    if stage == "test":
        for key in ("failed", "refused"):
            try:
                n = int(fb.get(key) or 0)
                if n:
                    return n
            except (TypeError, ValueError):
                pass
    if stage == "lint":
        try:
            return int(fb.get("errors") or 0)
        except (TypeError, ValueError):
            return 0
    if fb.get("error"):
        return 1
    return 0


def monotonic_accept(old_rank: float, old_errors: int, new_rank: float, new_errors: int) -> bool:
    """Strict monotonic accept rule (never accept regressions or rank-0.60 churn)."""
    if new_rank > old_rank + RANK_EPS:
        return True
    if (
        abs(new_rank - old_rank) <= RANK_EPS
        and int(new_errors) < int(old_errors)
        and new_rank < 0.60 - RANK_EPS
    ):
        return True
    return False


@dataclass
class AutofixResult:
    body: str
    initial_body: str
    verdict: Any
    initial_verdict: Any
    trace: List[Dict[str, Any]] = field(default_factory=list)
    accepted_fixes: int = 0
    attempted_fixes: int = 0
    rollback_count: int = 0
    llm_tokens: int = 0
    schema: str = AUTOFIX_SCHEMA

    @property
    def initial_rank(self) -> float:
        return _rank(self.initial_verdict)

    @property
    def final_rank(self) -> float:
        return _rank(self.verdict)

    @property
    def initial_errors(self) -> int:
        return verdict_error_count(self.initial_verdict)

    @property
    def final_errors(self) -> int:
        return verdict_error_count(self.verdict)

    @property
    def regressed(self) -> bool:
        return self.final_rank + RANK_EPS < self.initial_rank

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "initial_rank": self.initial_rank,
            "final_rank": self.final_rank,
            "initial_errors": self.initial_errors,
            "final_errors": self.final_errors,
            "accepted_fixes": self.accepted_fixes,
            "attempted_fixes": self.attempted_fixes,
            "rollback_count": self.rollback_count,
            "llm_tokens": self.llm_tokens,
            "regressed": self.regressed,
            "initial_body": self.initial_body,
            "final_body": self.body,
            "trace": self.trace,
        }


@dataclass
class _Candidate:
    rule: str
    code: str
    file: str
    line: int
    col: int
    char_offset: int
    old_text: str
    new_text: str
    detail: str = ""

    def to_trace(self) -> Dict[str, Any]:
        return {
            "rule": self.rule,
            "code": self.code,
            "file": self.file,
            "line": int(self.line),
            "col": int(self.col),
            "char_offset": int(self.char_offset),
            "old_text": self.old_text,
            "new_text": self.new_text,
            "detail": self.detail,
        }


def _norm_file(path: Any) -> str:
    return str(path or "").replace("\\", "/").strip().lstrip("./")


def _body_line_start_line(source: str, inner_start: int) -> int:
    # assemble_candidate_source inserts "\n" + body after source[:inner_start]
    return source[: max(0, int(inner_start))].count("\n") + 2


def _line_char_offset(body_lines: Sequence[str], line_idx: int, col0: int) -> int:
    return sum(len(x) for x in body_lines[:line_idx]) + int(col0)


def _line_span_for_diagnostic(
    *,
    body: str,
    source: str,
    task: Mapping[str, Any],
    file_name: str,
    line: int,
    col: int,
) -> Optional[Tuple[int, str, int]]:
    """Return (char_offset, line_text, col0) in body for a target-file diagnostic."""
    task_file = _norm_file(task.get("file"))
    diag_file = _norm_file(file_name)
    if not diag_file or (task_file and diag_file != task_file):
        return None
    try:
        inner_start = int(task["target_inner_start"])
    except Exception:
        return None
    lines = body.splitlines(keepends=True)
    if not lines:
        return None
    start_line = _body_line_start_line(source, inner_start)
    idx = int(line) - start_line
    if idx < 0 or idx >= len(lines):
        return None
    col0 = int(col) - 1
    text = lines[idx]
    # Allow a diagnostic at the line-end newline only when col0 <= len(text)
    if col0 < 0 or col0 > len(text):
        return None
    return _line_char_offset(lines, idx, col0), text, col0


def _word_boundary_after(text: str, pos: int, token: str) -> bool:
    end = pos + len(token)
    if end >= len(text):
        return True
    return not re.match(r"[A-Za-z0-9_]", text[end])


def _find_callable_span(
    line_text: str, col0: int, token: str, *, prefer_dot: bool = False
) -> Optional[Tuple[int, int]]:
    """Locate a method/field-like token on the line; returns (start, end) in line."""
    # Preferred: exact token at diagnostic column.
    if line_text.startswith(token, col0) and _word_boundary_after(line_text, col0, token):
        return col0, col0 + len(token)
    # Receiver calls: diagnostic column often points at the receiver expression.
    if prefer_dot:
        pat = re.compile(r"\." + re.escape(token) + r"(?![A-Za-z0-9_])")
        hits = [(m.start() + 1, m.end()) for m in pat.finditer(line_text, max(0, col0))]
        if len(hits) == 1:
            return hits[0]
    # Generic word token after col0; only accept when unique on the line.
    pat2 = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(token) + r"(?![A-Za-z0-9_])")
    hits2 = [(m.start(), m.end()) for m in pat2.finditer(line_text, max(0, col0))]
    if len(hits2) == 1:
        return hits2[0]
    return None


def _did_you_mean_parts(code: str, message: str) -> Optional[Tuple[str, str, str]]:
    """Return (old, new, mode) when the diagnostic has an unambiguous did-you-mean target."""
    msg = str(message or "")
    # unbound_name: "<old> is not bound; did you mean <new>?"
    m = re.search(
        r"`?([A-Za-z_][A-Za-z0-9_.]*)`?\s+is not bound;\s*did you mean\s+`?([A-Za-z_][A-Za-z0-9_.]*)`?\?",
        msg,
    )
    if m:
        old, new = m.group(1), m.group(2)
        if old and new and old != new:
            return old, new, "unbound"
    # dot_call: "no method `old` on ... did you mean `new`?"
    m = re.search(
        r"no method\s+`([A-Za-z_][A-Za-z0-9_]*)`.*?did you mean\s+`([A-Za-z_][A-Za-z0-9_]*)`\?",
        msg,
    )
    if m and m.group(1) != m.group(2):
        return m.group(1), m.group(2), "dot"
    # unknown_field / variant: "no `old` field ... did you mean `new`?"
    m = re.search(
        r"no\s+`([A-Za-z_][A-Za-z0-9_]*)`\s+(?:field|variant).*?did you mean\s+`([A-Za-z_][A-Za-z0-9_]*)`\?",
        msg,
    )
    if m and m.group(1) != m.group(2):
        return m.group(1), m.group(2), "field"
    # Generic backticked did-you-mean form.
    m = re.search(r"did you mean\s+`([A-Za-z_][A-Za-z0-9_.]*)`\?", msg)
    if m and code in ("dot_call", "unknown_field", "unbound_name"):
        new = m.group(1)
        # Old is the backticked name closest before the did-you-mean phrase.
        prefix = msg[: m.start()]
        olds = re.findall(r"`([A-Za-z_][A-Za-z0-9_.]*)`", prefix)
        if olds and olds[-1] != new:
            return olds[-1], new, "field"
    return None


def _candidates_for_diagnostic(
    diag: Mapping[str, Any],
    *,
    body: str,
    source: str,
    task: Mapping[str, Any],
) -> List[_Candidate]:
    out: List[_Candidate] = []
    code = str(diag.get("code") or "")
    message = str(diag.get("message") or "")
    hint = str(diag.get("hint") or "")
    file_name = str(diag.get("file") or "")
    try:
        line = int(diag.get("line") or 0)
        col = int(diag.get("col") or 0)
    except (TypeError, ValueError):
        return out
    if line <= 0 or col <= 0:
        return out
    span = _line_span_for_diagnostic(
        body=body, source=source, task=task, file_name=file_name, line=line, col=col
    )
    if span is None:
        return out
    offset, line_text, col0 = span

    # 1. did you mean <X>? (unbound names / methods / fields)
    dym = _did_you_mean_parts(code, message)
    if dym:
        old, new, mode = dym
        if mode == "unbound":
            if line_text.startswith(old, col0) and _word_boundary_after(line_text, col0, old):
                out.append(
                    _Candidate(
                        rule="did_you_mean_unbound",
                        code=code,
                        file=file_name,
                        line=line,
                        col=col,
                        char_offset=offset,
                        old_text=old,
                        new_text=new,
                    )
                )
        else:
            # Receiver-call / field diagnostics point at the receiver expression;
            # replace only the method/field token after the dot.
            start_end = _find_callable_span(line_text, col0, old, prefer_dot=True)
            if start_end is not None:
                start, end = start_end
                out.append(
                    _Candidate(
                        rule="did_you_mean_method" if mode == "dot" else "did_you_mean_field",
                        code=code,
                        file=file_name,
                        line=line,
                        col=col,
                        char_offset=offset + (start - col0),
                        old_text=line_text[start:end],
                        new_text=new,
                    )
                )

    # 2. foreign-syntax hint: `Ok(x)` is `.Ok(x)` / `Err(x)` is `.Err(x)`
    for name in ("Ok", "Err"):
        marker = f"`{name}(x)` is `.{name}(x)`"
        if marker in hint or marker in message:
            if line_text.startswith(name, col0) and _word_boundary_after(
                line_text, col0, name
            ):
                nxt = line_text[col0 + len(name) : col0 + len(name) + 1]
                if nxt == "(" or nxt == " ":
                    out.append(
                        _Candidate(
                            rule="bare_ok_err_dot",
                            code=code,
                            file=file_name,
                            line=line,
                            col=col,
                            char_offset=offset,
                            old_text=name,
                            new_text=f".{name}",
                        )
                    )

    # 3. moved_read_param -> .clone() only when the hint explicitly gives it
    if code == "moved_read_param":
        m = re.search(r"cannot move out of read parameter `([A-Za-z_][A-Za-z0-9_]*)`", message)
        param = m.group(1) if m else ""
        hint_clone = bool(
            param and re.search(rf"`{re.escape(param)}\.clone\(\)`", hint)
        ) or ("or `.clone()` it" in hint and "clone" in hint)
        if param and hint_clone:
            if line_text.startswith(param, col0) and _word_boundary_after(
                line_text, col0, param
            ):
                rest = line_text[col0 + len(param) :]
                if not rest.startswith(".clone()"):
                    # In a struct-literal field shorthand (`note,`) the valid
                    # clone rewrite is `note: note.clone()`; in expression
                    # position the hint's `note.clone()` is used directly.
                    stripped_line = line_text.strip().rstrip("\r\n").strip()
                    if stripped_line == f"{param},":
                        new_text = f"{param}: {param}.clone()"
                        rule = "moved_read_param_field_clone"
                    else:
                        new_text = f"{param}.clone()"
                        rule = "moved_read_param_clone"
                    out.append(
                        _Candidate(
                            rule=rule,
                            code=code,
                            file=file_name,
                            line=line,
                            col=col,
                            char_offset=offset,
                            old_text=param,
                            new_text=new_text,
                        )
                    )
    return out


def _candidates_for_lint_finding(
    finding: Mapping[str, Any],
    *,
    body: str,
    source: str,
    task: Mapping[str, Any],
) -> List[_Candidate]:
    if finding.get("fixable") is not True:
        return []
    rule = str(finding.get("rule") or "")
    suggestion = str(finding.get("suggestion") or "")
    message = str(finding.get("message") or "")
    file_name = str(finding.get("file") or "")
    try:
        line = int(finding.get("line") or 0)
        col = int(finding.get("col") or 0)
    except (TypeError, ValueError):
        return []
    out: List[_Candidate] = []
    span = _line_span_for_diagnostic(
        body=body, source=source, task=task, file_name=file_name, line=line, col=col
    )
    if span is None:
        return out
    offset, line_text, col0 = span

    # `redundant_self_copy` / `needless_clone` with an explicit "remove the copy".
    lower_sugg = suggestion.lower()
    if rule in ("redundant_self_copy", "needless_clone") or "remove the copy" in lower_sugg:
        rest = line_text[col0:]
        m = re.match(r"(.+?)\.(?:clone|copy)\(\)", rest)
        if m and "remove the copy" in lower_sugg:
            base = m.group(1)
            if base and not re.search(r"[\s;{},]", base):
                old = f"{base}.clone()" if rest.startswith(f"{base}.clone()") else f"{base}.copy()"
                if rest.startswith(old):
                    out.append(
                        _Candidate(
                            rule=f"lint_{rule or 'remove_copy'}",
                            code="lint",
                            file=file_name,
                            line=line,
                            col=col,
                            char_offset=offset,
                            old_text=old,
                            new_text=base,
                            detail=message,
                        )
                    )
    # `needless_get_cloned` -> `get_view` when the suggestion names it.
    if rule == "needless_get_cloned" and "get_view" in suggestion:
        rest = line_text[col0:]
        idx = rest.find(".get_cloned(")
        if idx >= 0 and rest.find(".get_cloned(", idx + 1) < 0:
            out.append(
                _Candidate(
                    rule="lint_needless_get_cloned",
                    code="lint",
                    file=file_name,
                    line=line,
                    col=col,
                    char_offset=offset + idx,
                    old_text=".get_cloned(",
                    new_text=".get_view(",
                    detail=message,
                )
            )
    return out


def _candidate_key(c: _Candidate) -> Tuple[Any, ...]:
    return (
        c.char_offset,
        c.old_text,
        c.new_text,
        c.rule,
        c.file,
        c.line,
        c.col,
    )


def generate_candidates(
    verdict: Any,
    *,
    body: str,
    source: str,
    task: Mapping[str, Any],
) -> List[_Candidate]:
    """Deterministically derive candidate single-span edits from a verdict."""
    fb = _feedback(verdict)
    cands: List[_Candidate] = []
    diags = fb.get("diagnostics")
    if isinstance(diags, list):
        for diag in diags:
            if isinstance(diag, Mapping):
                cands.extend(
                    _candidates_for_diagnostic(
                        diag, body=body, source=source, task=task
                    )
                )
    findings = fb.get("findings")
    if isinstance(findings, list):
        for finding in findings:
            if isinstance(finding, Mapping):
                cands.extend(
                    _candidates_for_lint_finding(
                        finding, body=body, source=source, task=task
                    )
                )
    # Stable dedupe preserving deterministic order.
    seen = set()
    unique: List[_Candidate] = []
    for cand in sorted(cands, key=_candidate_key):
        key = _candidate_key(cand)
        if key in seen:
            continue
        seen.add(key)
        unique.append(cand)
    return unique


def apply_candidate(body: str, candidate: _Candidate) -> Optional[str]:
    off = int(candidate.char_offset)
    old = candidate.old_text
    if off < 0 or off + len(old) > len(body):
        return None
    if body[off : off + len(old)] != old:
        return None
    return body[:off] + candidate.new_text + body[off + len(old) :]


def autofix_body(
    *,
    task: Mapping[str, Any],
    body: str,
    source: str,
    check_fn: Callable[[str], Any],
    initial_verdict: Optional[Any] = None,
    max_fixes: int = AUTOFIX_MAX_FIXES,
    max_attempts: int = AUTOFIX_MAX_ATTEMPTS,
) -> AutofixResult:
    """Run bounded deterministic autofix with strict monotonic rollback."""
    initial_body = str(body or "")
    current_body = initial_body
    current_verdict = initial_verdict if initial_verdict is not None else check_fn(current_body)
    initial_verdict = current_verdict
    trace: List[Dict[str, Any]] = []
    accepted = 0
    attempts = 0
    rollbacks = 0
    while accepted < int(max_fixes) and attempts < int(max_attempts):
        if _rank(current_verdict) >= 1.0 - RANK_EPS:
            break
        candidates = generate_candidates(
            current_verdict, body=current_body, source=source, task=task
        )
        if not candidates:
            break
        round_progress = False
        old_rank = _rank(current_verdict)
        old_errors = verdict_error_count(current_verdict)
        for cand in candidates:
            if attempts >= int(max_attempts):
                break
            candidate_body = apply_candidate(current_body, cand)
            if candidate_body is None or candidate_body == current_body:
                continue
            attempts += 1
            try:
                candidate_verdict = check_fn(candidate_body)
            except Exception as exc:  # pragma: no cover - defensive sandbox failure
                trace.append(
                    {
                        **cand.to_trace(),
                        "round": accepted + 1,
                        "attempt": attempts,
                        "rank_before": old_rank,
                        "errors_before": old_errors,
                        "rank_after": None,
                        "errors_after": None,
                        "status_before": _status(current_verdict),
                        "status_after": "check_error",
                        "accepted": False,
                        "rolled_back": True,
                        "reason": f"check_fn_exception: {exc}",
                    }
                )
                rollbacks += 1
                continue
            new_rank = _rank(candidate_verdict)
            new_errors = verdict_error_count(candidate_verdict)
            accept = monotonic_accept(old_rank, old_errors, new_rank, new_errors)
            entry = {
                **cand.to_trace(),
                "round": accepted + 1,
                "attempt": attempts,
                "rank_before": old_rank,
                "errors_before": old_errors,
                "rank_after": new_rank,
                "errors_after": new_errors,
                "status_before": _status(current_verdict),
                "status_after": _status(candidate_verdict),
                "accepted": bool(accept),
                "rolled_back": not bool(accept),
                "reason": (
                    "rank_improved"
                    if new_rank > old_rank + RANK_EPS
                    else (
                        "errors_reduced_same_rank"
                        if accept
                        else "non_monotonic_rollback"
                    )
                ),
            }
            trace.append(entry)
            if accept:
                current_body = candidate_body
                current_verdict = candidate_verdict
                accepted += 1
                round_progress = True
                break
            rollbacks += 1
        if not round_progress:
            break
    return AutofixResult(
        body=current_body,
        initial_body=initial_body,
        verdict=current_verdict,
        initial_verdict=initial_verdict,
        trace=trace,
        accepted_fixes=accepted,
        attempted_fixes=attempts,
        rollback_count=rollbacks,
        llm_tokens=0,
    )


__all__ = [
    "AUTOFIX_MAX_ATTEMPTS",
    "AUTOFIX_MAX_FIXES",
    "AUTOFIX_SCHEMA",
    "AutofixResult",
    "apply_candidate",
    "autofix_body",
    "generate_candidates",
    "monotonic_accept",
    "verdict_error_count",
]
