"""Integration helpers for deterministic Blood autofix + SymbolIndex.

Designed for the final sealed-test Kaggle runner flags ``--autofix`` and
``--symbol-index``.  Both helpers take sanitized task metadata plus package
files; neither reads ``gold_body`` or ``test.jsonl``.  Autofix uses zero LLM
tokens and delegates all candidate verification to the existing BloodOracle
sandbox; SymbolIndex returns a compact retry block with an exact token count.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

from onb_swarm.blood_autofix import AutofixResult, autofix_body
from onb_swarm.blood_symbol_index import (
    BloodSymbolIndex,
    DEFAULT_BLOOD_REPO,
    DEFAULT_K,
    DEFAULT_MAX_TOKENS,
    DEFAULT_STD_CACHE,
    LookupResult,
    SymbolEntry,
)

TASK_METADATA_KEYS = (
    "task_id",
    "package",
    "file",
    "mode",
    "namespace",
    "target_name",
    "target_inner_start",
    "target_inner_end",
    "test_names",
    "target_signature",
)


def sanitized_task_metadata(task: Mapping[str, Any]) -> Dict[str, Any]:
    """Return only non-gold task metadata safe to pass to both tools."""
    return {k: task.get(k) for k in TASK_METADATA_KEYS if k in task}


def run_prediction_autofix(
    *,
    task: Mapping[str, Any],
    body: str,
    files: Mapping[str, str],
    check_body: Callable[[str], Any],
    initial_verdict: Optional[Any] = None,
    max_fixes: int = 4,
) -> AutofixResult:
    """Apply bounded deterministic autofix to one generated prediction body."""
    meta = sanitized_task_metadata(task)
    rel = str(meta["file"])
    source = str(files[rel])
    return autofix_body(
        task=meta,
        body=str(body or ""),
        source=source,
        check_fn=check_body,
        initial_verdict=initial_verdict,
        max_fixes=int(max_fixes),
    )


def build_symbol_retry_context(
    *,
    task: Mapping[str, Any],
    files: Mapping[str, str],
    diagnostic: Mapping[str, Any],
    tokenizer: Any = None,
    k: int = DEFAULT_K,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    blood_repo: Path = DEFAULT_BLOOD_REPO,
    std_entries: Optional[Sequence[SymbolEntry]] = None,
    std_cache_path: Optional[Path] = DEFAULT_STD_CACHE,
) -> LookupResult:
    """Build deterministic compact ``Relevant Blood API signatures:`` block."""
    meta = sanitized_task_metadata(task)
    index = BloodSymbolIndex.for_task(
        meta,
        files,
        blood_repo=Path(blood_repo),
        std_entries=std_entries,
        std_cache_path=std_cache_path,
    )
    return index.lookup(
        diagnostic, k=int(k), tokenizer=tokenizer, max_tokens=int(max_tokens)
    )


def append_symbol_retry_block(repair_prompt: str, block: str) -> str:
    """Append a SymbolIndex block to an existing non-copying repair prompt."""
    block = str(block or "").strip()
    if not block:
        return str(repair_prompt or "")
    base = str(repair_prompt or "").rstrip()
    return f"{base}\n\n{block}\n"


__all__ = [
    "TASK_METADATA_KEYS",
    "append_symbol_retry_block",
    "build_symbol_retry_context",
    "run_prediction_autofix",
    "sanitized_task_metadata",
]
