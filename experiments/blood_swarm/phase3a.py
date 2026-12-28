"""EXP-010 Phase 3a: non-cheating helper-signature context and repair prompts.

This module is shared by the local CPU context builder/tests and the bounded
Kaggle T4x2 zero-training evaluation kernel.

Strict non-cheating rule
------------------------
The helper-signature selector only reads a whitelisted task metadata dict
(``task_id``/``package``/``file``/``target_name``/``target_start``/``prompt``)
and the pinned Blood package source files.  It NEVER reads, parses, hashes or
references ``gold_body`` (or any target function body).  Same-file helper
declarations are only collected from the source file with the target function's
own item excluded; sibling declarations are emitted as signatures/types only
(function bodies are never emitted).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:  # local repo layout
    from experiments.blood_swarm.dataset import (  # type: ignore
        is_test_file,
        parse_top_level_items,
    )
except Exception:  # Kaggle dataset layout (top-level modules)
    from dataset import is_test_file, parse_top_level_items  # type: ignore

EXPECTED_DEV_SHA256 = "10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2"
EXPECTED_TEST_SHA256 = "f04ae1480efd1c35a784f451e78ecbebaebb68aa5f7a96ce9e1901f006415d61"
BLOOD_REPO_COMMIT = "427981f4d5a53da52eaa1f70b75170bd23c2de46"
BLOOD_TARBALL_SHA256 = "0c5e90877eda2a174500dbe02f37b35b0c5e771a7e60919b3eb42cb517fd7e84"
BLOOD_BIN_SHA256 = "1b4f8035447afe307ce1c48239579948ddab8b0014e09f44661e7eafd63192de"
ARM_A_ADAPTER_SHA256 = "3f0fdb48dd6f67af0af56038a9da62af697257e11f45e54dac7a1839354570b0"
ARM_B_ADAPTER_SHA256 = "99e84ac4d18781a6016ef9e33258f8016c1508a3a9332c5bd57a61ee91d488a4"

RICH_EXTRA_TOKEN_CAP = 1500
RICH_PROMPT_TOKEN_CAP = 3200
RICH_SECTION_HEADER = "Package helper signatures (signatures only; bodies omitted):"
REPAIR_TEMPERATURE = 0.3
REPAIR_TOP_P = 0.95
PASS1_MAX_NEW_TOKENS = 1024
MAX_RETRIES = 2

DECL_KINDS = (
    "fn",
    "const",
    "type",
    "struct",
    "enum",
    "trait",
    "extern",
    "service",
    "layer",
)

# Whitelisted metadata keys: gold_body / gold_body_sha256 are intentionally
# absent.  A task dict containing gold_body is accepted, but only these fields
# can ever be read by the selector.
_SELECTOR_META_KEYS = (
    "task_id",
    "package",
    "file",
    "target_name",
    "target_start",
    "target_inner_start",
    "target_inner_end",
    "target_signature",
    "mode",
    "prompt",
)

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def selector_meta(task: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the selector's whitelisted view of a task (never gold fields)."""
    return {k: task[k] for k in _SELECTOR_META_KEYS if k in task}


def compact_signature(item: Any, text: str) -> str:
    """Compact declaration: signature/type only; fn bodies are always elided."""
    if item.kind == "fn":
        # `item.signature` ends at the body-opening brace and still includes
        # needs/fails/ensures clauses; no body text can be included.
        return _collapse_ws(item.signature) + " { ... }"
    if item.kind == "const":
        raw = _collapse_ws(text[item.decl_start:item.end])
        return raw if len(raw) <= 300 else raw[:280] + " ..."
    if item.kind in ("struct", "enum"):
        raw = _collapse_ws(text[item.decl_start:item.end])
        return raw if len(raw) <= 500 else raw[:480] + " ..."
    if item.brace_open >= 0:
        head = text[item.decl_start:item.brace_open].rstrip()
    else:
        head = text[item.decl_start:item.end].rstrip()
    return _collapse_ws(head) + " { ... }"


@lru_cache(maxsize=256)
def _parse_items_cached(text: str) -> Tuple[Any, ...]:
    return tuple(parse_top_level_items(text))


def compute_package_file_centrality(
    package_files: Mapping[str, str],
    parsed: Optional[Mapping[str, Sequence[Any]]] = None,
) -> Dict[str, int]:
    """Non-cheating file relevance: cross-file package reference centrality.

    For every declaration name in a source file, count how many *other* files
    in the same package mention that identifier.  Files that define widely
    reused package helpers rank first.  Uses package sources only.
    """
    if parsed is None:
        parsed = {rel: _parse_items_cached(text) for rel, text in package_files.items()}
    tokens_by_file = {
        rel: set(_IDENT_RE.findall(text)) for rel, text in package_files.items()
    }
    scores: Dict[str, int] = {rel: 0 for rel in package_files}
    for rel, items in parsed.items():
        names = {
            item.name.split(".")[-1]
            for item in items
            if item.kind in DECL_KINDS and item.name
        }
        for nm in names:
            scores[rel] += sum(
                1
                for orel, toks in tokens_by_file.items()
                if orel != rel and nm in toks
            )
    return scores


def _find_target_item(items: Sequence[Any], target_name: str, target_start: int) -> Optional[Any]:
    for item in items:
        if item.kind != "fn":
            continue
        if int(item.decl_start) == int(target_start):
            return item
    for item in items:
        if item.kind != "fn":
            continue
        if item.name == target_name and int(item.decl_start) <= int(target_start) <= int(item.end):
            return item
    for item in items:
        if item.kind == "fn" and item.name == target_name:
            return item
    return None


def _make_rich_prompt(base_prompt: str, section: str) -> str:
    if not section:
        return base_prompt
    block = "\n\n" + section
    marker = "\n\nTarget function length:"
    idx = base_prompt.rfind(marker)
    if idx >= 0:
        return base_prompt[:idx] + block + base_prompt[idx:]
    return base_prompt + block


def select_helper_signatures(
    task: Mapping[str, Any],
    package_files: Mapping[str, str],
    tokenizer: Any,
    *,
    max_extra_tokens: int = RICH_EXTRA_TOKEN_CAP,
    max_prompt_tokens: int = RICH_PROMPT_TOKEN_CAP,
) -> Dict[str, Any]:
    """Build a non-cheating rich prompt with compact package helper signatures.

    Reads only whitelisted task metadata + package sources.  The target
    function body region in the target source file is blanked out *before*
    parsing, and the target item is excluded, so no target body text can be
    read/inspected/output.  Replacing the target's gold body with anything has
    zero effect on this function.
    """
    meta = selector_meta(task)
    base_prompt = str(meta.get("prompt") or "")
    target_file = str(meta["file"])
    target_name = str(meta["target_name"])
    target_start = int(meta.get("target_start") or 0)
    target_inner_start = int(meta.get("target_inner_start") or 0)
    target_inner_end = int(meta.get("target_inner_end") or 0)

    if target_file not in package_files:
        raise KeyError(f"target file {target_file!r} not in package files")

    def n_tokens(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    # Air-gap the target function body in the target file before any parsing
    # or centrality scoring.  Offsets/length are preserved so item offsets and
    # signature locations remain identical.
    raw_target_text = package_files[target_file]
    if (
        target_inner_start > 0
        and target_inner_end > target_inner_start
        and target_inner_end <= len(raw_target_text)
    ):
        redacted_target_text = (
            raw_target_text[:target_inner_start]
            + " " * (target_inner_end - target_inner_start)
            + raw_target_text[target_inner_end:]
        )
    else:
        redacted_target_text = raw_target_text
    task_files: Dict[str, str] = dict(package_files)
    task_files[target_file] = redacted_target_text

    parsed = {rel: _parse_items_cached(text) for rel, text in task_files.items()}
    base_tokens = n_tokens(base_prompt)
    target_item = _find_target_item(parsed[target_file], target_name, target_start)
    target_id = id(target_item) if target_item is not None else None

    # 1) Same-file declarations (excluding the target function item/body).
    same_file: List[Dict[str, Any]] = []
    for item in parsed[target_file]:
        if item.kind not in DECL_KINDS:
            continue
        if target_id is not None and id(item) == target_id:
            continue
        sig = compact_signature(item, task_files[target_file])
        if not sig:
            continue
        in_base = bool(item.name and re.search(r"\b" + re.escape(item.name) + r"\b", base_prompt))
        same_file.append(
            {
                "file": target_file,
                "name": item.name,
                "kind": item.kind,
                "signature": sig,
                "source": "target_file",
                "already_in_base_prompt": in_base,
                "added_to_section": False,
            }
        )

    # 2) Sibling non-test package modules ranked by non-cheating centrality
    # (computed on the same air-gapped task files; no target body text).
    centrality = compute_package_file_centrality(task_files, parsed)
    sibling_rels = [
        rel
        for rel in task_files
        if rel != target_file and not is_test_file(Path(rel), task_files[rel])
    ]
    sibling_rels.sort(key=lambda rel: (-int(centrality.get(rel, 0)), rel))
    norm_base = _collapse_ws(base_prompt)
    seen_sigs = set()
    by_file: "OrderedDict[str, List[str]]" = OrderedDict()
    selected_sibling: List[Dict[str, Any]] = []
    skipped_duplicate = 0
    skipped_cap = 0
    truncated = False

    def build_section() -> str:
        if not by_file:
            return ""
        parts = [RICH_SECTION_HEADER]
        for rel, sigs in by_file.items():
            parts.append(f"// {rel}")
            parts.extend(sigs)
        return "\n".join(parts)

    # Running exact-ish budget using cached per-signature token counts; the
    # final full section/prompt is tokenized exactly once and trimmed if BPE
    # boundary merges push it over the cap.
    running_est = n_tokens(RICH_SECTION_HEADER) if sibling_rels else 0
    file_header_tokens: Dict[str, int] = {}
    sig_token_cache: Dict[str, int] = {}
    limit_extra = int(max_extra_tokens)
    limit_prompt = int(max_prompt_tokens)

    for rel in sibling_rels:
        stext = task_files[rel]
        for item in parsed[rel]:
            if item.kind not in DECL_KINDS:
                continue
            sig = compact_signature(item, stext)
            if not sig:
                continue
            norm_sig = _collapse_ws(sig)
            if norm_sig in norm_base or norm_sig in seen_sigs:
                skipped_duplicate += 1
                continue
            sig_tok = sig_token_cache.get(norm_sig)
            if sig_tok is None:
                sig_tok = n_tokens(sig)
                sig_token_cache[norm_sig] = sig_tok
            is_new_file = rel not in by_file
            header_tok = 0
            if is_new_file:
                header_tok = file_header_tokens.get(rel)
                if header_tok is None:
                    header_tok = n_tokens("// " + rel)
                    file_header_tokens[rel] = header_tok
            cost = sig_tok + 1 + header_tok
            if running_est + cost > limit_extra or base_tokens + running_est + cost > limit_prompt:
                skipped_cap += 1
                truncated = True
                continue
            by_file.setdefault(rel, []).append(sig)
            seen_sigs.add(norm_sig)
            running_est += cost
            selected_sibling.append(
                {
                    "file": rel,
                    "name": item.name,
                    "kind": item.kind,
                    "signature": sig,
                    "source": "sibling_package_module",
                    "added_to_section": True,
                    "tokens": sig_tok,
                }
            )

    # Exact final cap check; pop tail declarations if needed.
    while True:
        section = build_section()
        section_tokens = n_tokens(section) if section else 0
        rich_prompt = _make_rich_prompt(base_prompt, section)
        rich_tokens = n_tokens(rich_prompt)
        if section_tokens <= limit_extra and rich_tokens <= limit_prompt:
            break
        if not selected_sibling:
            break
        rec = selected_sibling.pop()
        rel_pop = rec["file"]
        by_file[rel_pop].pop()
        if not by_file[rel_pop]:
            del by_file[rel_pop]
        skipped_cap += 1
        truncated = True
    section = build_section()
    rich_prompt = _make_rich_prompt(base_prompt, section)
    rich_tokens = n_tokens(rich_prompt)
    section_tokens = n_tokens(section) if section else 0
    return {
        "task_id": meta.get("task_id"),
        "rich_prompt": rich_prompt,
        "helper_section": section,
        "base_prompt_tokens": int(base_tokens),
        "helper_section_tokens": int(section_tokens),
        "rich_prompt_tokens": int(rich_tokens),
        "selected_same_file": same_file,
        "selected_sibling": selected_sibling,
        "selected_same_file_count": len(same_file),
        "selected_sibling_count": len(selected_sibling),
        "selected_sibling_files": list(by_file.keys()),
        "skipped_duplicate_decls": skipped_duplicate,
        "skipped_by_cap_decls": skipped_cap,
        "section_truncated_by_cap": bool(truncated),
        "centrality_ranking": [
            {"file": rel, "score": int(centrality.get(rel, 0))} for rel in sibling_rels
        ],
        "max_extra_tokens": int(max_extra_tokens),
        "max_prompt_tokens": int(max_prompt_tokens),
    }


def build_rich_task_row(
    task: Mapping[str, Any],
    package_files: Mapping[str, str],
    tokenizer: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (dev_rich_ctx row without gold, selector metadata)."""
    meta = selector_meta(task)
    result = select_helper_signatures(
        meta,
        package_files,
        tokenizer,
    )
    row = {
        "schema": "onb.blood_phase3a.rich_task.v1",
        "task_id": meta.get("task_id"),
        "package": meta.get("package"),
        "file": meta.get("file"),
        "target_name": meta.get("target_name"),
        "target_start": meta.get("target_start"),
        "target_signature": meta.get("target_signature"),
        "target_inner_start": task.get("target_inner_start"),
        "target_inner_end": task.get("target_inner_end"),
        "target_lines": task.get("target_lines"),
        "mode": task.get("mode"),
        "test_names": list(task.get("test_names") or []),
        "namespace": task.get("namespace"),
        "file_sha256": task.get("file_sha256"),
        "split": task.get("split"),
        "base_prompt": str(meta.get("prompt") or ""),
        "prompt": result["rich_prompt"],
        "base_prompt_tokens": int(result["base_prompt_tokens"]),
        "prompt_tokens": int(result["rich_prompt_tokens"]),
        "helper_section_tokens": int(result["helper_section_tokens"]),
        "helper_context": {
            "selected_same_file_count": result["selected_same_file_count"],
            "selected_sibling_count": result["selected_sibling_count"],
            "selected_sibling_files": result["selected_sibling_files"],
            "selected_sibling": result["selected_sibling"],
            "skipped_duplicate_decls": result["skipped_duplicate_decls"],
            "skipped_by_cap_decls": result["skipped_by_cap_decls"],
            "section_truncated_by_cap": result["section_truncated_by_cap"],
        },
    }
    return row, result


def find_target_body_leaks(rich_prompt: str, gold_body: str) -> List[str]:
    """Post-hoc audit only: detect any target-body leak into the rich prompt."""
    leaks: List[str] = []
    norm_prompt = _collapse_ws(rich_prompt)
    norm_gold = _collapse_ws(gold_body)
    if len(norm_gold) >= 16 and norm_gold in norm_prompt:
        leaks.append("full_normalized_gold_body")
    for line in str(gold_body or "").splitlines():
        stripped = line.strip()
        if len(stripped) < 24:
            continue
        if stripped in rich_prompt or _collapse_ws(stripped) in norm_prompt:
            leaks.append("gold_line:" + stripped[:100])
    return leaks


# ---------------------------------------------------------------------------
# Repair prompt / extraction helpers
# ---------------------------------------------------------------------------


def extract_body(raw_text: str, task: Mapping[str, Any]) -> str:
    """Best-effort extraction of body statements from a raw model response."""
    value = str(raw_text or "").strip()
    match = re.search(r"```(?:[A-Za-z0-9_+-]+)?\s*\n(.*?)```", value, re.S)
    if match:
        value = match.group(1).strip()
    elif value.startswith("```"):
        lines = value.splitlines()
        value = "\n".join(
            lines[1:-1] if lines and lines[-1].strip().startswith("```") else lines[1:]
        ).strip()
    if not value:
        return ""
    target_tail = str(task["target_name"]).split(".")[-1]

    def matching_brace(text: str, open_idx: int) -> int:
        depth = 0
        in_str: Optional[str] = None
        esc = False
        line_comment = False
        i = open_idx
        while i < len(text):
            c = text[i]
            nx = text[i + 1] if i + 1 < len(text) else ""
            if line_comment:
                if c == "\n":
                    line_comment = False
                i += 1
                continue
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == in_str:
                    in_str = None
                i += 1
                continue
            if c == "/" and nx == "/":
                line_comment = True
                i += 2
                continue
            if c in ('"', "'"):
                in_str = c
                i += 1
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return i
            i += 1
        return -1

    fn_match = re.search(rf"\bfn\s+{re.escape(target_tail)}\b", value)
    if fn_match:
        pos = fn_match.end()
        while True:
            brace = value.find("{", pos)
            if brace < 0:
                break
            chunk = value[max(fn_match.end(), brace - 40):brace]
            word_match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", chunk)
            word = word_match.group(1) if word_match else ""
            close = matching_brace(value, brace)
            if close < 0:
                break
            if word in ("needs", "fails", "ensures"):
                pos = close + 1
                continue
            value = value[brace + 1:close]
            break
    stripped = value.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        close = matching_brace(stripped, 0)
        if close == len(stripped) - 1:
            stripped = stripped[1:-1]
    return stripped.strip("\n")


def verdict_summary(verdict: Any, *, max_items: int = 3) -> Dict[str, Any]:
    """Compact structured summary of a BloodOracle verdict for retry prompts."""
    fb = dict(getattr(verdict, "feedback", {}) or {})
    blame = [str(x) for x in (getattr(verdict, "blame_ids", ()) or ())]
    entries: List[Dict[str, Any]] = []
    for diag in (fb.get("diagnostics") or [])[:max_items]:
        if not isinstance(diag, Mapping):
            continue
        code = str(diag.get("code") or "diagnostic")
        file_name = str(diag.get("file") or "")
        line = int(diag.get("line") or 0)
        col = int(diag.get("col") or 0)
        bid = (
            f"{code}:{file_name}:{line}:{col}"
            if file_name and line
            else (f"{code}:{file_name}" if file_name else code)
        )
        entries.append(
            {
                "kind": "diagnostic",
                "blame_id": bid,
                "location": f"{file_name}:{line}:{col}" if file_name else "",
                "file": file_name,
                "line": line,
                "col": col,
                "code": code,
                "message": str(diag.get("message") or ""),
                "hint": str(diag.get("hint") or ""),
            }
        )
    for failure in (fb.get("failures") or [])[:max_items]:
        if not isinstance(failure, Mapping):
            continue
        test_name = str(failure.get("test") or "test")
        code = str(failure.get("code") or "test_failed")
        bid = next(
            (b for b in blame if b.startswith(f"test:{test_name}:")),
            f"test:{test_name}:{code}",
        )
        entries.append(
            {
                "kind": "failure",
                "blame_id": bid,
                "location": "",
                "test": test_name,
                "code": code,
                "message": str(failure.get("detail") or code),
                "stop": str(failure.get("stop") or ""),
                "hint": "",
            }
        )
    for finding in (fb.get("findings") or [])[:max_items]:
        if not isinstance(finding, Mapping):
            continue
        rule = str(finding.get("rule") or "lint")
        file_name = str(finding.get("file") or "")
        line = int(finding.get("line") or 0)
        col = int(finding.get("col") or 0)
        bid = f"{rule}:{file_name}:{line}:{col}" if file_name and line else rule
        entries.append(
            {
                "kind": "lint",
                "blame_id": bid,
                "location": f"{file_name}:{line}:{col}" if file_name else "",
                "code": rule,
                "message": str(finding.get("message") or ""),
                "hint": str(finding.get("suggestion") or ""),
            }
        )
    if not entries:
        err = str(fb.get("error") or fb.get("message") or "validation failed")
        entries.append(
            {
                "kind": "diagnostic",
                "blame_id": blame[0] if blame else "blood_oracle",
                "location": "",
                "code": "blood_oracle",
                "message": err,
                "hint": "",
            }
        )
    entries = entries[:max_items]
    n_blocking = max(len(entries), len(blame))
    first_blame = blame[0] if blame else entries[0]["blame_id"]
    status = str(getattr(verdict, "status", "failed"))
    rank = float(getattr(verdict, "rank", 0.0))
    summary = (
        f"status `{status}`, rank {rank:.2f}, {n_blocking} blocking issue(s); "
        f"first blame_id `{first_blame}`"
    )
    lines = [
        "Repair attempt — the previous completion failed BloodOracle validation.",
        f"Previous error summary: {summary}.",
        f"Exact blame_id(s): {', '.join(blame[:max_items]) if blame else entries[0]['blame_id']}",
        "Blocking issue(s):",
    ]
    for idx, e in enumerate(entries, 1):
        lines.append(f"{idx}. blame_id: {e['blame_id']}")
        if e.get("location"):
            lines.append(f"   location: {e['location']}")
        if e.get("test"):
            lines.append(f"   test: {e['test']}")
        lines.append(f"   code: {e['code']}")
        lines.append(f"   message: {e['message']}")
        lines.append(f"   blood hint: {e.get('hint') or '(none)'}")
    lines.extend(
        [
            "Fix ONLY the reported issue(s). Return ONLY the complete corrected body statements "
            "(no outer braces, no function signature, no markdown fences). Do not repeat the "
            "previous mistake.",
        ]
    )
    return {
        "summary_line": summary,
        "blame_ids": blame[:max_items],
        "entries": entries,
        "prompt_block": "\n".join(lines),
    }


def build_repair_prompt(rich_prompt: str, verdict: Any, *, retry_index: int) -> Tuple[str, Dict[str, Any]]:
    """Non-copying retry prompt: diagnostics only, never the previous bad code."""
    summary = verdict_summary(verdict)
    prompt = (
        f"{rich_prompt}\n\n"
        f"Repair round {int(retry_index)}:\n{summary['prompt_block']}"
    )
    return prompt, summary


__all__ = [
    "EXPECTED_DEV_SHA256",
    "EXPECTED_TEST_SHA256",
    "BLOOD_REPO_COMMIT",
    "RICH_EXTRA_TOKEN_CAP",
    "RICH_PROMPT_TOKEN_CAP",
    "REPAIR_TEMPERATURE",
    "REPAIR_TOP_P",
    "PASS1_MAX_NEW_TOKENS",
    "MAX_RETRIES",
    "selector_meta",
    "compact_signature",
    "compute_package_file_centrality",
    "select_helper_signatures",
    "build_rich_task_row",
    "find_target_body_leaks",
    "extract_body",
    "verdict_summary",
    "build_repair_prompt",
]
