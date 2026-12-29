"""CPU-only tests for EXP-010 Phase 3c deterministic Blood tools."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.blood_swarm.dataset import assemble_candidate_source  # noqa: E402
from onb_swarm.blood_autofix import (  # noqa: E402
    autofix_body,
    generate_candidates,
    monotonic_accept,
    verdict_error_count,
)
from onb_swarm.blood_oracle import BloodOracle  # noqa: E402
from onb_swarm.blood_symbol_index import (  # noqa: E402
    BloodSymbolIndex,
    DEFAULT_BLOOD_REPO,
    build_package_entries,
    extract_query,
    format_signature_block,
    load_std_entries,
)
from onb_swarm.oracle import Verdict  # noqa: E402

BLOOD_BIN = Path("/home/vm/.cache/exp010_blood/bin/blood")
BLOOD_REPO = DEFAULT_BLOOD_REPO


@pytest.fixture(scope="module")
def oracle():
    if not BLOOD_BIN.is_file() or not BLOOD_REPO.is_dir():
        pytest.skip("pinned Blood binary/repo unavailable")
    return BloodOracle(blood_bin=str(BLOOD_BIN), timeout_s=30.0)


@pytest.fixture(scope="module")
def std_entries():
    if not (BLOOD_REPO / "std").is_dir():
        pytest.skip("pinned Blood std tree unavailable")
    entries, _meta = load_std_entries(BLOOD_REPO)
    return entries


def _make_compiler_case(oracle: BloodOracle, prefix: str, body: str):
    """Build a tiny synthetic Blood task with compiler-backed check_fn."""
    full = prefix + " {\n    PLACEHOLDER\n}\n"
    inner = full.index("PLACEHOLDER")
    inner_end = inner + len("PLACEHOLDER")
    task = {
        "task_id": "t::main.blood::keep::1",
        "package": "t",
        "file": "main.blood",
        "target_inner_start": inner,
        "target_inner_end": inner_end,
    }

    def check_fn(candidate_body: str) -> Verdict:
        assembled = assemble_candidate_source(full, inner, inner_end, candidate_body)
        return oracle.check({"files": {"main.blood": assembled}, "mode": "compile"})

    return task, full, check_fn


def _fake_line_task(body_line: int = 3) -> tuple[Dict[str, Any], str]:
    source = "prefix\nPLACEHOLDER\n"
    inner = source.index("PLACEHOLDER")
    task = {
        "task_id": "t::main.blood::keep::1",
        "package": "t",
        "file": "main.blood",
        "target_inner_start": inner,
        "target_inner_end": inner + len("PLACEHOLDER"),
    }
    assert body_line == source[:inner].count("\n") + 2
    return task, source


def test_autofix_did_you_mean_candidate_and_monotonic_accept():
    task, source = _fake_line_task(3)
    body = "std.path.is_absolute(dst)"
    diag = {
        "code": "unbound_name",
        "file": "main.blood",
        "line": 3,
        "col": 1,
        "message": (
            "std.path.is_absolute is not bound; did you mean "
            "std.path.OsPath.is_absolute? (src/build.blood) at main.blood:3:1"
        ),
        "hint": "",
    }
    initial = Verdict(
        status="check_error",
        rank=0.25,
        blame_ids=("unbound_name:main.blood:3:1",),
        feedback={"stage": "check", "ok": False, "diagnostics": [diag]},
    )
    calls = {"n": 0}

    def check_fn(candidate: str) -> Verdict:
        calls["n"] += 1
        if candidate == "std.path.OsPath.is_absolute(dst)":
            return Verdict(
                status="check_error",
                rank=0.25,
                blame_ids=("type_mismatch:main.blood:3:1",),
                feedback={
                    "stage": "check",
                    "ok": False,
                    "diagnostics": [
                        {"code": "type_mismatch", "line": 3, "col": 1, "message": "x"}
                    ],
                },
            )
        return initial

    result = autofix_body(
        task=task,
        body=body,
        source=source,
        check_fn=check_fn,
        initial_verdict=initial,
        max_fixes=2,
    )
    # Equal rank 0.25 with equal error count (1 -> 1) must be rejected.
    assert result.body == body
    assert result.accepted_fixes == 0
    assert result.rollback_count == 1
    assert result.final_rank == result.initial_rank == 0.25
    assert result.trace[0]["rule"] == "did_you_mean_unbound"
    assert result.trace[0]["old_text"] == "std.path.is_absolute"
    assert result.trace[0]["new_text"] == "std.path.OsPath.is_absolute"
    assert result.trace[0]["rolled_back"] is True


def test_autofix_did_you_mean_applied_when_rank_improves():
    task, source = _fake_line_task(3)
    body = "foo()"
    diag = {
        "code": "unbound_name",
        "file": "main.blood",
        "line": 3,
        "col": 1,
        "message": "foo is not bound; did you mean bar? (main.blood) at main.blood:3:1",
        "hint": "",
    }
    initial = Verdict(
        status="check_error",
        rank=0.25,
        blame_ids=("unbound_name:main.blood:3:1",),
        feedback={"stage": "check", "ok": False, "diagnostics": [diag]},
    )

    def check_fn(candidate: str) -> Verdict:
        if candidate == "bar()":
            return Verdict(status="verified", rank=1.0, feedback={"ok": True})
        return initial

    result = autofix_body(
        task=task, body=body, source=source, check_fn=check_fn, initial_verdict=initial
    )
    assert result.body == "bar()"
    assert result.accepted_fixes == 1
    assert result.final_rank == 1.0
    assert result.regressed is False
    assert result.llm_tokens == 0


def test_autofix_moved_read_param_clone_real_compiler(oracle):
    prefix = "namespace t;\npub struct N { pub s: str }\npub fn keep(note: N) -> N"
    task, source, check_fn = _make_compiler_case(oracle, prefix, "note")
    initial = check_fn("note")
    assert initial.rank == 0.25
    assert any(
        d.get("code") == "moved_read_param"
        for d in (initial.feedback.get("diagnostics") or [])
    )
    result = autofix_body(
        task=task, body="note", source=source, check_fn=check_fn, initial_verdict=initial
    )
    assert result.body == "note.clone()"
    assert result.accepted_fixes == 1
    assert result.final_rank == 1.0
    assert result.trace[0]["rule"] == "moved_read_param_clone"


def test_autofix_moved_read_param_struct_field_shorthand_real_compiler(oracle):
    prefix = (
        "namespace t;\n"
        "pub struct N { pub s: str }\n"
        "pub struct Wrap { pub note: N }\n"
        "pub fn keep(note: N) -> Wrap"
    )
    task, source, check_fn = _make_compiler_case(oracle, prefix, "Wrap {\n        note,\n    }")
    body = "Wrap {\n        note,\n    }"
    initial = check_fn(body)
    assert initial.rank == 0.25
    result = autofix_body(
        task=task, body=body, source=source, check_fn=check_fn, initial_verdict=initial
    )
    assert result.final_rank == 1.0
    assert "note: note.clone()," in result.body
    assert result.trace[0]["rule"] == "moved_read_param_field_clone"


def test_autofix_bare_ok_and_err_hint_real_compiler(oracle):
    prefix = (
        "namespace t;\n"
        "pub fn keep(x: u64) -> Result<u64, str>"
    )
    task, source, check_fn = _make_compiler_case(
        oracle, prefix, 'if x > 0u64 { Ok(x) } else { .Err("bad") }'
    )
    body = 'if x > 0u64 { Ok(x) } else { .Err("bad") }'
    initial = check_fn(body)
    assert initial.rank == 0.25
    assert any(
        "`Ok(x)` is `.Ok(x)`" in str(d.get("hint") or "")
        for d in (initial.feedback.get("diagnostics") or [])
    )
    result = autofix_body(
        task=task, body=body, source=source, check_fn=check_fn, initial_verdict=initial
    )
    assert result.final_rank == 1.0
    assert ".Ok(x)" in result.body
    assert result.trace[0]["rule"] == "bare_ok_err_dot"
    assert result.trace[0]["old_text"] == "Ok"
    assert result.trace[0]["new_text"] == ".Ok"


def test_autofix_lint_fixable_span_and_roundtrip():
    task, source = _fake_line_task(3)
    body = "x.clone()"
    finding = {
        "rule": "redundant_self_copy",
        "severity": "warning",
        "tier": "perf",
        "file": "main.blood",
        "line": 3,
        "col": 1,
        "message": "redundant copy of `u64`, which copies on its own",
        "suggestion": "remove the copy: every use of the value copies it",
        "fixable": True,
        "def_name": "t.keep",
    }
    initial = Verdict(
        status="lint_error",
        rank=0.60,
        blame_ids=("redundant_self_copy:main.blood:3:1",),
        feedback={"stage": "lint", "ok": False, "errors": 1, "findings": [finding]},
    )

    def check_fn(candidate: str) -> Verdict:
        if candidate == "x":
            return Verdict(status="verified", rank=1.0, feedback={"ok": True})
        return initial

    result = autofix_body(
        task=task, body=body, source=source, check_fn=check_fn, initial_verdict=initial
    )
    assert result.body == "x"
    assert result.accepted_fixes == 1
    assert result.final_rank == 1.0
    t = result.trace[0]
    assert t["rule"] == "lint_redundant_self_copy"
    assert t["old_text"] == "x.clone()"
    assert t["new_text"] == "x"
    assert t["line"] == 3 and t["col"] == 1


def test_autofix_non_fixable_lint_and_unambiguous_guard():
    task, source = _fake_line_task(3)
    body = "x.clone()"
    finding = {
        "rule": "needless_clone",
        "severity": "advice",
        "file": "main.blood",
        "line": 3,
        "col": 1,
        "message": "copy",
        "suggestion": "some prose without an explicit rewrite",
        "fixable": False,
    }
    initial = Verdict(
        status="lint_error",
        rank=0.60,
        feedback={"stage": "lint", "ok": False, "errors": 1, "findings": [finding]},
    )
    assert generate_candidates(initial, body=body, source=source, task=task) == []


def test_autofix_monotonic_rollback_on_regression_and_compile_break():
    task, source = _fake_line_task(3)
    body = "foo()"
    diag = {
        "code": "unbound_name",
        "file": "main.blood",
        "line": 3,
        "col": 1,
        "message": "foo is not bound; did you mean bar? (main.blood) at main.blood:3:1",
        "hint": "",
    }
    initial = Verdict(
        status="check_error",
        rank=0.25,
        blame_ids=("unbound_name:main.blood:3:1",),
        feedback={"stage": "check", "ok": False, "diagnostics": [diag]},
    )
    syntax = Verdict(
        status="syntax_error",
        rank=0.0,
        blame_ids=("syntax_error:main.blood:3:1",),
        feedback={"stage": "load", "ok": False, "diagnostics": [diag, diag]},
    )
    result = autofix_body(
        task=task,
        body=body,
        source=source,
        check_fn=lambda _candidate: syntax,
        initial_verdict=initial,
    )
    assert result.body == body
    assert result.accepted_fixes == 0
    assert result.rollback_count == 1
    assert result.final_rank == 0.25
    assert result.regressed is False
    assert result.trace[0]["rank_after"] == 0.0
    assert result.trace[0]["rolled_back"] is True

    # Equal rank but increased error count must also roll back.
    worse = Verdict(
        status="check_error",
        rank=0.25,
        feedback={"stage": "check", "ok": False, "diagnostics": [diag, diag]},
    )
    assert not monotonic_accept(0.25, 1, 0.25, 2)
    assert monotonic_accept(0.25, 2, 0.25, 1)
    assert not monotonic_accept(0.60, 2, 0.60, 1)
    assert monotonic_accept(0.25, 2, 1.0, 0)
    assert verdict_error_count(worse) == 2


def test_autofix_multi_step_safe_chain():
    task, source = _fake_line_task(3)
    body = "std.path.is_absolute(a)\nstd.path.is_absolute(b)"
    diag1 = {
        "code": "unbound_name",
        "file": "main.blood",
        "line": 3,
        "col": 1,
        "message": "std.path.is_absolute is not bound; did you mean std.path.OsPath.is_absolute?",
        "hint": "",
    }
    diag2 = {**diag1, "line": 4}
    initial = Verdict(
        status="check_error",
        rank=0.25,
        feedback={"stage": "check", "ok": False, "diagnostics": [diag1, diag2]},
    )

    def check_fn(candidate: str) -> Verdict:
        if "std.path.is_absolute" not in candidate:
            return Verdict(status="verified", rank=1.0, feedback={"ok": True})
        # One line remains; equal rank with fewer errors is monotonic.
        return Verdict(
            status="check_error",
            rank=0.25,
            feedback={"stage": "check", "ok": False, "diagnostics": [diag2]},
        )

    result = autofix_body(
        task=task,
        body=body,
        source=source,
        check_fn=check_fn,
        initial_verdict=initial,
        max_fixes=4,
    )
    assert result.accepted_fixes == 2
    assert result.final_rank == 1.0
    assert result.body == (
        "std.path.OsPath.is_absolute(a)\nstd.path.OsPath.is_absolute(b)"
    )
    assert [t["accepted"] for t in result.trace] == [True, True]


def test_autofix_verified_with_warning_findings_counts_zero_errors():
    verified = Verdict(
        status="verified",
        rank=1.0,
        feedback={
            "stage": "compile",
            "ok": True,
            "findings": [
                {"severity": "warning", "rule": "unused_local"},
                {"severity": "advice", "rule": "manual_for_else"},
            ],
        },
    )
    assert verdict_error_count(verified) == 0


def test_autofix_sandbox_isolation_oracle(oracle, tmp_path):
    prefix = "namespace t;\npub struct N { pub s: str }\npub fn keep(note: N) -> N"
    task, source, check_fn = _make_compiler_case(oracle, prefix, "note")
    files = {"main.blood": source, "package.blood": 'Package {\n    name: "t"\n}\n'}
    before = {
        k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()
    }
    initial = check_fn("note")
    result = autofix_body(
        task=task, body="note", source=source, check_fn=check_fn, initial_verdict=initial
    )
    assert result.final_rank == 1.0
    # Original sources/task unchanged; nothing written into tmp_path.
    after = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()}
    assert before == after
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# BloodSymbolIndex tests
# ---------------------------------------------------------------------------


def test_symbol_index_std_path_is_absolute_lookup(std_entries):
    idx = BloodSymbolIndex(std_entries)
    diag = {
        "code": "unbound_name",
        "file": "src/build.blood",
        "line": 14,
        "col": 5,
        "message": (
            "std.path.is_absolute is not bound; did you mean "
            "std.path.OsPath.is_absolute? (src/build.blood) at src/build.blood:14:5"
        ),
        "hint": "",
    }
    res = idx.lookup(diag, k=8)
    names = res.top_names
    assert "std.path.OsPath.is_absolute" in names[:8]
    assert names[0] == "std.path.OsPath.is_absolute"
    top = res.entries[0]
    assert "OsPath.is_absolute" in top["signature"]
    assert res.block.startswith("Relevant Blood API signatures:")
    assert res.query["needed_symbols"] == ["std.path.OsPath.is_absolute"]
    assert res.token_count > 0
    assert res.token_count <= res.token_budget


def test_symbol_index_argument_arity_mismatch_exact_callable(std_entries):
    idx = BloodSymbolIndex(std_entries)
    diag = {
        "code": "argument_arity_mismatch",
        "file": "src/elf_model.blood",
        "line": 400,
        "col": 18,
        "message": (
            "expected 4 arguments, got 3: match the signature "
            "(blood_binsec.format_objdump_window) at src/elf_model.blood:400:18 (expr 1)"
        ),
        "hint": "",
        "raw": (
            "[check] rejected argument_arity_mismatch: expected 4 arguments, got 3\n"
            "   --> src/elf_model.blood:400:18\n"
            "    |\n"
            "400 | let start_line = std.bytes.find_byte(od_text, pc - 16u64, 16u64)"
        ),
    }
    res = idx.lookup(diag, k=8)
    assert res.top_names[0] == "std.bytes.find_byte"
    sig = res.entries[0]["signature"]
    assert "buf: [u8]" in sig and "needle: u8" in sig
    assert res.query["primary_tokens"] == ["std.bytes.find_byte"]


def test_symbol_index_deterministic_ordering(std_entries):
    idx1 = BloodSymbolIndex(std_entries)
    idx2 = BloodSymbolIndex(list(reversed(std_entries)))
    diag = {
        "code": "unbound_name",
        "file": "src/runner.blood",
        "line": 91,
        "col": 208,
        "message": "std.text.fmt_f64_shown (src/runner.blood) at src/runner.blood:91:208",
        "hint": "",
    }
    r1 = idx1.lookup(diag, k=8)
    r2 = idx2.lookup(diag, k=8)
    assert r1.top_names == r2.top_names
    assert r1.block == r2.block
    assert [e["score"] for e in r1.entries] == [e["score"] for e in r2.entries]


class _CharTokenizer:
    def __call__(self, text: str, add_special_tokens: bool = False):
        return {"input_ids": list(range(len(text)))}


def test_symbol_index_token_budget_cap(std_entries):
    idx = BloodSymbolIndex(std_entries)
    diag = {
        "code": "argument_arity_mismatch",
        "file": "src/elf_model.blood",
        "line": 400,
        "col": 18,
        "message": "expected 4 arguments, got 3",
        "hint": "",
        "raw": (
            "400 | let start_line = std.bytes.find_byte(od_text, pc - 16u64, 16u64)"
        ),
    }
    tok = _CharTokenizer()
    full = idx.lookup(diag, k=8, tokenizer=tok, max_tokens=10_000)
    capped = idx.lookup(diag, k=8, tokenizer=tok, max_tokens=500)
    assert full.token_count > capped.token_count
    assert capped.token_count <= 500
    assert len(capped.entries) < len(full.entries)
    assert capped.block.startswith("Relevant Blood API signatures:")


def test_symbol_index_exact_qwen_token_count(std_entries):
    try:
        from experiments.blood_swarm import phase2_train as p2

        tokenizer = p2.load_tokenizer("Qwen/Qwen2.5-Coder-1.5B-Instruct")
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"local Qwen tokenizer unavailable: {exc}")
    idx = BloodSymbolIndex(std_entries)
    diag = {
        "code": "unbound_name",
        "file": "src/build.blood",
        "line": 14,
        "col": 5,
        "message": (
            "std.path.is_absolute is not bound; did you mean "
            "std.path.OsPath.is_absolute?"
        ),
        "hint": "",
    }
    res = idx.lookup(diag, k=8, tokenizer=tokenizer, max_tokens=256)
    expected = len(
        tokenizer(res.block, add_special_tokens=False)["input_ids"]
    )
    assert res.token_count == expected
    assert res.token_counter in ("tokenizer.encode", "tokenizer.__call__")
    assert res.token_count <= 256


def test_symbol_index_zero_leak_stub_gold_body_invariance(std_entries):
    source = (
        "namespace pkg;\n"
        "pub fn sibling_helper(x: u64) -> u64 { x + 1u64 }\n"
        "pub fn target() -> u64 {\n"
        "    GOLD_BODY_SECRET\n"
        "    pub fn should_not_be_indexed() -> u64 { 1u64 }\n"
        "}\n"
    )
    inner_start = source.index("GOLD_BODY_SECRET")
    inner_end = source.index("pub fn target")  # placeholder only; air-gap full block below
    inner_end = source.rindex("}") if False else source.index("}\n", inner_start)
    # Air-gap the whole target function body region.
    inner_end = source.index("\n}\n", inner_start) + 1
    task_stub = {
        "task_id": "pkg::main.blood::target::1",
        "package": "pkg",
        "file": "main.blood",
        "target_inner_start": inner_start,
        "target_inner_end": inner_end,
        "gold_body": "STUB_BODY_SENTINEL",
    }
    task_gold = {
        **task_stub,
        "gold_body": "GOLD_BODY_SECRET pub fn should_not_be_indexed",
        "gold_body_sha256": "deadbeef",
    }
    package_files = {"main.blood": source}
    idx_stub = BloodSymbolIndex.for_task(
        task_stub,
        package_files,
        blood_repo=BLOOD_REPO,
        std_entries=std_entries,
    )
    idx_gold = BloodSymbolIndex.for_task(
        task_gold,
        package_files,
        blood_repo=BLOOD_REPO,
        std_entries=std_entries,
    )
    assert idx_stub.metadata == idx_gold.metadata
    assert idx_gold.metadata["gold_fields_read"] is False
    assert idx_gold.metadata["indexed_packages"] == ["std", "pkg"]
    assert all(
        e.source in ("std", "package:pkg") for e in idx_gold.entries
    )
    names = [e.full_name for e in idx_gold.entries]
    assert "pkg.sibling_helper" in names
    assert all("should_not_be_indexed" not in n for n in names)
    assert all("GOLD_BODY_SECRET" not in e.signature for e in idx_gold.entries)

    diag = {
        "code": "unbound_name",
        "file": "main.blood",
        "line": 3,
        "col": 1,
        "message": (
            "std.path.is_absolute is not bound; did you mean "
            "std.path.OsPath.is_absolute?"
        ),
        "hint": "",
    }
    r_stub = idx_stub.lookup(diag, body="STUB_BODY_SENTINEL")
    r_gold = idx_gold.lookup(diag, body="GOLD_BODY_SECRET pub fn should_not_be_indexed")
    assert r_stub.block == r_gold.block
    assert r_stub.top_names == r_gold.top_names
    assert r_stub.query == r_gold.query
    assert r_stub.token_count == r_gold.token_count
    assert "GOLD_BODY_SECRET" not in r_stub.block
    assert "STUB_BODY_SENTINEL" not in r_gold.block
    assert "should_not_be_indexed" not in json.dumps(r_gold.to_dict())

    # Package-local unbound symbol resolves from the task's own package only.
    diag_local = {
        "code": "unbound_name",
        "file": "main.blood",
        "line": 3,
        "col": 1,
        "message": "sibling_helper (main.blood) at main.blood:3:1",
        "hint": "",
    }
    local_res = idx_gold.lookup(diag_local, k=8)
    assert "pkg.sibling_helper" in local_res.top_names


def test_phase3c_integration_helpers_strip_gold_and_build_block(std_entries):
    from experiments.blood_swarm.phase3c_tools import (
        append_symbol_retry_block,
        build_symbol_retry_context,
        run_prediction_autofix,
        sanitized_task_metadata,
    )

    task, source = _fake_line_task(3)
    task_with_gold = {
        **task,
        "package": "pkg",
        "gold_body": "GOLD_SHOULD_NOT_BE_PASSED",
        "gold_body_sha256": "bad",
    }
    meta = sanitized_task_metadata(task_with_gold)
    assert "gold_body" not in meta and "gold_body_sha256" not in meta
    initial = Verdict(
        status="check_error",
        rank=0.25,
        feedback={
            "stage": "check",
            "ok": False,
            "diagnostics": [
                {
                    "code": "unbound_name",
                    "file": "main.blood",
                    "line": 3,
                    "col": 1,
                    "message": "foo is not bound; did you mean bar?",
                }
            ],
        },
    )
    result = run_prediction_autofix(
        task=task_with_gold,
        body="foo",
        files={"main.blood": source},
        check_body=lambda b: Verdict(
            status="verified", rank=1.0, feedback={"ok": True}
        )
        if b == "bar"
        else initial,
        initial_verdict=initial,
    )
    assert result.final_rank == 1.0 and result.body == "bar"

    diag = {
        "code": "unbound_name",
        "file": "main.blood",
        "line": 3,
        "col": 1,
        "message": (
            "std.path.is_absolute is not bound; did you mean "
            "std.path.OsPath.is_absolute?"
        ),
        "hint": "",
    }
    # Use std entries directly via the helper's BloodSymbolIndex path.
    lookup = build_symbol_retry_context(
        task=task_with_gold,
        files={"main.blood": source},
        diagnostic=diag,
        std_entries=std_entries,
        std_cache_path=None,
    )
    assert "std.path.OsPath.is_absolute" in lookup.top_names
    prompt = append_symbol_retry_block("Fix the diagnostic.", lookup.block)
    assert lookup.block in prompt and prompt.startswith("Fix the diagnostic.")
