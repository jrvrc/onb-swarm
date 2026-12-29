"""CPU-only contract tests for EXP-010 Phase 3a rich context + repair prompts."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.blood_swarm import phase3a  # noqa: E402
from experiments.blood_swarm.dataset import (  # noqa: E402
    package_sandbox_files,
    sha256_file,
)

BLOOD_REPO = Path("/home/vm/.cache/exp010_blood/blood")
DEV_PATH = REPO_ROOT / "experiments/blood_swarm/data/dev.jsonl"
TEST_PATH = REPO_ROOT / "experiments/blood_swarm/data/test.jsonl"
DEV_RICH_PATH = REPO_ROOT / "experiments/blood_swarm/data/dev_rich_ctx.jsonl"
AUDIT_PATH = REPO_ROOT / "experiments/blood_swarm/artifacts/phase3a_context_audit.json"


def _load_dev_rows():
    if not DEV_PATH.is_file():
        pytest.skip("sealed dev.jsonl not present")
    return [json.loads(l) for l in DEV_PATH.read_text().splitlines() if l.strip()]


@pytest.fixture(scope="module")
def tokenizer():
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct")
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"Qwen tokenizer unavailable: {exc}")


@pytest.fixture(scope="module")
def binsec_files():
    pkg_dir = BLOOD_REPO / "tools/binsec"
    if not (pkg_dir / "package.blood").is_file():
        pytest.skip("pinned Blood package tools/binsec not present")
    return package_sandbox_files({"prefix": "tools/binsec", "dir": pkg_dir}, BLOOD_REPO)


def test_sealed_dev_and_test_hashes_unchanged():
    if not (DEV_PATH.is_file() and TEST_PATH.is_file()):
        pytest.skip("sealed splits not present")
    assert sha256_file(DEV_PATH) == phase3a.EXPECTED_DEV_SHA256
    # Whole-file SHA256 integrity only; test.jsonl is never parsed or loaded.
    assert sha256_file(TEST_PATH) == phase3a.EXPECTED_TEST_SHA256


def test_selector_is_invariant_to_gold_body_and_package_body_sentinel(tokenizer, binsec_files):
    rows = _load_dev_rows()
    task = next(
        r
        for r in rows
        if r["package"] == "tools/binsec" and r["file"] == "src/elf_model.blood"
    )
    files = dict(binsec_files)

    gold_task = copy.deepcopy(task)
    stub_task = copy.deepcopy(task)
    stub_task["gold_body"] = "\n    // DUMMY_STUB_GOLD_BODY_SENTINEL\n    .None\n"
    stub_task["gold_body_sha256"] = "0" * 64
    gold_task["gold_body"] = "\n    // REAL_GOLD_BODY_SENTINEL_SHOULD_NOT_BE_READ\n    .None\n"
    gold_task.pop("gold_body_sha256", None)

    res_gold = phase3a.select_helper_signatures(gold_task, files, tokenizer)
    res_stub = phase3a.select_helper_signatures(stub_task, files, tokenizer)
    # Airtight zero-leak proof: selector output/prompt identical for stub vs gold.
    assert res_gold["rich_prompt"] == res_stub["rich_prompt"]
    assert res_gold["helper_section"] == res_stub["helper_section"]
    assert res_gold["selected_sibling"] == res_stub["selected_sibling"]
    assert "REAL_GOLD_BODY_SENTINEL_SHOULD_NOT_BE_READ" not in res_gold["rich_prompt"]
    assert "DUMMY_STUB_GOLD_BODY_SENTINEL" not in res_stub["rich_prompt"]

    # Also mutate the target body *inside the package source file* (same byte
    # length/offsets) with a unique sentinel: selector air-gaps the target body
    # region before parsing, so the result must still be identical and clean.
    raw = files[task["file"]]
    inner_s = int(task["target_inner_start"])
    inner_e = int(task["target_inner_end"])
    body_len = inner_e - inner_s
    sentinel = "// SRC_TARGET_BODY_SECRET_XYZ"
    replacement = (sentinel * (body_len // len(sentinel) + 1))[:body_len]
    mutated_files = dict(files)
    mutated_files[task["file"]] = raw[:inner_s] + replacement + raw[inner_e:]
    assert len(mutated_files[task["file"]]) == len(raw)
    res_mut = phase3a.select_helper_signatures(task, mutated_files, tokenizer)
    assert res_mut["rich_prompt"] == res_gold["rich_prompt"]
    assert "SRC_TARGET_BODY_SECRET_XYZ" not in res_mut["rich_prompt"]


def test_helper_signatures_have_no_function_bodies(tokenizer, binsec_files):
    rows = _load_dev_rows()
    task = next(
        r
        for r in rows
        if r["package"] == "tools/binsec" and r["file"] == "src/elf_model.blood"
    )
    files = dict(binsec_files)
    res = phase3a.select_helper_signatures(task, files, tokenizer)
    assert res["selected_sibling"], "expected some sibling helper signatures"
    # Compact fn signatures all end with `{ ... }` and are single-line; no
    # function body statements are included.
    for rec in res["selected_sibling"]:
        sig = rec["signature"]
        assert "\n" not in sig
        if rec["kind"] == "fn":
            assert sig.endswith("{ ... }")
    joined = "\n".join(r["signature"] for r in res["selected_sibling"])
    assert "split_ws" in joined
    assert "{ ... }" in joined
    # Known body-only statement from src/text_util.blood must not appear.
    assert "std.text.trim_matches" not in joined


def test_dev_rich_ctx_no_gold_fields_no_body_leaks_and_caps():
    if not (DEV_RICH_PATH.is_file() and AUDIT_PATH.is_file()):
        pytest.skip("dev_rich_ctx.jsonl / context audit not built")
    rows = _load_dev_rows()
    rich_rows = [
        json.loads(l)
        for l in DEV_RICH_PATH.read_text().splitlines()
        if l.strip()
    ]
    assert len(rich_rows) == 40
    rich_by_id = {r["task_id"]: r for r in rich_rows}
    assert set(rich_by_id) == {r["task_id"] for r in rows}
    for r in rich_rows:
        assert "gold_body" not in r and "gold_body_sha256" not in r
        assert r["prompt_tokens"] <= phase3a.RICH_PROMPT_TOKEN_CAP
        assert r["helper_section_tokens"] <= phase3a.RICH_EXTRA_TOKEN_CAP
    for row in rows:
        rich = rich_by_id[row["task_id"]]
        leaks = phase3a.find_target_body_leaks(rich["prompt"], row["gold_body"])
        assert leaks == [], f"target body leak in {row['task_id']}: {leaks}"
    audit = json.loads(AUDIT_PATH.read_text())
    assert audit["target_body_leak_audit"]["tasks_with_leak"] == 0
    assert audit["selector_reads_gold_body"] is False
    cov = audit["post_hoc_helper_coverage"]
    assert cov["tasks_with_missing_gold_helpers_before"] == 28
    assert cov["tasks_with_any_previously_missing_helper_now_visible"] == 28
    assert cov["missing_helper_symbols_now_visible"] >= 59


class _FakeVerdict:
    status = "check_error"
    rank = 0.25
    blame_ids = ("unknown_field:src/build.blood:15:76",)
    feedback = {
        "diagnostics": [
            {
                "stage": "check",
                "code": "unknown_field",
                "file": "src/build.blood",
                "line": 15,
                "col": 76,
                "message": "no `message` field on std.sys.IoError: it has `kind`, `path`",
                "hint": "use `e.kind` and `e.path`",
                "raw": "BAD_PREVIOUS_CODE_SENTINEL_USE_THIS_VERBATIM_SHOULD_NOT_BE_COPIED",
            }
        ]
    }


def test_repair_prompt_includes_exact_diagnostic_without_bad_code():
    verdict = _FakeVerdict()
    prompt, summary = phase3a.build_repair_prompt(
        "BASE RICH PROMPT", verdict, retry_index=1
    )
    assert "Repair round 1" in prompt
    assert "unknown_field:src/build.blood:15:76" in prompt
    assert "src/build.blood:15:76" in prompt
    assert "no `message` field on std.sys.IoError" in prompt
    assert "use `e.kind` and `e.path`" in prompt
    assert "blood hint:" in prompt
    assert "BAD_PREVIOUS_CODE_SENTINEL_USE_THIS_VERBATIM_SHOULD_NOT_BE_COPIED" not in prompt
    assert summary["blame_ids"] == ["unknown_field:src/build.blood:15:76"]
    assert summary["entries"][0]["hint"] == "use `e.kind` and `e.path`"


def test_repair_prompt_handles_test_failure():
    verdict = _FakeVerdict()
    verdict.status = "test_failed"
    verdict.rank = 0.6
    verdict.blame_ids = ("test:blood_binsec.some test:assertion_failed",)
    verdict.feedback = {
        "failures": [
            {
                "test": "blood_binsec.some test",
                "code": "assertion_failed",
                "detail": "assertion_failed: expected 2 got 1",
                "stop": "Failed",
            }
        ]
    }
    prompt, summary = phase3a.build_repair_prompt("BASE", verdict, retry_index=2)
    assert "Repair round 2" in prompt
    assert "blood_binsec.some test" in prompt
    assert "assertion_failed" in prompt
    assert "blood hint: (none)" in prompt
    assert summary["entries"][0]["kind"] == "failure"
