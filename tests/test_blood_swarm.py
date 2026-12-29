"""CPU-only contract tests for EXP-010 BloodOracle and dataset split guards."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from onb.blackboard import SQLiteGovernor  # noqa: E402

from onb_swarm.blood_oracle import (  # noqa: E402
    RANK_CHECK_ERROR,
    RANK_SYNTAX,
    RANK_TEST_FAILED,
    RANK_VERIFIED,
    STATUS_CHECK_ERROR,
    STATUS_SYNTAX_ERROR,
    STATUS_TEST_FAILED,
    STATUS_TIMEOUT,
    STATUS_VERIFIED,
    BloodOracle,
    _resolve_blood_binary,
)
from onb_swarm.oracle import OracleTool  # noqa: E402

HELLO_TEST = """namespace hello

/// Greets a person by name.
pub fn greet(name: str) -> str {
    "hello, $name"
}

test "greets" {
    assert greet("blood") == "hello, blood"
}
"""

HELLO_COMPILE = """namespace hello

pub fn add(a: u64, b: u64) -> u64 {
    a + b
}
"""

BLOOD_BIN = _resolve_blood_binary(None)
pytestmark = pytest.mark.skipif(
    not BLOOD_BIN, reason="pinned blood binary not available (set BLOOD_BIN)"
)


def _oracle(**kwargs) -> BloodOracle:
    return BloodOracle(blood_bin=BLOOD_BIN, **kwargs)


def test_blood_oracle_round_trip_pass_and_tool_adapter():
    oracle = _oracle()
    verdict = oracle.check({"files": {"main.blood": HELLO_TEST}})
    assert verdict.status == STATUS_VERIFIED
    assert verdict.ok is True
    assert verdict.rank == pytest.approx(RANK_VERIFIED)
    assert verdict.blame_ids == ()
    assert verdict.feedback["stage"] == "test"
    assert verdict.feedback["executed"] == 1
    assert verdict.feedback["passed"] == 1
    assert verdict.feedback["failed"] == 0

    outcome = OracleTool(oracle).invoke({"files": {"main.blood": HELLO_TEST}})
    assert outcome.status == STATUS_VERIFIED
    assert outcome.facts_json["rank"] == pytest.approx(1.0)
    assert outcome.facts_json["verified"] is True

    compile_only = oracle.check({"files": {"main.blood": HELLO_COMPILE}})
    assert compile_only.status == STATUS_VERIFIED
    assert compile_only.rank == pytest.approx(RANK_VERIFIED)
    assert compile_only.feedback["stage"] == "compile"


def test_blood_oracle_syntax_error_is_zero():
    oracle = _oracle()
    broken = 'namespace hello\n\npub fn greet() -> str {\n    "hi"\n'
    verdict = oracle.check({"files": {"main.blood": broken}})
    assert verdict.status == STATUS_SYNTAX_ERROR
    assert verdict.rank == pytest.approx(RANK_SYNTAX)
    assert verdict.blame_ids
    assert verdict.blame_ids[0].startswith("unclosed_delimiter:main.blood:")
    diag = verdict.feedback["diagnostics"][0]
    assert diag["code"] == "unclosed_delimiter"
    assert diag["file"] == "main.blood"
    assert diag["line"] == 3
    assert "message" in diag and "raw" in diag


def test_blood_oracle_type_and_effect_errors_are_quarter():
    oracle = _oracle()
    type_err = oracle.check(
        {
            "files": {
                "main.blood": (
                    "namespace hello\n\n"
                    "pub fn add(a: u64, b: str) -> u64 {\n"
                    "    a + b\n"
                    "}\n"
                )
            }
        }
    )
    assert type_err.status == STATUS_CHECK_ERROR
    assert type_err.rank == pytest.approx(RANK_CHECK_ERROR)
    assert type_err.blame_ids and type_err.blame_ids[0].startswith("type_mismatch:")
    diag = type_err.feedback["diagnostics"][0]
    assert diag["code"] == "type_mismatch"
    assert diag["line"] == 4
    assert "expected" in diag["message"]

    effect_err = oracle.check(
        {
            "files": {
                "main.blood": (
                    "namespace hello\n\n"
                    "pub fn readit() -> str needs { std.sys.Fs } {\n"
                    '    std.sys.Fs.read_text("x") ?? ""\n'
                    "}\n\n"
                    "pub fn main() -> str {\n"
                    "    readit()\n"
                    "}\n"
                )
            }
        }
    )
    assert effect_err.status == STATUS_CHECK_ERROR
    assert effect_err.rank == pytest.approx(RANK_CHECK_ERROR)
    assert effect_err.blame_ids and effect_err.blame_ids[0].startswith("service_wiring:")
    assert "hint" in effect_err.feedback["diagnostics"][0]


def test_blood_oracle_test_failure_is_sixty():
    oracle = _oracle()
    failing = HELLO_TEST.replace('"hello, blood"', '"bye"')
    verdict = oracle.check({"files": {"main.blood": failing}})
    assert verdict.status == STATUS_TEST_FAILED
    assert verdict.rank == pytest.approx(RANK_TEST_FAILED)
    assert verdict.blame_ids == ("test:hello.greets:assertion_failed",)
    failure = verdict.feedback["failures"][0]
    assert failure["test"] == "hello.greets"
    assert failure["code"] == "assertion_failed"
    assert "!=" in failure["detail"]


def test_blood_oracle_timeout_fails_closed_and_kills_process_group(tmp_path):
    fake = tmp_path / "slow-blood"
    fake.write_text("#!/bin/sh\nsleep 30\n", encoding="utf-8")
    fake.chmod(0o755)
    oracle = BloodOracle(blood_bin=str(fake), timeout_s=0.25)
    started = time.monotonic()
    verdict = oracle.check({"files": {"main.blood": HELLO_COMPILE}})
    elapsed = time.monotonic() - started
    assert verdict.status == STATUS_TIMEOUT
    assert verdict.rank == pytest.approx(RANK_SYNTAX)
    assert verdict.blame_ids == ("timeout",)
    assert verdict.feedback["timed_out"] is True
    assert elapsed < 3.0


def test_blood_oracle_sandbox_isolation_and_path_guards(tmp_path):
    oracle = _oracle()
    for bad_name in ("../escape.blood", "/tmp/escape.blood", "~/.cache/x.blood", "x.txt"):
        verdict = oracle.check({"files": {bad_name: "namespace x\n"}})
        assert verdict.status in ("parse_fail", STATUS_SYNTAX_ERROR)
        assert verdict.rank == pytest.approx(RANK_SYNTAX)
        assert verdict.blame_ids == ("$",)
    assert not (tmp_path / "escape.blood").exists()

    probe = tmp_path / "probe.json"
    fake = tmp_path / "env-blood"
    fake.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$PWD|$HOME|$TMPDIR|$XDG_CACHE_HOME|$BLOOD_DB\" > {probe}\n"
        'if [ "$1" = "check" ]; then\n'
        "  printf '%s\\n' '{\"ok\":true,\"defs\":1}'\n"
        "  exit 0\n"
        "fi\n"
        "printf '%s\\n' '{\"schema_version\":1,\"count\":0,\"errors\":0,\"warnings\":0,\"advice\":0,\"findings\":[]}'\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    verdict = BloodOracle(blood_bin=str(fake)).check(
        {"files": {"main.blood": HELLO_COMPILE}}
    )
    assert verdict.status == STATUS_VERIFIED
    parts = probe.read_text(encoding="utf-8").strip().split("|")
    cwd, home, tmpdir, cache, db = [Path(p) for p in parts]
    sandbox = cwd.parent
    for path in (cwd, home, tmpdir, cache, db):
        assert path.resolve().is_relative_to(sandbox.resolve())
    assert cwd.name == "work"
    assert (cwd / "main.blood").exists() is False  # temp sandbox removed after check
    assert not sandbox.exists()


def test_blood_oracle_rollback_on_regress_preserves_higher_rank():
    oracle = _oracle()
    good = oracle.check({"files": {"main.blood": HELLO_TEST}})
    failing = oracle.check(
        {"files": {"main.blood": HELLO_TEST.replace('"hello, blood"', '"bye"')}}
    )
    syntax = oracle.check(
        {"files": {"main.blood": 'namespace hello\n\npub fn greet() -> str {\n "hi"\n'}}
    )
    assert (syntax.rank, failing.rank, good.rank) == (
        pytest.approx(0.0),
        pytest.approx(0.60),
        pytest.approx(1.0),
    )

    governor = SQLiteGovernor(":memory:", rollback_on_regress=True)
    governor.begin_job("blood-job", kind="blood_patch")
    governor.commit_facts(
        "blood-job",
        {"rank": 0.25, "status": STATUS_CHECK_ERROR, "files": {"main.blood": "bad"}},
        status=STATUS_CHECK_ERROR,
    )

    def validator(candidate, previous):
        if not previous:
            return True
        return float(candidate.get("rank", -1.0)) > float(previous.get("rank", -1.0)) + 1e-9

    commit_mid = governor.commit_facts(
        "blood-job",
        {"rank": failing.rank, "status": failing.status, "files": {"main.blood": "mid"}},
        status=failing.status,
        validator=validator,
    )
    assert commit_mid.committed is True

    commit_good = governor.commit_facts(
        "blood-job",
        {"rank": good.rank, "status": good.status, "files": {"main.blood": "good"}},
        status=good.status,
        validator=validator,
    )
    assert commit_good.committed is True
    assert governor.current_facts("blood-job")["rank"] == pytest.approx(1.0)

    commit_bad = governor.commit_facts(
        "blood-job",
        {"rank": failing.rank, "status": failing.status, "files": {"main.blood": "regress"}},
        status=failing.status,
        validator=validator,
    )
    assert commit_bad.committed is False
    assert commit_bad.rolled_back is True
    facts = governor.current_facts("blood-job")
    assert facts["rank"] == pytest.approx(1.0)
    assert facts["files"] == {"main.blood": "good"}
    assert facts["status"] == STATUS_VERIFIED
    governor.close()


def test_blood_dataset_split_overlap_and_body_dedup():
    from experiments.blood_swarm.dataset import (
        build_package_disjoint_splits,
        dedupe_candidates,
        split_overlap_report,
    )

    def task(i: int, pkg: str, body: str):
        return {
            "task_id": f"{pkg}::f{i}",
            "package": pkg,
            "file": f"f{i}.blood",
            "file_sha256": f"filehash-{pkg}-{i}",
            "gold_body": body,
            "gold_body_sha256": f"bodyhash-{body}",
            "prompt": "namespace p\n",
            "prompt_tokens": 10,
            "body_tokens": 20,
            "mode": "compile" if i % 2 else "test",
        }

    raw = [
        task(1, "pkg/a", "a1"),
        task(2, "pkg/a", "a1"),  # duplicate body -> dropped
        task(3, "pkg/b", "b1"),
        task(4, "pkg/c", "c1"),
        task(5, "pkg/d", "d1"),
        task(6, "pkg/e", "e1"),
        task(7, "pkg/f", "f1"),
    ]
    kept, dropped = dedupe_candidates(raw)
    assert dropped == 1
    assert len({t["gold_body_sha256"] for t in kept}) == len(kept)
    splits = build_package_disjoint_splits(
        kept,
        seed=7,
        dev_min=1,
        dev_max=1,
        test_min=2,
        test_max=2,
    )
    assert len(splits["dev"]) == 1
    assert len(splits["test"]) == 2
    assert len(splits["train"]) == 3
    report = split_overlap_report(splits)
    assert report["zero_overlap"] is True
    assert report["package"]["shared"] == {
        "train_dev": 0,
        "train_test": 0,
        "dev_test": 0,
    }
    assert report["gold_body_sha256"]["zero_overlap"] is True


def test_blood_v2_parser_bounds_const_and_prevents_sibling_body_leak():
    from experiments.blood_swarm.corpus_v2 import (
        compact_item_v2,
        parse_top_level_items_v2,
    )

    src = (
        "namespace demo\n\n"
        "priv const PREFIX: str = \"tag:\"\n\n"
        "priv fn helper(x: u8) -> bool {\n"
        "    let leaked_sibling_body = x == 1u8\n"
        "    leaked_sibling_body\n"
        "}\n\n"
        "/// Target doc.\n"
        "pub fn target(a: u64) -> u64 {\n"
        "    a + 1u64\n"
        "}\n"
    )
    items = parse_top_level_items_v2(src)
    kinds = [(it.kind, it.name) for it in items]
    assert ("const", "PREFIX") in kinds
    assert ("fn", "helper") in kinds
    assert ("fn", "target") in kinds
    const_item = next(it for it in items if it.kind == "const")
    helper_item = next(it for it in items if it.name == "helper")
    target_item = next(it for it in items if it.name == "target")
    assert const_item.end < helper_item.decl_start
    assert const_item.brace_open == -1
    compact_const = compact_item_v2(const_item, src)
    assert "leaked_sibling_body" not in compact_const
    compact_helper = compact_item_v2(helper_item, src)
    assert "leaked_sibling_body" not in compact_helper
    assert "{ ... }" in compact_helper
    target_ctx = compact_item_v2(target_item, src, target=True)
    assert "a + 1u64" not in target_ctx
    assert "TODO: implement" in target_ctx


def test_blood_v2_dedupe_and_forbidden_devtest_body_hash():
    from experiments.blood_swarm.corpus_v2 import dedupe_tasks_v2

    def row(task_id: str, pkg: str, body: str, normalized_hash: str = ""):
        return {
            "task_id": task_id,
            "package": pkg,
            "gold_body": body,
            "gold_body_sha256": normalized_hash or f"h-{body}",
        }

    raw = [
        row("a::1", "pkg/a", "x  +  y", "norm1"),
        row("a::2", "pkg/a", "x + y", "norm1"),  # whitespace-normalized duplicate
        row("a::3", "pkg/a", "x  +  y", "norm1"),  # exact raw duplicate
        row("b::1", "pkg/b", "forbidden_body", "forbidden-hash"),
    ]
    kept, stats = dedupe_tasks_v2(raw, forbidden_hashes={"forbidden-hash"})
    assert [r["task_id"] for r in kept] == ["a::1"]
    assert stats["devtest_body_hash_dropped"] == 1
    assert stats["duplicate_normalized_body_dropped"] == 1
    assert stats["duplicate_raw_body_dropped"] == 1


def test_blood_v2_cpt_chunking_boundaries_and_dedupe():
    from experiments.blood_swarm.corpus_v2 import (
        build_file_chunks,
        dedupe_chunks,
    )

    class WordTokenizer:
        def __call__(self, text: str, add_special_tokens: bool = False):
            return {"input_ids": text.split()}

    tok = WordTokenizer()
    words = " ".join(f"w{i}" for i in range(60))
    src = (
        "namespace demo\n\n"
        f"pub fn first() -> u64 {{\n    {words}\n}}\n\n"
        f"pub fn second() -> u64 {{\n    {words}\n}}\n"
    )
    chunks, stats = build_file_chunks("main.blood", src, tok, min_tokens=20, max_tokens=100)
    assert len(chunks) >= 2
    assert stats["chunks"] == len(chunks)
    assert all(ch["tokens"] <= 100 for ch in chunks)
    assert all("pub fn" in ch["text"] for ch in chunks)
    rows = []
    for idx, ch in enumerate(chunks):
        rows.append(
            {
                "chunk_id": f"c::{idx}",
                "source_dir": "pkg",
                "package": "pkg/demo",
                "file": "main.blood",
                "chunk_index": idx,
                "tokens": ch["tokens"],
                "text": ch["text"],
            }
        )
        rows.append(
            {
                "chunk_id": f"c::{idx}::dup",
                "source_dir": "pkg",
                "package": "pkg/demo",
                "file": "copy.blood",
                "chunk_index": idx,
                "tokens": ch["tokens"],
                "text": ch["text"] + "\n",
            }
        )
    kept, dstat = dedupe_chunks(rows)
    assert len(kept) == len(chunks)
    assert dstat["exact_duplicate_chunks_dropped"] == len(chunks)


def test_blood_v2_zero_leakage_audit_passes_and_fails_loudly(tmp_path):
    from experiments.blood_swarm.corpus_v2 import (
        zero_leakage_audit_v2,
        sha256_file,
    )

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    dev = {
        "task_id": "dev::x",
        "package": "pkg/devonly",
        "file": "a.blood",
        "gold_body": "fn dev() { secret_dev_body_marker_123456 }",
        "gold_body_sha256": "devhash",
    }
    test = {
        "task_id": "test::x",
        "package": "pkg/testonly",
        "file": "b.blood",
        "gold_body": "fn test() { secret_test_body_marker_123456 }",
        "gold_body_sha256": "testhash",
    }
    (data_dir / "dev.jsonl").write_text(json.dumps(dev) + "\n")
    (data_dir / "test.jsonl").write_text(json.dumps(test) + "\n")
    phase1 = tmp_path / "split_manifest.json"
    phase1.write_text(
        json.dumps(
            {
                "split_hashes_sha256": {
                    "dev": sha256_file(data_dir / "dev.jsonl"),
                    "test": sha256_file(data_dir / "test.jsonl"),
                }
            }
        )
    )
    train_tasks = [
        {
            "task_id": "train::x",
            "package": "pkg/trainonly",
            "file": "c.blood",
            "gold_body": "fn train() { unique_train_body_marker_999}",
            "gold_body_sha256": "trainhash",
            "prompt": "Complete the function. No body here.",
        }
    ]
    cpt = [
        {
            "chunk_id": "cpt::1",
            "package": "pkg/trainonly",
            "file": "c.blood",
            "text": "fn train() { unique_train_body_marker_999 }",
        }
    ]
    res = zero_leakage_audit_v2(
        data_dir=data_dir,
        train_tasks=train_tasks,
        train_syntax_chunks=cpt,
        compiler_chunks=[],
        phase1_manifest_path=phase1,
        dev_hash_expected=sha256_file(data_dir / "dev.jsonl"),
        test_hash_expected=sha256_file(data_dir / "test.jsonl"),
    )
    assert res["zero_leakage_pass"] is True

    bad_cpt = list(cpt) + [
        {
            "chunk_id": "cpt::2",
            "package": "pkg/trainonly",
            "file": "d.blood",
            "text": "// wrapper\n" + dev["gold_body"],
        }
    ]
    res_bad = zero_leakage_audit_v2(
        data_dir=data_dir,
        train_tasks=train_tasks,
        train_syntax_chunks=bad_cpt,
        compiler_chunks=[],
        phase1_manifest_path=phase1,
        dev_hash_expected=sha256_file(data_dir / "dev.jsonl"),
        test_hash_expected=sha256_file(data_dir / "test.jsonl"),
    )
    assert res_bad["zero_leakage_pass"] is False
    assert res_bad["train_syntax_devtest_body_substring_hits"]["count"] == 1


def test_blood_v2_excluded_prefix_covers_children_and_ancestors():
    from experiments.blood_swarm.corpus_v2 import is_excluded_prefix

    excluded = ["pkg/ui/handoff", "tools/binsec"]
    assert is_excluded_prefix("pkg/ui/handoff", excluded)
    assert is_excluded_prefix("pkg/ui/handoff/sub", excluded)
    assert is_excluded_prefix("pkg/ui", excluded)  # ancestor of a sealed package
    assert is_excluded_prefix("tools", excluded)  # ancestor of a sealed package
    assert not is_excluded_prefix("pkg/ui/tokens", excluded)
    assert not is_excluded_prefix("pkg/ui/authority", excluded)


def test_blood_v2_parser_skips_from_and_fails_clause_braces():
    from experiments.blood_swarm.corpus_v2 import parse_top_level_items_v2

    src = (
        "namespace demo\n\n"
        "pub fn f(x: u64) -> u64 from {} fails { Fault } {\n"
        "    let y: u64 = x + 1u64\n"
        "    y\n"
        "}\n"
    )
    items = parse_top_level_items_v2(src)
    fn = next(it for it in items if it.kind == "fn")
    assert fn.brace_open >= 0 and fn.brace_close > fn.brace_open
    body = src[fn.brace_open + 1:fn.brace_close]
    assert "x + 1u64" in body
    assert fn.signature.endswith("fails { Fault }")
