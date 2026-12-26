"""Synthetic CPU-only tests for CodeTestOracle, arg-order audit, and
bundle_check / scripts/check_bundle.py.  No FOLIO rows are used or committed."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from onb_swarm.arg_order_check import (  # noqa: E402
    check_argument_order,
    evaluate_arg_order_rows,
    extract_binary_atoms,
    has_passive_cue,
)
from onb_swarm.bundle_check import (  # noqa: E402
    check_bundle,
    format_bundle_result,
)
from onb_swarm.code_oracle import CodeTestOracle, STATUS_TIMEOUT  # noqa: E402
from onb_swarm.escalation import (  # noqa: E402
    EscalationItem,
    EscalationPolicy,
    StageBatchedBackend,
    run_escalation,
)
from onb_swarm.oracle import (  # noqa: E402
    STATUS_FAILED,
    STATUS_PARSE_FAIL,
    STATUS_VERIFIED,
    proposal_from_oracle,
)
from onb_swarm.pheromone import CluePheromoneBoard  # noqa: E402


# ---------------------------------------------------------------------------
# 1. CodeTestOracle + code repair demo semantics
# ---------------------------------------------------------------------------


PASSING_MODULE = """\
def add(a, b):
    return a + b
"""
PASSING_TESTS = """\
import unittest
from calc import add


class CalcTests(unittest.TestCase):
    def test_add(self):
        self.assertEqual(add(2, 3), 5)
"""


def test_code_oracle_passes_and_reports_ratio_rank():
    oracle = CodeTestOracle(timeout_s=5.0)
    verdict = oracle.check(
        {
            "files": {"calc": PASSING_MODULE, "test_calc": PASSING_TESTS},
            "runner": "unittest",
        }
    )
    assert verdict.status == STATUS_VERIFIED
    assert verdict.ok
    assert verdict.rank == pytest.approx(1.0)
    assert verdict.blame_ids == ()
    assert verdict.feedback["passed"] == 1
    assert verdict.feedback["total"] == 1


def test_code_oracle_partial_pass_extracts_failing_test_ids_as_blame():
    buggy = "def add(a, b):\n    return a - b\n"
    tests = """\
import unittest
from calc import add


class CalcTests(unittest.TestCase):
    def test_add(self):
        self.assertEqual(add(2, 3), 5)

    def test_true(self):
        self.assertTrue(True)
"""
    oracle = CodeTestOracle(timeout_s=5.0)
    verdict = oracle.check({"files": {"calc": buggy, "test_calc": tests}})
    assert verdict.status == STATUS_FAILED
    assert not verdict.ok
    assert verdict.rank == pytest.approx(0.5)
    assert verdict.blame_ids == ("test_calc.CalcTests.test_add",)
    assert verdict.feedback["passed"] == 1
    assert verdict.feedback["total"] == 2
    assert verdict.feedback["failed_ids"] == ["test_calc.CalcTests.test_add"]


def test_code_oracle_failing_blame_extraction_and_syntax_error_are_safe():
    oracle = CodeTestOracle(timeout_s=5.0)
    failing = oracle.check(
        {
            "files": {
                "calc": "def add(a, b):\n    return 0\n",
                "test_calc": """\
import unittest
from calc import add
class T(unittest.TestCase):
    def test_a(self): self.assertEqual(add(1, 1), 2)
    def test_b(self): self.assertEqual(add(2, 2), 4)
""",
            }
        }
    )
    assert failing.rank == pytest.approx(0.0)
    assert set(failing.blame_ids) == {
        "test_calc.T.test_a",
        "test_calc.T.test_b",
    }
    broken = oracle.check(
        {
            "files": {
                "calc": "def broken(:\n",
                "test_calc": "import unittest\nfrom calc import broken\nclass T(unittest.TestCase):\n    def test_x(self): self.assertTrue(True)\n",
            }
        }
    )
    assert broken.status != STATUS_VERIFIED
    assert broken.rank == pytest.approx(0.0)
    assert broken.blame_ids


def test_code_oracle_timeout_kills_sandbox_and_reports_timeout():
    oracle = CodeTestOracle(timeout_s=0.35)
    started = time.monotonic()
    verdict = oracle.check(
        {
            "files": {
                "test_slow": """\
import time
import unittest
class T(unittest.TestCase):
    def test_sleep(self):
        time.sleep(5)
""",
            },
            "timeout_s": 0.35,
        }
    )
    elapsed = time.monotonic() - started
    assert elapsed < 4.0
    assert verdict.status == STATUS_TIMEOUT
    assert not verdict.ok
    assert verdict.rank == 0.0
    assert verdict.blame_ids == ("timeout",)
    assert verdict.feedback["timed_out"] is True


def test_code_oracle_doctest_and_pytest_runners():
    oracle = CodeTestOracle(timeout_s=8.0)
    doctest_pass = oracle.check(
        {
            "files": {
                "mathdemo": '''\
def square(x):
    """
    >>> square(3)
    9
    """
    return x * x
'''
            },
            "runner": "doctest",
        }
    )
    assert doctest_pass.status == STATUS_VERIFIED
    assert doctest_pass.rank == pytest.approx(1.0)
    assert doctest_pass.feedback["total"] == 1

    doctest_fail = oracle.check(
        {
            "files": {
                "mathdemo": '''\
def square(x):
    """
    >>> square(3)
    10
    """
    return x * x
'''
            },
            "runner": "doctest",
        }
    )
    assert doctest_fail.status == STATUS_FAILED
    assert doctest_fail.rank == pytest.approx(0.0)
    assert doctest_fail.blame_ids

    pytest_result = oracle.check(
        {
            "files": {
                "test_x": "def test_ok():\n    assert 1 + 1 == 2\n\ndef test_bad():\n    assert 1 == 2\n"
            },
            "runner": "pytest",
        }
    )
    assert pytest_result.status == STATUS_FAILED
    assert pytest_result.rank == pytest.approx(0.5)
    assert pytest_result.blame_ids == ("test_x.py::test_bad",)


def test_code_oracle_sandbox_rejects_path_traversal_and_blocks_network():
    oracle = CodeTestOracle(timeout_s=5.0)
    traversal = oracle.check({"files": {"../escape": "x = 1\n"}})
    assert traversal.status == STATUS_PARSE_FAIL
    assert traversal.rank == 0.0
    post_check = traversal.feedback.get("error")
    assert post_check
    assert "traversal" in str(post_check)

    network = oracle.check(
        {
            "files": {
                "test_net": """\
import socket
import unittest
class T(unittest.TestCase):
    def test_connect(self):
        s = socket.socket()
        s.connect(("127.0.0.1", 9))
"""
            }
        }
    )
    assert network.status != STATUS_VERIFIED
    assert network.blame_ids == ("test_net.T.test_connect",)


def test_code_oracle_rolls_back_patch_that_regresses_passing_tests():
    oracle = CodeTestOracle(timeout_s=8.0)
    initial_source = """\
def add(a, b):
    return a - b

def is_even(n):
    return n % 2 == 0

def sign(x):
    return 1
"""
    tests = """\
import unittest
from stats import add, is_even, sign

class StatsTests(unittest.TestCase):
    def test_add(self):
        self.assertEqual(add(2, 3), 5)

    def test_is_even(self):
        self.assertTrue(is_even(4))

    def test_sign(self):
        self.assertEqual(sign(-2), -1)
"""
    tier_sources = (
        """\
def add(a, b):
    return a + b

def is_even(n):
    return n % 2 == 0

def sign(x):
    return 1
""",
        """\
def add(a, b):
    return a + b

def is_even(n):
    return n % 2 == 1

def sign(x):
    return 1
""",
        """\
def add(a, b):
    return a + b

def is_even(n):
    return n % 2 == 0

def sign(x):
    return -1 if x < 0 else (1 if x > 0 else 0)
""",
    )

    def make_backend(tier: int) -> StageBatchedBackend:
        def batch_fn(items, batch_tier, _tier=tier):
            out = []
            for item in items:
                candidate = copy.deepcopy(dict(item.state))
                candidate["files"]["stats"] = tier_sources[_tier]
                out.append(
                    proposal_from_oracle(
                        item.item_id,
                        candidate,
                        oracle,
                        tokens=10.0,
                    )
                )
            return out

        return StageBatchedBackend(batch_fn, name=f"mock_tier_{tier}")

    initial_state = {
        "files": {"stats": initial_source, "test_stats": tests},
        "runner": "unittest",
    }
    initial = oracle.check(initial_state)
    assert initial.rank == pytest.approx(1.0 / 3.0)
    board = CluePheromoneBoard(max_hops=8)
    item = EscalationItem(
        item_id="code-1",
        state=initial_state,
        rank=initial.rank,
        verified=initial.ok,
        blame_ids=initial.blame_ids,
        locked_clues=("files.test_stats",),
        budget_left=100.0,
    )
    result = run_escalation(
        [item],
        [make_backend(0), make_backend(1), make_backend(2)],
        policy=EscalationPolicy(blame_only=False, default_budget=100.0),
        board=board,
    )
    out = result["items"]["code-1"]
    assert len(out["history"]) == 3
    assert out["history"][0]["accepted"] is True
    assert out["history"][0]["rank"] == pytest.approx(2.0 / 3.0)
    assert out["history"][1]["accepted"] is False
    assert out["history"][1]["rollback"] is True
    assert out["history"][1]["reason"] == "rollback_on_regress"
    # The regressed tier-1 source was never committed: tier 2 started from the
    # tier-0 source and its final accepted state is fully verified.
    assert out["history"][1]["state"]["files"]["stats"] == tier_sources[0]
    assert out["history"][2]["accepted"] is True
    assert out["rank"] == pytest.approx(1.0)
    assert out["verified"] is True
    assert out["state"]["files"]["test_stats"] == tests
    assert result["total_rollbacks"] == 1


# ---------------------------------------------------------------------------
# 2. Synthetic argument-order checker + audit CLI
# ---------------------------------------------------------------------------


def test_arg_order_checker_active_order_and_swap():
    correct = check_argument_order(
        "Alice likes Bob.",
        {"op": "atom2", "pred": "Likes", "a": "alice", "b": "bob", "neg": False},
    )
    assert correct["suspicious"] is False
    assert correct["passive"] is False
    assert correct["atoms_checked"] == 1

    swapped = check_argument_order(
        "Alice likes Bob.",
        {"op": "atom2", "pred": "Likes", "a": "bob", "b": "alice", "neg": False},
    )
    assert swapped["suspicious"] is True
    assert swapped["atoms_flagged"] == 1
    finding = swapped["flagged"][0]
    assert finding["predicate"] == "Likes"
    assert finding["arg_a"] == "bob" and finding["pos_a"] == 2
    assert finding["arg_b"] == "alice" and finding["pos_b"] == 0


def test_arg_order_checker_handles_passive_voice_by_cues():
    assert has_passive_cue("Alice was liked by Bob.")
    assert has_passive_cue("The book was written by Alice.")
    assert not has_passive_cue("Alice is taller than Bob by two inches.")

    passive_ok = check_argument_order(
        "Alice was liked by Bob.",
        {"op": "atom2", "pred": "Likes", "a": "bob", "b": "alice"},
    )
    assert passive_ok["passive"] is True
    assert passive_ok["suspicious"] is False

    passive_swapped = check_argument_order(
        "Alice was liked by Bob.",
        {"op": "atom2", "pred": "Likes", "a": "alice", "b": "bob"},
    )
    assert passive_swapped["suspicious"] is True

    written_ok = check_argument_order(
        "The book was written by Alice.",
        {"op": "atom2", "pred": "Wrote", "a": "alice", "b": "book"},
    )
    assert written_ok["passive"] is True
    assert written_ok["suspicious"] is False
    written_swapped = check_argument_order(
        "The book was written by Alice.",
        {"op": "atom2", "pred": "Wrote", "a": "book", "b": "alice"},
    )
    assert written_swapped["suspicious"] is True


def test_arg_order_checker_nested_camelcase_symmetric_and_formula_strings():
    ast = {
        "op": "and",
        "left": {
            "op": "atom2",
            "pred": "LocatedIn",
            "a": "roseRoadPrimarySchool",
            "b": "london",
        },
        "right": {"op": "atom2", "pred": "Likes", "a": "bob", "b": "alice"},
    }
    result = check_argument_order(
        "Rose Road Primary School is in London and Alice likes Bob.", ast
    )
    assert result["atoms_total"] == 2
    assert result["atoms_checked"] == 2
    assert result["suspicious"] is True
    assert result["atoms_flagged"] == 1
    assert result["flagged"][0]["predicate"] == "Likes"

    symmetric = check_argument_order(
        "Bob is equal to Alice.",
        {"op": "atom2", "pred": "Eq", "a": "bob", "b": "alice"},
    )
    assert symmetric["atoms_flagged"] == 0
    assert symmetric["skipped"][0]["reason"] == "symmetric_predicate"

    dsl = check_argument_order("Alice likes Bob.", "Likes(bob, alice)")
    assert dsl["suspicious"] is True
    json_formula = check_argument_order(
        "Alice likes Bob.",
        json.dumps({"op": "atom2", "pred": "Likes", "a": "alice", "b": "bob"}),
    )
    assert json_formula["suspicious"] is False
    missing = check_argument_order(
        "Alice likes Bob.",
        {"op": "atom2", "pred": "Likes", "a": "alice", "b": "carol"},
    )
    assert missing["suspicious"] is False
    assert missing["skipped"][0]["reason"] == "arg_b_not_found"
    assert extract_binary_atoms({"op": "atom1", "pred": "Dog", "a": "alice"}) == []


def test_arg_order_audit_metrics_and_cli(tmp_path):
    rows = [
        {
            "sentence": "Alice likes Bob.",
            "ast": {"op": "atom2", "pred": "Likes", "a": "bob", "b": "alice"},
            "label": "NO",
            "mutation_type": "swapped_args",
        },
        {
            "sentence": "Alice likes Bob.",
            "ast": {"op": "atom2", "pred": "Likes", "a": "alice", "b": "bob"},
            "label": "NO",
            "mutation_type": "swapped_args",
        },
        {
            "sentence": "Alice likes Bob.",
            "ast": {"op": "atom2", "pred": "Likes", "a": "alice", "b": "bob"},
            "label": "YES",
            "mutation_type": "none",
        },
        {
            "sentence": "Alice likes Bob.",
            "ast": {"op": "atom2", "pred": "Likes", "a": "bob", "b": "alice"},
            "label": "YES",
            "mutation_type": "added_not",
        },
        {
            "sentence": "Alice was liked by Bob.",
            "ast": {"op": "atom2", "pred": "Likes", "a": "bob", "b": "alice"},
            "label": "YES",
            "mutation_type": "none",
        },
    ]
    summary = evaluate_arg_order_rows(rows)
    assert (summary["tp"], summary["fp"], summary["fn"], summary["tn"]) == (1, 1, 1, 2)
    assert summary["precision"] == pytest.approx(0.5)
    assert summary["recall"] == pytest.approx(0.5)
    assert summary["false_alarm_rate"] == pytest.approx(1.0 / 3.0)
    assert summary["ground_truth"].startswith("mutation_type")

    label_rows = [
        {
            "sentence": "Alice likes Bob.",
            "formula": "Likes(bob, alice)",
            "label": "NO",
        },
        {
            "sentence": "Alice likes Bob.",
            "formula": "Likes(alice, bob)",
            "label": "YES",
        },
    ]
    label_summary = evaluate_arg_order_rows(label_rows)
    assert (label_summary["tp"], label_summary["fp"], label_summary["tn"]) == (1, 0, 1)
    assert label_summary["precision"] == pytest.approx(1.0)
    assert label_summary["recall"] == pytest.approx(1.0)
    assert label_summary["false_alarm_rate"] == pytest.approx(0.0)
    assert label_summary["ground_truth"] == "label"

    jsonl = tmp_path / "dev.jsonl"
    jsonl.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    script = REPO_ROOT / "scripts" / "audit_arg_order.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--jsonl", str(jsonl)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "precision=0.5000" in completed.stdout
    assert "recall=0.5000" in completed.stdout
    assert "false_alarm_rate=0.3333" in completed.stdout

    usage = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert usage.returncode == 2
    assert "--jsonl" in usage.stderr


# ---------------------------------------------------------------------------
# 3. check_bundle release & license guard
# ---------------------------------------------------------------------------


def _write_clean_bundle(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "LICENSE").write_text("Apache License 2.0\n", encoding="utf-8")
    (root / "NOTICE").write_text(
        "onb-swarm bundle. Dory2.0 base weights are licensed under OpenMDW-1.1.\n",
        encoding="utf-8",
    )
    (root / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "base_model_name_or_path": "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
                "r": 8,
            }
        ),
        encoding="utf-8",
    )
    (root / "README.md").write_text("Adapter-only synthetic bundle.\n", encoding="utf-8")
    try:
        import numpy as np  # type: ignore
        from safetensors.numpy import save_file  # type: ignore

        save_file(
            {
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": np.ones(
                    (2, 2), dtype=np.float32
                ),
                "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": np.zeros(
                    (2, 2), dtype=np.float32
                ),
            },
            str(root / "adapter_model.safetensors"),
        )
    except Exception:
        (root / "adapter_model.safetensors").write_bytes(b"")
    (root / "metrics.json").write_text(
        json.dumps({"accuracy": 0.917, "loss": 0.5}), encoding="utf-8"
    )


def _write_sha256s(root: Path, names: list[str]) -> None:
    lines = []
    for name in names:
        digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}")
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_bundle_check_clean_fixture_passes_with_hashes_and_adapter_only(tmp_path):
    bundle = tmp_path / "clean_bundle"
    _write_clean_bundle(bundle)
    _write_sha256s(
        bundle,
        ["LICENSE", "NOTICE", "adapter_config.json", "adapter_model.safetensors"],
    )
    result = check_bundle(
        bundle, require_adapter_only=True, check_hashes=True
    )
    assert result.ok, format_bundle_result(result)
    assert result.errors == []
    assert result.safetensors_checked == 1
    assert result.json_checked >= 2
    assert result.hashes_checked == 4
    text = format_bundle_result(result)
    assert text.startswith("PASS:")


def test_bundle_check_requires_license_notice_and_openmdw_for_dory2(tmp_path):
    bundle = tmp_path / "license_bundle"
    (bundle / "config").mkdir(parents=True)
    (bundle / "config" / "adapter_config.json").write_text(
        json.dumps({"base_model": "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"}),
        encoding="utf-8",
    )
    missing = check_bundle(bundle)
    codes = {issue.code for issue in missing.errors}
    assert "missing_license" in codes
    assert "missing_notice" in codes
    assert "missing_openmdw_notice" in codes
    assert not missing.ok

    (bundle / "LICENSE").write_text("Apache License 2.0\n", encoding="utf-8")
    (bundle / "THIRD_PARTY_NOTICES.md").write_text(
        "Base weights: OpenMDW-1.1.\n", encoding="utf-8"
    )
    fixed = check_bundle(bundle)
    assert fixed.ok, format_bundle_result(fixed)


def test_bundle_check_flags_full_base_shards_and_oversized_weights(tmp_path):
    bundle = tmp_path / "adapter_bundle"
    _write_clean_bundle(bundle)
    # Disallowed full-model shard name, even if tiny.
    (bundle / "model-00001-of-00002.safetensors").write_bytes(b"tiny")
    result = check_bundle(bundle, require_adapter_only=True)
    assert any(issue.code == "disallowed_base_model_shard" for issue in result.errors)
    (bundle / "model-00001-of-00002.safetensors").unlink()

    (bundle / "adapter_extra.bin").write_bytes(b"x" * 2048)
    small_limit = check_bundle(bundle, require_adapter_only=True, max_weight_bytes=1024)
    assert any(
        issue.code == "oversized_weight_in_adapter_bundle" for issue in small_limit.errors
    )
    allowed = check_bundle(bundle, require_adapter_only=True, max_weight_bytes=4096)
    assert allowed.ok, format_bundle_result(allowed)


def test_bundle_check_flags_folio_data_outside_cc_by_sa_marked_directory(tmp_path):
    bundle = tmp_path / "folio_bundle"
    _write_clean_bundle(bundle)
    (bundle / "data").mkdir()
    bad = bundle / "data" / "folio_validation.jsonl"
    bad.write_text(
        json.dumps({"source": "tasksource/folio", "sentence": "Synthetic row"}) + "\n",
        encoding="utf-8",
    )
    result = check_bundle(bundle)
    assert any(
        issue.code == "folio_data_in_apache_bundle" and issue.path == "data/folio_validation.jsonl"
        for issue in result.errors
    )

    # Move it under an explicitly CC-BY-SA-4.0-marked directory: allowed.
    marked = bundle / "data" / "folio_cc-by-sa-4.0"
    marked.mkdir()
    bad.rename(marked / "folio_validation.jsonl")
    allowed = check_bundle(bundle)
    assert allowed.ok, format_bundle_result(allowed)
    assert allowed.allowed_cc_by_sa_files >= 1

    # A content marker alone inside an unmarked data file is also caught.
    (bundle / "data" / "adapted.jsonl").write_text(
        json.dumps({"dataset": "Yale-LILY/FOLIO", "sentence": "Synthetic"}) + "\n",
        encoding="utf-8",
    )
    caught = check_bundle(bundle)
    assert any(issue.path == "data/adapted.jsonl" for issue in caught.errors)


def test_bundle_check_flags_non_finite_safetensors_and_json(tmp_path):
    bundle = tmp_path / "finite_bundle"
    _write_clean_bundle(bundle)
    np = pytest.importorskip("numpy")
    from safetensors.numpy import save_file  # type: ignore

    save_file(
        {"bad": np.array([1.0, float("nan")], dtype=np.float32)},
        str(bundle / "bad_adapter.safetensors"),
    )
    (bundle / "bad.json").write_text('{"x": NaN}\n', encoding="utf-8")
    (bundle / "overflow.json").write_text('{"x": 1e400}\n', encoding="utf-8")
    (bundle / "syntax.json").write_text("{not json}\n", encoding="utf-8")
    result = check_bundle(bundle)
    codes = [issue.code for issue in result.errors]
    assert "non_finite_tensor" in codes
    assert codes.count("non_finite_json") == 2
    assert "invalid_json" in codes
    tensor_issue = next(i for i in result.errors if i.code == "non_finite_tensor")
    assert "NaN or Inf" in tensor_issue.message
    assert not result.ok


def test_bundle_check_hash_manifest_pass_mismatch_missing_and_malformed(tmp_path):
    bundle = tmp_path / "hash_bundle"
    _write_clean_bundle(bundle)
    _write_sha256s(bundle, ["LICENSE", "metrics.json"])
    ok = check_bundle(bundle, check_hashes=True)
    assert ok.ok, format_bundle_result(ok)
    assert ok.hashes_checked == 2

    # Modify a listed file -> mismatch.
    (bundle / "metrics.json").write_text('{"accuracy": 0.5}\n', encoding="utf-8")
    mismatch = check_bundle(bundle, check_hashes=True)
    assert any(issue.code == "hash_mismatch" for issue in mismatch.errors)
    # Without --check-hashes the manifest is not enforced.
    assert check_bundle(bundle, check_hashes=False).ok

    # Missing listed file + malformed manifest line.
    (bundle / "SHA256SUMS").write_text(
        f"{'0' * 64}  missing.txt\nnot-a-hash-line\n", encoding="utf-8"
    )
    bad = check_bundle(bundle, check_hashes=True)
    codes = {issue.code for issue in bad.errors}
    assert "hash_missing_file" in codes
    assert "invalid_hash_manifest" in codes

    # JSON manifest support.
    digest = hashlib.sha256((bundle / "metrics.json").read_bytes()).hexdigest()
    (bundle / "SHA256SUMS").unlink()
    (bundle / "sha256_manifest.json").write_text(
        json.dumps({"files": {"metrics.json": digest}}), encoding="utf-8"
    )
    json_ok = check_bundle(bundle, check_hashes=True)
    assert json_ok.ok, format_bundle_result(json_ok)
    assert json_ok.hashes_checked == 1


def test_check_bundle_cli_exit_codes_and_output(tmp_path):
    script = REPO_ROOT / "scripts" / "check_bundle.py"
    clean = tmp_path / "cli_clean"
    _write_clean_bundle(clean)
    _write_sha256s(clean, ["LICENSE", "metrics.json"])
    pass_run = subprocess.run(
        [
            sys.executable,
            str(script),
            "--bundle-dir",
            str(clean),
            "--require-adapter-only",
            "--check-hashes",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pass_run.returncode == 0, pass_run.stdout + pass_run.stderr
    assert "PASS:" in pass_run.stdout
    assert "errors=0" in pass_run.stdout

    bad = tmp_path / "cli_bad"
    _write_clean_bundle(bad)
    (bad / "LICENSE").unlink()
    (bad / "data").mkdir()
    (bad / "data" / "folio_train.jsonl").write_text(
        json.dumps({"source": "tasksource/folio"}) + "\n", encoding="utf-8"
    )
    (bad / "bad.json").write_text('{"x": Infinity}\n', encoding="utf-8")
    fail_run = subprocess.run(
        [sys.executable, str(script), "--bundle-dir", str(bad)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_run.returncode == 1
    assert "FAIL:" in fail_run.stdout
    assert "missing_license" in fail_run.stdout
    assert "folio_data_in_apache_bundle" in fail_run.stdout
    assert "non_finite_json" in fail_run.stdout
