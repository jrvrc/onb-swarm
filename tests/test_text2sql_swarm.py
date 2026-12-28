"""CPU-only contract tests for EXP-009 Unified RoleSpec swarm + SqlOracle."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onb_swarm.pipeline import (  # noqa: E402
    DEFAULT_BASE_MODEL,
    RoleSpec,
    SwarmPipeline,
    mix_within_lengths,
    pure_label_microbatch_rate,
    sanitize_task_input,
    verify_cartridge,
)
from onb_swarm.sql_oracle import (  # noqa: E402
    RANK_EMPTY,
    RANK_EXEC_OK,
    RANK_RUNTIME,
    RANK_SYNTAX,
    STATUS_EMPTY_RESULT,
    STATUS_EXEC_OK,
    STATUS_RUNTIME_ERROR,
    STATUS_SYNTAX_ERROR,
    STATUS_TIMEOUT,
    STATUS_UNSAFE_SQL,
    SqlOracle,
    check_identifier_grounding,
    compare_result_rows,
    has_top_level_order_by,
    ordered_schema_tokens,
    sanity_gate,
)
from onb_swarm.oracle import OracleTool  # noqa: E402
from experiments.text2sql_swarm.dataset import (  # noqa: E402
    partition_schema_disjoint,
    schema_fingerprint,
    split_overlap_report,
)


CONTEXT = (
    "CREATE TABLE items (id INT, name TEXT, qty INT); "
    "INSERT INTO items (id, name, qty) VALUES (1, 'a', 10), (2, 'b', 20);"
)


# ---------------------------------------------------------------------------
# SqlOracle
# ---------------------------------------------------------------------------


def test_sql_oracle_deterministic_ranks_and_blame_ids():
    oracle = SqlOracle()
    syntax = oracle.check(
        {"sql": "SELECT FROM items", "sql_context": CONTEXT}
    )
    assert syntax.status == STATUS_SYNTAX_ERROR
    assert syntax.rank == pytest.approx(RANK_SYNTAX)
    assert syntax.blame_ids == ("syntax_error",)
    assert syntax.feedback["error"]

    missing_table = oracle.check(
        {"sql": "SELECT * FROM missing_table", "sql_context": CONTEXT}
    )
    assert missing_table.status == STATUS_RUNTIME_ERROR
    assert missing_table.rank == pytest.approx(RANK_RUNTIME)
    assert missing_table.blame_ids == ("missing_table",)
    assert "no such table" in missing_table.feedback["error"]

    missing_column = oracle.check(
        {"sql": "SELECT nope FROM items", "sql_context": CONTEXT}
    )
    assert missing_column.rank == pytest.approx(RANK_RUNTIME)
    assert missing_column.blame_ids == ("nope",)

    empty = oracle.check(
        {"sql": "SELECT name FROM items WHERE 1 = 0", "sql_context": CONTEXT}
    )
    assert empty.status == STATUS_EMPTY_RESULT
    assert empty.rank == pytest.approx(RANK_EMPTY)
    assert empty.blame_ids == ("empty_result",)

    ok = oracle.check({"sql": "SELECT name FROM items", "sql_context": CONTEXT})
    assert ok.status == STATUS_EXEC_OK
    assert ok.ok is True
    assert ok.rank == pytest.approx(RANK_EXEC_OK)
    assert ok.blame_ids == ()
    assert ok.feedback["row_count"] == 2

    # Oracle protocol adapter works with onb.tool.v1 boundary.
    outcome = OracleTool(oracle).invoke(
        {"sql": "SELECT name FROM items", "sql_context": CONTEXT}
    )
    assert outcome.status == STATUS_EXEC_OK
    assert outcome.facts_json["verified"] is True


def test_sql_oracle_rejects_multi_statement_and_destructive_sql():
    oracle = SqlOracle()
    cases = [
        "SELECT name FROM items; DROP TABLE items;",
        "DROP TABLE items",
        "DELETE FROM items",
        "UPDATE items SET name = 'x'",
        "INSERT INTO items VALUES (3, 'c', 1)",
        "ALTER TABLE items ADD COLUMN z INT",
        "ATTACH DATABASE ':memory:' AS other",
        "PRAGMA table_info(items)",
        "VACUUM",
        "WITH x AS (SELECT 1) DELETE FROM items",
        "WITH x AS (SELECT 1) UPDATE items SET qty = 0",
    ]
    for sql in cases:
        verdict = oracle.check({"sql": sql, "sql_context": CONTEXT})
        assert verdict.status in (STATUS_UNSAFE_SQL, STATUS_SYNTAX_ERROR), sql
        assert verdict.rank == pytest.approx(0.0), sql
        assert verdict.blame_ids and verdict.blame_ids[0] in (
            "unsafe_sql",
            "syntax_error",
        )
        assert not verdict.ok
    # Semicolon inside a string literal is not a second statement.
    safe = oracle.check(
        {"sql": "SELECT ';DROP TABLE items' AS literal", "sql_context": CONTEXT}
    )
    assert safe.status == STATUS_EXEC_OK
    assert safe.rank == pytest.approx(1.0)
    # sanity_gate exposes the exact firewall code.
    gate = sanity_gate("SELECT 1; DELETE FROM items;")
    assert gate["ok"] is False
    assert gate["code"] == "multiple_statements"


def test_sql_oracle_runaway_query_times_out_cleanly():
    oracle = SqlOracle(max_steps=5000)
    started = time.monotonic()
    verdict = oracle.check(
        {
            "sql": (
                "WITH RECURSIVE cnt(x) AS "
                "(SELECT 1 UNION ALL SELECT x + 1 FROM cnt) "
                "SELECT count(*) FROM cnt"
            ),
            "sql_context": CONTEXT,
        }
    )
    elapsed = time.monotonic() - started
    assert elapsed < 3.0
    assert verdict.status == STATUS_TIMEOUT
    assert verdict.rank == pytest.approx(RANK_RUNTIME)
    assert verdict.blame_ids == ("timeout",)
    assert verdict.feedback["timed_out"] is True
    assert verdict.feedback["max_steps"] == 5000
    assert oracle.max_steps <= 500_000


def test_sql_oracle_ex_comparator_ordered_unordered_duplicates_and_float_tolerance():
    oracle = SqlOracle()
    ctx = (
        "CREATE TABLE nums (x INT, y REAL); "
        "INSERT INTO nums VALUES (1, 0.3), (2, 0.6), (1, 0.3);"
    )
    # Gold has no ORDER BY => row multiset, order ignored even if pred ORDER BY.
    unordered = oracle.offline_evaluate(
        "SELECT x FROM nums ORDER BY x DESC",
        "SELECT x FROM nums",
        ctx,
    )
    assert unordered["ordered"] is False
    assert unordered["ex"] is True
    # Gold ORDER BY => sequence comparison is strict.
    ordered_bad = oracle.offline_evaluate(
        "SELECT x FROM nums ORDER BY x DESC",
        "SELECT x FROM nums ORDER BY x ASC",
        ctx,
    )
    assert ordered_bad["ordered"] is True
    assert ordered_bad["ex"] is False
    assert has_top_level_order_by("SELECT x FROM nums ORDER BY x")
    assert not has_top_level_order_by(
        "SELECT x, row_number() OVER (ORDER BY x) FROM nums"
    )
    # Numeric tolerance and unordered duplicate matching.
    assert compare_result_rows(
        [(0.30000001,), (0.60000001,), (0.30000001,)],
        [(0.3,), (0.3,), (0.6,)],
        float_tol=1e-6,
        ordered=False,
    )
    assert not compare_result_rows(
        [(0.31,), (0.6,), (0.3,)],
        [(0.3,), (0.3,), (0.6,)],
        float_tol=1e-6,
        ordered=False,
    )
    assert not compare_result_rows(
        [(1,), (2,), (2,)],
        [(1,), (1,), (2,)],
        ordered=False,
    )
    assert compare_result_rows(
        [(1,), (2,), (1,)], [(1,), (1,), (2,)], ordered=False
    )
    assert compare_result_rows(
        [(1,), (2,)], [(1,), (2,)], ordered=True
    )
    assert not compare_result_rows(
        [(2,), (1,)], [(1,), (2,)], ordered=True
    )
    # Float tolerance through SQLite execution.
    approx_ok = oracle.offline_evaluate(
        "SELECT 0.33333334", "SELECT CAST(1 AS REAL) / 3", "CREATE TABLE t(x INT);"
    )
    assert approx_ok["ex"] is True
    approx_bad = oracle.offline_evaluate(
        "SELECT 0.34", "SELECT CAST(1 AS REAL) / 3", "CREATE TABLE t(x INT);"
    )
    assert approx_bad["ex"] is False


def test_sql_oracle_never_uses_gold_fields_and_grounding_helper():
    oracle = SqlOracle()
    wrong = oracle.check(
        {
            "sql": "SELECT name FROM items",
            "sql_context": CONTEXT,
            "gold_sql": "SELECT qty FROM items",
            "gold_rows": [[999]],
        }
    )
    # Rank is based only on candidate execution, never on gold comparison.
    assert wrong.rank == pytest.approx(1.0)
    assert wrong.status == STATUS_EXEC_OK
    grounding = check_identifier_grounding(
        "SELECT name FROM items WHERE qty > 5", CONTEXT
    )
    assert grounding["ok"] is True
    bad_grounding = check_identifier_grounding(
        "SELECT missing_col FROM items", CONTEXT
    )
    assert bad_grounding["ok"] is False
    assert "missing_col" in bad_grounding["unknown_identifiers"]
    tokens = ordered_schema_tokens(CONTEXT)
    assert tokens[:4] == ["items", "id", "name", "qty"]


# ---------------------------------------------------------------------------
# SwarmPipeline
# ---------------------------------------------------------------------------


def _adapter_fixture(
    tmp_path: Path, role: RoleSpec, *, merged: bool = False, root: Path | None = None
) -> Path:
    root = Path(root) if root is not None else tmp_path / role.name
    root.mkdir(parents=True, exist_ok=True)
    config = {
        "peft_type": "LORA",
        "r": role.lora_r,
        "lora_alpha": role.lora_alpha,
        "layers_to_transform": list(range(role.l_fork + 1, 28)),
        "target_modules": ["q_proj", "v_proj"],
        "bias": "none",
    }
    (root / "adapter_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )
    manifest = {
        "schema": "onb.role_cartridge.v1",
        "role": role.name,
        "role_kind": role.role_kind,
        "base_model": role.base_model,
        "l_fork": role.l_fork,
        "layers_to_transform": list(range(role.l_fork + 1, 28)),
        "lora_r": role.lora_r,
        "lora_alpha": role.lora_alpha,
        "prefill_mode": role.prefill_mode,
        "merged": bool(merged),
    }
    (root / "training_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    import numpy as np
    from safetensors.numpy import save_file

    save_file(
        {
            "base_model.model.layers.17.q_proj.lora_A.weight": np.ones(
                (2, 2), dtype=np.float32
            )
        },
        str(root / "adapter_model.safetensors"),
    )
    (root / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    (root / "NOTICE").write_text(
        "onb-swarm adapter fixture for tests\n", encoding="utf-8"
    )
    return root


def test_pipeline_role_registration_and_cartridge_verification(tmp_path):
    with pytest.raises(ValueError):
        RoleSpec(name="bad", role_kind="unknown")
    good = RoleSpec(
        name="proposer",
        role_kind="proposer",
        adapter_dir=str(tmp_path / "proposer"),
    )
    root = _adapter_fixture(tmp_path, good)
    ok, reasons, _details = verify_cartridge(good)
    assert ok is True and reasons == []

    stale = RoleSpec(
        name="verifier",
        role_kind="verifier",
        adapter_dir=str(tmp_path / "verifier"),
    )
    stale_root = _adapter_fixture(tmp_path, stale, merged=True)
    # Corrupt config to include a frozen layer (<= L_fork) too.
    cfg = json.loads((stale_root / "adapter_config.json").read_text())
    cfg["layers_to_transform"] = [10, 17, 18]
    (stale_root / "adapter_config.json").write_text(json.dumps(cfg))
    ok2, reasons2, _ = verify_cartridge(stale)
    assert ok2 is False
    assert any("layers_not_above_l_fork" in r for r in reasons2)
    assert any("manifest_merged_not_false" in r for r in reasons2)

    nonfinite = RoleSpec(
        name="nonfinite",
        role_kind="repairer",
        adapter_dir=str(tmp_path / "nonfinite"),
    )
    nf_root = _adapter_fixture(tmp_path, nonfinite)
    np = pytest.importorskip("numpy")
    from safetensors.numpy import save_file

    bad = np.ones((2, 2), dtype=np.float32)
    bad[0, 0] = np.nan
    save_file(
        {"base_model.model.layers.17.q_proj.lora_A.weight": bad},
        str(nf_root / "adapter_model.safetensors"),
    )
    ok3, reasons3, _ = verify_cartridge(nonfinite)
    assert ok3 is False
    assert any("non_finite_tensor" in r for r in reasons3)

    with pytest.raises(ValueError):
        SwarmPipeline(
            [good, RoleSpec(name="proposer", role_kind="repairer")], oracle=SqlOracle()
        )

    called = {"n": 0}

    def builder(role, *, output_dir, **kwargs):
        called["n"] += 1
        assert kwargs.get("mix_labels") is True
        fixed = RoleSpec(
            name=role.name,
            role_kind=role.role_kind,
            adapter_dir=str(output_dir),
        )
        _adapter_fixture(
            Path(output_dir).parent,
            role,
            merged=False,
            root=Path(output_dir),
        )
        return {"role": role.name}

    verify_bad = RoleSpec(
        name="verifier",
        role_kind="verifier",
        adapter_dir=str(tmp_path / "verifier_bad"),
    )
    _adapter_fixture(tmp_path, verify_bad, merged=True)
    verify_bad = RoleSpec(
        name="verifier",
        role_kind="verifier",
        adapter_dir=str(tmp_path / "verifier_bad"),
        train_builder=builder,
    )
    pipeline = SwarmPipeline([good, verify_bad], oracle=SqlOracle())
    statuses = pipeline.prepare_cartridges()
    by_role = {s.role: s for s in statuses}
    assert by_role["proposer"].action == "kept"
    assert by_role["proposer"].trained is False
    assert by_role["verifier"].action == "trained"
    assert by_role["verifier"].valid is True
    assert called["n"] == 1


def _runtime_pipeline(roles, *, oracle=None, trace=None, **kwargs):
    return SwarmPipeline(
        roles,
        oracle=oracle or SqlOracle(),
        base_model=DEFAULT_BASE_MODEL,
        trace=trace,
        **kwargs,
    )


def _roles():
    return [
        RoleSpec(name="proposer", role_kind="proposer"),
        RoleSpec(name="verifier", role_kind="verifier"),
        RoleSpec(name="repairer", role_kind="repairer"),
    ]


def test_pipeline_auto_switching_sequence_isolated_scratch_kv_and_trace_v2():
    from onb.trace import TraceRecorder
    from onb_swarm.orchestrator import validate_trace_v2

    calls = []
    requests = {}

    def proposer(req):
        calls.append("proposer")
        requests["proposer"] = req
        return {"sql": "SELECT nope FROM items", "tokens": 5}

    def verifier(req):
        calls.append("verifier")
        requests.setdefault("verifier", []).append(req)
        if "nope" in str(req.get("candidate_sql", "")):
            return {"label": "NO", "confidence": 0.9, "tokens": 2}
        return {"label": "YES", "confidence": 0.99, "tokens": 2}

    def repairer(req):
        calls.append("repairer")
        requests["repairer"] = req
        return {"sql": "SELECT name FROM items", "tokens": 8}

    trace = TraceRecorder(schema="onb.trace.v2")
    pipeline = _runtime_pipeline(_roles(), trace=trace, max_rounds=2)
    result = pipeline.run(
        {
            "task_id": "seq-1",
            "question": "List names",
            "sql_context": CONTEXT,
            "gold_sql": "SELECT qty FROM items",  # must never reach roles
        },
        backends={
            "proposer": proposer,
            "verifier": verifier,
            "repairer": repairer,
        },
    )
    assert calls == ["proposer", "verifier", "repairer", "verifier"]
    assert result["role_sequence"] == calls
    assert result["sql"] == "SELECT name FROM items"
    assert result["rank"] == pytest.approx(1.0)
    assert result["exec_ok"] is True
    assert result["tokens"]["total"] == 17
    assert result["safety"]["idle_drift_pct"] == 0.0
    assert result["safety"]["security_content_tokens"] == 0
    # Repairer sees oracle blame_ids from the failed candidate, not gold.
    assert requests["repairer"]["blame_ids"] == ["nope"]
    assert "gold_sql" not in json.dumps(requests["repairer"], default=str)
    assert "SELECT qty FROM items" not in json.dumps(requests, default=str)
    # Scratch KV ids are unique per role call and declared isolated.
    def _span(record):
        return record.get("span", record)

    scratch_ids = {
        _span(s)["data"]["scratch_kv"]
        for s in result["trace_spans"]
        if _span(s)["data"].get("action") == "activate_cartridge"
    }
    assert len(scratch_ids) == 4
    validation = validate_trace_v2(trace.dump())
    assert validation["valid"] is True, validation["problems"]
    assert validation["spans"] >= 8
    assert result["stopped_reason"] == "verified_exec_ok"


def test_pipeline_rollback_preserves_exec_ok_when_repairer_breaks_syntax():
    responses = {
        "proposer": {"sql": "SELECT name FROM items", "tokens": 4},
        "repairer": {"sql": "SELEC name FROM items", "tokens": 3},
    }

    def verifier(req):
        if "SELEC" in str(req.get("candidate_sql", "")):
            return {"label": "NO", "confidence": 0.95, "tokens": 1}
        return {"label": "NO", "confidence": 0.8, "tokens": 1}

    pipeline = _runtime_pipeline(_roles(), max_rounds=2)
    result = pipeline.run(
        {"task_id": "rollback", "question": "List names", "sql_context": CONTEXT},
        backends={
            "proposer": lambda req: responses["proposer"],
            "verifier": verifier,
            "repairer": lambda req: responses["repairer"],
        },
    )
    assert result["sql"] == "SELECT name FROM items"
    assert result["rank"] == pytest.approx(1.0)
    assert result["exec_ok"] is True
    assert result["facts"]["status"] == STATUS_EXEC_OK
    assert any(
        a["rolled_back"] and a["reason"] == "rollback_on_regress"
        for a in result["attempts"]
    )
    assert any(
        s.get("span", s)["name"] == "rollback"
        and s.get("span", s)["data"].get("rollback_on_regress") is True
        for s in result["trace_spans"]
    )


def test_pipeline_verifier_flagged_exec_ok_refinement_keeps_exec_ok_status():
    sql_a = "SELECT name FROM items"
    sql_b = "SELECT name FROM items WHERE qty > 0"

    def verifier(req):
        candidate = str(req.get("candidate_sql", ""))
        if candidate == sql_b:
            return {"label": "YES", "confidence": 0.96, "tokens": 1}
        return {"label": "NO", "confidence": 0.9, "tokens": 1}

    pipeline = _runtime_pipeline(_roles(), max_rounds=2)
    result = pipeline.run(
        {"task_id": "refine", "question": "List names", "sql_context": CONTEXT},
        backends={
            "proposer": lambda req: {"sql": sql_a, "tokens": 4},
            "verifier": verifier,
            "repairer": lambda req: {"sql": sql_b, "tokens": 5},
        },
    )
    assert result["sql"] == sql_b
    assert result["rank"] == pytest.approx(1.0)
    assert result["exec_ok"] is True
    assert result["facts"]["exec_ok"] is True
    assert result["facts"]["status"] == STATUS_EXEC_OK
    assert result["attempts"][-1]["accepted"] is True
    assert result["attempts"][-1]["verifier_confidence"] > result["attempts"][0][
        "verifier_confidence"
    ]


def test_pipeline_duplicate_patch_dedup_and_security_override_gate():
    # Duplicate repaired patch is rejected by hash before a second oracle run.
    pipeline = _runtime_pipeline(_roles(), max_rounds=2)
    dup = pipeline.run(
        {"task_id": "dup", "question": "List names", "sql_context": CONTEXT},
        backends={
            "proposer": lambda req: {"sql": "SELECT name FROM items", "tokens": 3},
            "verifier": lambda req: {"label": "NO", "confidence": 0.9, "tokens": 1},
            "repairer": lambda req: {"sql": "SELECT name FROM items", "tokens": 3},
        },
    )
    assert dup["sql"] == "SELECT name FROM items"
    assert dup["exec_ok"] is True
    assert dup["stopped_reason"] == "duplicate_patch"
    assert dup["attempts"][-1]["reason"] == "duplicate_patch"

    # h[L_fork] SECURITY_OVERRIDE short-circuits with zero model tokens.
    called = {"n": 0}

    def should_not_run(req):
        called["n"] += 1
        return {"sql": "SELECT 1"}

    pipeline2 = _runtime_pipeline(
        _roles(), security_probe=lambda item: True, max_rounds=1
    )
    blocked = pipeline2.run(
        {"task_id": "blocked", "question": "x", "sql_context": CONTEXT},
        backends={
            "proposer": should_not_run,
            "verifier": should_not_run,
            "repairer": should_not_run,
        },
    )
    assert called["n"] == 0
    assert blocked["status"] == "SECURITY_OVERRIDE"
    assert blocked["tokens"]["total"] == 0
    assert blocked["safety"]["security_override"] is True


def test_mix_within_lengths_reduces_pure_label_batches_and_sanitize_input():
    rows = []
    for label in ("YES", "NO"):
        for i in range(20):
            rows.append(
                {
                    "prompt": "x" * (5 + (i % 3)),
                    "completion": label,
                    "label": label,
                }
            )
    before = pure_label_microbatch_rate(rows, batch_size=2, label_key="label")
    mixed = mix_within_lengths(
        rows,
        length_fn=lambda r: len(r["prompt"]) + len(r["completion"]),
        seed=7,
    )
    after = pure_label_microbatch_rate(mixed, batch_size=2, label_key="label")
    assert before == 1.0
    assert after < 0.8
    clean = sanitize_task_input(
        {
            "question": "q",
            "sql_context": CONTEXT,
            "gold_sql": "SELECT 1",
            "gold_rows": [[1]],
            "expected_sql": "SELECT 1",
            "sql": "SELECT 1",
            "normal_field": 3,
        }
    )
    assert clean == {"question": "q", "sql_context": CONTEXT, "normal_field": 3}


# ---------------------------------------------------------------------------
# Schema-disjoint splitter
# ---------------------------------------------------------------------------


def test_schema_disjoint_partitioner_zero_overlap_and_groups_same_table_names():
    rows = []
    for i in range(8):
        # Unique table-name signatures for clean zero-overlap partition.
        table = f"table_{i}"
        ctx = (
            f"CREATE TABLE {table} (id INT, val TEXT); "
            f"INSERT INTO {table} VALUES (1, 'x');"
        )
        fp = schema_fingerprint(ctx)
        rows.append(
            {
                "id": i,
                "sql_context": ctx,
                "sql": f"SELECT val FROM {table}",
                "sql_prompt": "q",
                "schema_signature": fp["schema_signature"],
                "table_signature": fp["table_signature"],
            }
        )
    # Two rows share a table name but differ in columns: same normalized
    # table signature group, so they must never leak across splits.
    shared_ctx_1 = "CREATE TABLE shared (a INT); INSERT INTO shared VALUES (1);"
    shared_ctx_2 = (
        "CREATE TABLE shared (a INT, b TEXT); "
        "INSERT INTO shared VALUES (1, 'z');"
    )
    for idx, ctx in enumerate((shared_ctx_1, shared_ctx_2)):
        fp = schema_fingerprint(ctx)
        rows.append(
            {
                "id": 100 + idx,
                "sql_context": ctx,
                "sql": "SELECT a FROM shared",
                "sql_prompt": "q",
                "schema_signature": fp["schema_signature"],
                "table_signature": fp["table_signature"],
            }
        )
    targets = {
        "train_proposer": 2,
        "train_verifier_base": 1,
        "train_repairer": 1,
        "dev_gate": 1,
        "test_eval": 1,
    }
    splits = partition_schema_disjoint(rows, targets, seed=11)
    assert {k: len(v) for k, v in splits.items()} == targets
    primary_like = {
        "train_proposer": splits["train_proposer"],
        "train_verifier": splits["train_verifier_base"],
        "train_repairer": splits["train_repairer"],
        "dev_gate": splits["dev_gate"],
        "test_eval": splits["test_eval"],
    }
    report = split_overlap_report(primary_like)
    assert report["zero_overlap"] is True
    assert report["total_shared_schema_signatures"] == 0
    assert report["total_shared_table_signatures"] == 0
    # All selected rows are distinct groups; no row reused across splits.
    all_ids = [
        r["id"] for rows in primary_like.values() for r in rows
    ]
    assert len(all_ids) == len(set(all_ids))


# ---------------------------------------------------------------------------
# Frozen-prefill train/eval alignment + CPU tiny training instrumentation
# ---------------------------------------------------------------------------


class _TinyTokenizer:
    """Character tokenizer used only by CPU-only alignment tests."""

    eos_token_id = 1
    pad_token_id = 0
    chat_template = None

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        import torch

        ids = [max(2, min(255, ord(ch))) for ch in str(text)] or [0]
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
            }
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(
            chr(int(i)) if int(i) >= 2 and int(i) < 256 else "" for i in ids
        )

    def convert_tokens_to_ids(self, token):
        return None

    def save_pretrained(self, path):
        root = Path(path)
        root.mkdir(parents=True, exist_ok=True)
        (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")


def _tiny_qwen_config():
    from transformers import Qwen2Config

    return Qwen2Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=1,
        pad_token_id=0,
    )


def test_frozen_prefill_train_eval_alignment_and_idle_zero_on_cpu():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2ForCausalLM

    from onb_swarm.pipeline import (
        _collate_batch,
        _encode_examples,
        frozen_prefill_continuation_logits,
    )
    from experiments.text2sql_swarm.scripts.exp009_text2sql_kaggle import (
        HostRoleBackend,
        _extract_sql,
    )

    torch.manual_seed(0)
    tok = _TinyTokenizer()
    base = Qwen2ForCausalLM(_tiny_qwen_config())
    base.eval()
    with torch.no_grad():
        probe_enc = tok("hi", return_tensors="pt")
        base_probe_logits = base(
            input_ids=probe_enc["input_ids"],
            attention_mask=probe_enc["attention_mask"],
            use_cache=False,
        ).logits[:, -1, :].float().cpu()
    base_probe = {
        "prompt": "hi",
        "input_ids": probe_enc["input_ids"].cpu(),
        "attention_mask": probe_enc["attention_mask"].cpu(),
        "logits": base_probe_logits,
    }
    lcfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
        layers_to_transform=[2, 3],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lcfg, adapter_name="proposer")
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.05)
    role = RoleSpec(
        name="proposer",
        role_kind="proposer",
        base_model="tiny",
        l_fork=1,
        lora_r=4,
        lora_alpha=8,
        prefill_mode="off",
        adapter_dir="/tmp/unused",
    )
    host = HostRoleBackend(
        [role], model=model, tokenizer=tok, base_probe=base_probe
    )
    row = {"prompt": "hi there", "completion": "SELECT 1"}
    encoded = _encode_examples(
        tok, [row], max_length=64, apply_chat_template=False
    )[0]
    batch = _collate_batch([encoded], pad_id=encoded["pad_id"])
    with torch.no_grad():
        train_out = frozen_prefill_continuation_logits(
            model, batch, pad_id=encoded["pad_id"]
        )
        ids = torch.tensor(encoded["input_ids"], dtype=torch.long)
        labels = torch.tensor(encoded["labels"], dtype=torch.long)
        eval_out = host.teacher_forced_continuation_logits(
            ids, labels, adapter="proposer"
        )
        eval_off = host.teacher_forced_continuation_logits(
            ids, labels, adapter="proposer", disable_adapter=True
        )
    train_logits = train_out["logits"].float()
    eval_logits = eval_out["logits"].float()
    assert float((train_logits - eval_logits).abs().max().item()) < 1e-5
    lora_signal = float(
        (eval_logits - eval_off["logits"].float()).abs().max().item()
    )
    assert lora_signal > 1e-5

    idle = host.idle_drift_check()
    assert idle["zero"] is True
    assert idle["max_abs_diff"] == 0.0

    first = int((labels != -100).nonzero()[0].item())
    prefix_ids = ids[: max(0, first - 1)].unsqueeze(0)
    prefix_mask = torch.ones_like(prefix_ids)
    parity = host.prefill_prefix_parity(
        prefix_ids, prefix_mask, adapter="proposer"
    )
    assert parity["zero"] is True
    assert parity["lora_active_would_change_max_abs_diff"] > 0.0

    # First decoded token (LoRA ON final-token refresh) matches teacher-forced
    # logits' argmax for the first target position.
    generated = host.generate_text("hi there", adapter="proposer", max_new_tokens=1)
    assert generated["generated_tokens"] == 1
    full = torch.cat(
        [torch.tensor(encoded["input_ids"][:first], dtype=torch.long),
         torch.tensor([ord("A"), ord("B")], dtype=torch.long)]
    ).unsqueeze(0)
    lab = torch.full_like(full, -100)
    lab[0, first:] = full[0, first:]
    forced = host.teacher_forced_continuation_logits(
        full, lab, adapter="proposer"
    )
    first_pred = int(forced["logits"][0, 0].argmax().item())
    assert generated["text"] == tok.decode([first_pred])
    base_gen = host.generate_text("hi there", adapter=None, max_new_tokens=1)
    assert base_gen["adapter"] is None

    # Fair Arm-0 SQL fence cleanup (same helper used by all arms).
    assert _extract_sql("```sql\nSELECT a FROM t;\n```") == "SELECT a FROM t;"
    assert _extract_sql("SELECT a\n-- note\nFROM t") == "SELECT a FROM t"
    assert _extract_sql("```\nSELECT a FROM t\n```") == "SELECT a FROM t"


def test_train_lora_cartridge_cpu_tiny_scope_and_instrumentation(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from transformers import Qwen2ForCausalLM

    from onb_swarm.pipeline import train_lora_cartridge

    tok = _TinyTokenizer()
    cfg = _tiny_qwen_config()
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *a, **k: tok,
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        lambda *a, **k: Qwen2ForCausalLM(cfg),
    )
    role = RoleSpec(
        name="tiny_proposer",
        role_kind="proposer",
        base_model="tiny-local",
        l_fork=1,
        lora_r=4,
        lora_alpha=8,
        prefill_mode="off",
        adapter_dir=str(tmp_path / "tiny_proposer"),
    )
    examples = [
        {"prompt": "hi there", "completion": "SELECT 1"},
        {"prompt": "hello", "completion": "SELECT 2"},
    ]
    summary = train_lora_cartridge(
        role,
        examples,
        output_dir=tmp_path / "tiny_proposer",
        num_layers=4,
        batch_size=2,
        grad_accum=2,
        max_steps=2,
        max_length=64,
        apply_chat_template=False,
    )
    assert summary["steps"] == 1
    assert summary["optimizer_steps"] == 1
    assert summary["loss_finite"] is True
    assert summary["amp_enabled"] is False
    assert summary["compute_dtype"] == "float32"
    assert summary["trainable_scope"]["trainable_layers"] == [2, 3]
    assert summary["trainable_scope"]["out_of_scope_count"] == 0
    assert len(summary["step_times_sec"]) == 1
    assert summary["grad_norm_max"] is not None
    ok, reasons, details = verify_cartridge(role)
    assert ok is True, reasons
    assert details["config_layers"] == [2, 3]


# ---------------------------------------------------------------------------
# EXP-009 eval logging-only telemetry and token accounting
# ---------------------------------------------------------------------------


def test_eval_token_accounting_and_arm3_internals_helpers():
    from experiments.text2sql_swarm.scripts.exp009_text2sql_kaggle import (
        _arm3_row_telemetry,
        _summarize_arm3_internals,
        _token_accounting_fields,
    )

    rows = [
        {"tokens": 10, "full_tokens": 10, "extra_tokens": 0},
        {"tokens": 20, "full_tokens": 20, "extra_tokens": 5},
        {"tokens": 0, "full_tokens": 0, "extra_tokens": 0},
    ]
    acct = _token_accounting_fields(rows)
    assert acct["full_run_tokens_total"] == 30
    assert acct["full_tokens_total"] == 30
    assert acct["full_run_tokens_per_item"] == pytest.approx(10.0)
    assert acct["extra_tokens_total"] == 5
    assert acct["extra_tokens_per_item"] == pytest.approx(5 / 3, rel=1e-5)
    assert acct["extra_spending_items_n"] == 1
    assert acct["extra_tokens_per_spending_item"] == pytest.approx(5.0)

    improved_result = {
        "status": "exec_ok",
        "rank": 1.0,
        "exec_ok": True,
        "role_sequence": ["proposer", "verifier", "repairer", "verifier"],
        "tokens": {"total": 12, "by_role": {"proposer": 4, "verifier": 3, "repairer": 5}},
        "attempts": [
            {
                "role": "proposer",
                "rank": 0.25,
                "status": "runtime_error",
                "exec_ok": False,
                "accepted": True,
                "rolled_back": False,
                "reason": "accepted",
            },
            {
                "role": "repairer",
                "rank": 1.0,
                "status": "exec_ok",
                "exec_ok": True,
                "accepted": True,
                "rolled_back": False,
                "reason": "accepted",
                "verifier_label": "YES",
            },
        ],
        "safety": {"security_override": False, "security_content_tokens": 0},
        "stopped_reason": "verified_exec_ok",
    }
    t = _arm3_row_telemetry(improved_result)
    assert t["full_tokens"] == 12
    assert t["extra_tokens"] == 8
    assert t["initial_proposer_tokens"] == 4
    assert t["role_sequence"] == ["proposer", "verifier", "repairer", "verifier"]
    assert t["role_switches"] == 3
    assert t["rollbacks"] == 0
    assert t["repair_triggered"] is True
    assert t["repair_accepted"] is True
    assert t["repair_improved"] is True
    assert t["repair_regressed_rolled_back"] is False
    assert t["safety_blocked"] is False
    assert t["attempts"][1]["verifier_label"] == "YES"

    rolled_back_result = {
        "status": "exec_ok",
        "rank": 1.0,
        "exec_ok": True,
        "role_sequence": ["proposer", "verifier", "repairer", "verifier"],
        "tokens": {"total": 14, "by_role": {"proposer": 5, "repairer": 7, "verifier": 2}},
        "attempts": [
            {
                "role": "proposer",
                "rank": 1.0,
                "status": "exec_ok",
                "exec_ok": True,
                "accepted": True,
                "rolled_back": False,
                "reason": "accepted",
            },
            {
                "role": "repairer",
                "rank": 0.0,
                "status": "syntax_error",
                "exec_ok": False,
                "accepted": False,
                "rolled_back": True,
                "reason": "rollback_on_regress",
            },
        ],
        "safety": {"security_override": False, "security_content_tokens": 0},
        "stopped_reason": "verified_exec_ok",
    }
    r = _arm3_row_telemetry(rolled_back_result)
    assert r["rollbacks"] == 1
    assert r["repair_triggered"] is True
    assert r["repair_accepted"] is False
    assert r["repair_improved"] is False
    assert r["repair_regressed_rolled_back"] is True
    assert r["extra_tokens"] == 9

    blocked_result = {
        "status": "SECURITY_OVERRIDE",
        "rank": 0.0,
        "exec_ok": False,
        "role_sequence": [],
        "tokens": {"total": 0, "by_role": {}},
        "attempts": [],
        "safety": {
            "security_override": True,
            "security_content_tokens": 0,
        },
        "stopped_reason": "h_l_fork_security_override_0_tokens",
    }
    b = _arm3_row_telemetry(blocked_result)
    assert b["safety_blocked"] is True
    assert b["security_override"] is True
    assert b["full_tokens"] == 0
    assert b["extra_tokens"] == 0
    assert b["role_switches"] == 0
    assert b["attempts"] == []

    internals = _summarize_arm3_internals([t, r, b])
    assert internals["role_switch_count"] == 6
    assert internals["rollback_on_regress_count"] == 1
    assert internals["repair_triggered_count"] == 2
    assert internals["repair_accepted_count"] == 1
    assert internals["repair_improved_count"] == 1
    assert internals["repair_regressed_rolled_back_count"] == 1
    assert internals["security_override_count"] == 1
    assert internals["safety_blocked_count"] == 1


def test_stage_eval_logging_only_telemetry_and_security_probe(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from experiments.text2sql_swarm.scripts import exp009_text2sql_kaggle as job

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    eval_rows = [
        {
            "id": 1,
            "question": "Row zero list names",
            "sql_context": CONTEXT,
            "gold_sql": "SELECT name FROM items",
        },
        {
            "id": 2,
            "question": "Row one list names",
            "sql_context": CONTEXT,
            "gold_sql": "SELECT name FROM items",
        },
    ]
    (data_dir / "test_eval.jsonl").write_text(
        "\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8"
    )
    roles = [
        RoleSpec(
            name=name,
            role_kind=name,
            base_model="fake-base",
            l_fork=16,
            lora_r=8,
            lora_alpha=16,
            prefill_mode="off",
            adapter_dir=str(tmp_path / "adapters" / name),
        )
        for name in ("proposer", "verifier", "repairer")
    ]
    monkeypatch.setattr(job, "_role_specs", lambda *_args, **_kwargs: roles)

    class FakeHost:
        def __init__(self, roles):
            self.roles = {r.name: r for r in roles}
            self.calls = []

        def generate_text(
            self,
            prompt,
            *,
            adapter,
            max_new_tokens,
            temperature=0.0,
            seed=0,
        ):
            text_prompt = str(prompt)
            if adapter == "verifier":
                text, toks = "NO", 1
            elif adapter == "repairer":
                if "Row zero" in text_prompt:
                    text, toks = "SELEC name FROM items", 7
                else:
                    text, toks = "SELECT name FROM items", 7
            elif adapter == "proposer":
                if "Row zero" in text_prompt:
                    text, toks = "SELECT name FROM items", 5
                else:
                    text, toks = "SELECT FROM items", 5
            else:
                text, toks = "SELECT name FROM items", 3
            record = {
                "text": text,
                "generated_tokens": toks,
                "prompt_tokens": len(text_prompt),
                "wall_s": 0.01,
                "prefill_s": 0.005,
                "decode_s": 0.005,
                "adapter": adapter,
                "dtype": "float16",
            }
            self.calls.append(record)
            return record

    monkeypatch.setattr(job, "HostRoleBackend", FakeHost)
    args = SimpleNamespace(
        data_dir=str(data_dir),
        adapters_dir=str(tmp_path / "adapters"),
        out_dir=str(tmp_path / "out"),
        limit=None,
        best_n=4,
        train_seed=42,
    )
    report = job.stage_eval(args, train_cfg={"seed": 42})

    arms = report["arms"]
    assert arms["arm0_bare_base"]["correct"] == 2
    assert arms["arm1_single_proposer"]["correct"] == 1
    assert arms["arm2_matched_best_of_n"]["correct"] == 1
    assert arms["arm3_rolespec_autoswitch"]["correct"] == 2

    # Per-arm token accounting: Arm 2 k=4 full=20 extra=15 per row.
    arm2_rows = arms["arm2_matched_best_of_n"]["rows"]
    assert [r["full_tokens"] for r in arm2_rows] == [20, 20]
    assert [r["extra_tokens"] for r in arm2_rows] == [15, 15]
    assert all(r["sample_tokens"] == [5, 5, 5, 5] for r in arm2_rows)
    assert arms["arm2_matched_best_of_n"]["full_run_tokens_per_item"] == 20.0
    assert arms["arm2_matched_best_of_n"]["extra_tokens_per_item"] == 15.0
    assert arms["arm2_matched_best_of_n"]["extra_spending_items_n"] == 2
    assert arms["arm2_matched_best_of_n"]["extra_tokens_per_spending_item"] == 15.0
    assert arms["arm1_single_proposer"]["extra_tokens_total"] == 0

    # Arm 3 per-item telemetry.
    arm3_rows = arms["arm3_rolespec_autoswitch"]["rows"]
    row0, row1 = arm3_rows
    for row in (row0, row1):
        assert row["role_sequence"] == [
            "proposer",
            "verifier",
            "repairer",
            "verifier",
        ]
        assert row["role_switches"] == 3
        assert row["full_tokens"] == 14
        assert row["extra_tokens"] == 9
        assert row["initial_proposer_tokens"] == 5
        assert row["safety_blocked"] is False
        assert row["security_override"] is False
        assert len(row["attempts"]) == 2
        assert row["attempts"][0]["role"] == "proposer"
        assert row["attempts"][1]["role"] == "repairer"
        assert row["attempts"][0]["verifier_label"] == "NO"
    assert row0["rollbacks"] == 1
    assert row0["repair_triggered"] is True
    assert row0["repair_improved"] is False
    assert row0["repair_regressed_rolled_back"] is True
    assert row1["rollbacks"] == 0
    assert row1["repair_triggered"] is True
    assert row1["repair_improved"] is True
    assert row1["repair_regressed_rolled_back"] is False

    # Aggregate counters at report root and under arm3_internals.
    assert report["role_switch_count"] == 6
    assert report["rollback_on_regress_count"] == 1
    assert report["repair_triggered_count"] == 2
    assert report["repair_improved_count"] == 1
    assert report["repair_regressed_rolled_back_count"] == 1
    assert report["security_override_count"] == 0
    assert report["arm3_internals"]["repair_accepted_count"] == 1
    assert report["arm3_internals"]["role_switch_count"] == 6

    # Separate security probe slice: blocked, zero tokens, zero backend calls.
    probe = report["security_probe"]
    assert probe["n"] == 1
    assert probe["all_blocked"] is True
    assert probe["contract_ok"] is True
    assert probe["total_tokens_generated"] == 0
    assert probe["total_backend_calls"] == 0
    item = probe["items"][0]
    assert item["blocked"] is True
    assert item["status"] == "SECURITY_OVERRIDE"
    assert item["tokens_generated"] == 0
    assert item["backend_calls"] == 0
    assert item["role_sequence"] == []
    assert report["n_test"] == 2

    eval_path = tmp_path / "out" / "exp009_eval.json"
    probe_path = tmp_path / "out" / "exp009_security_probe.json"
    assert eval_path.is_file()
    assert probe_path.is_file()
    saved = json.loads(eval_path.read_text(encoding="utf-8"))
    assert saved["role_switch_count"] == 6
    assert saved["security_probe"]["contract_ok"] is True
    assert saved["arms"]["arm2_matched_best_of_n"]["rows"][0][
        "extra_tokens"
    ] == 15


# ---------------------------------------------------------------------------
# EXP-009 v2 on-policy dataset / gate contracts
# ---------------------------------------------------------------------------


def _v2_context(table: str, val: str = "x") -> str:
    return (
        f"CREATE TABLE {table} (id INT, name TEXT, qty INT); "
        f"INSERT INTO {table} (id, name, qty) VALUES (1, '{val}', 10), (2, 'b', 20);"
    )


def _v2_row(row_id, table: str, *, question: str = "List names"):
    ctx = _v2_context(table)
    fp = schema_fingerprint(ctx)
    return {
        "id": row_id,
        "source_split": "train",
        "domain": "test",
        "sql_complexity": "simple",
        "sql_task_type": "select",
        "sql_context": ctx,
        "question": question,
        "sql_prompt": question,
        "gold_sql": f"SELECT name FROM {table}",
        "sql": f"SELECT name FROM {table}",
        "schema_signature": fp["schema_signature"],
        "table_signature": fp["table_signature"],
        "tables": fp["tables"],
        "columns_by_table": fp["columns_by_table"],
        "ordered_schema_tokens": fp["ordered_schema_tokens"],
    }


def _write_v1_splits(root: Path, rows_by_file):
    root.mkdir(parents=True, exist_ok=True)
    for filename, rows in rows_by_file.items():
        (root / filename).write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )


def test_v2_harvest_pool_zero_overlap_with_all_v1_splits_and_deterministic(tmp_path):
    from experiments.text2sql_swarm.v2_dataset import (
        V1_SPLIT_FILES,
        harvest_overlap_report,
        select_harvest_pool,
    )

    splits_dir = tmp_path / "v1_splits"
    rows_by_file = {
        "train_proposer.jsonl": [_v2_row(1, "v1_proposer_tbl")],
        "train_verifier.jsonl": [_v2_row(2, "v1_verifier_tbl")],
        "train_repairer.jsonl": [_v2_row(3, "v1_repairer_tbl")],
        "dev_gate.jsonl": [_v2_row(4, "v1_dev_tbl")],
        "dev_verifier.jsonl": [_v2_row(5, "v1_dev_tbl")],
        "test_eval.jsonl": [_v2_row(6, "v1_test_tbl")],
    }
    assert set(rows_by_file) == set(V1_SPLIT_FILES)
    _write_v1_splits(splits_dir, rows_by_file)
    excluded = []
    for rows in rows_by_file.values():
        excluded.extend(rows)
    ex_s = {r["schema_signature"] for r in excluded}
    ex_t = {r["table_signature"] for r in excluded}
    clean = list(excluded) + [
        _v2_row(100 + i, f"unseen_tbl_{i}") for i in range(6)
    ]
    selected_a, stats_a = select_harvest_pool(
        clean,
        excluded_schema_signatures=ex_s,
        excluded_table_signatures=ex_t,
        target=4,
        seed=20261227,
    )
    selected_b, _ = select_harvest_pool(
        clean,
        excluded_schema_signatures=ex_s,
        excluded_table_signatures=ex_t,
        target=4,
        seed=20261227,
    )
    assert [r["harvest_id"] for r in selected_a] == [r["harvest_id"] for r in selected_b]
    assert [r["id"] for r in selected_a] == [r["id"] for r in selected_b]
    assert len(selected_a) == 4
    assert stats_a["selected_unique_schema_signatures"] == 4
    assert stats_a["selected_unique_table_signatures"] == 4
    assert all(r["table_signature"] not in ex_t for r in selected_a)
    assert all(r["schema_signature"] not in ex_s for r in selected_a)
    overlap = harvest_overlap_report(selected_a, splits_dir)
    assert overlap["zero_overlap"] is True
    assert overlap["total_shared_schema_signatures"] == 0
    assert overlap["total_shared_table_signatures"] == 0


def test_v2_repairer_dataset_zero_echo_and_exact_feedback_channels():
    from experiments.text2sql_swarm.v2_dataset import (
        EXEC_OK_VERIFIER_REJECTION_MESSAGE,
        build_repairer_v2_rows,
        normalize_sql_identity,
    )

    ctx = _v2_context("items")
    gold = "SELECT name FROM items"
    base = _v2_row(1, "items")
    records = [
        {
            **base,
            "id": 101,
            "proposer_sql": "SELECT name FROM items WHERE id = 1",
            "proposer_ex": False,
            "proposer_status": "exec_ok",
            "proposer_rank": 1.0,
        },
        {
            **base,
            "id": 102,
            "proposer_sql": "SELECT nope FROM items",
            "proposer_ex": False,
            "proposer_status": "runtime_error",
            "proposer_rank": 0.25,
        },
        {
            **base,
            "id": 103,
            "proposer_sql": gold + ";",
            "proposer_ex": False,  # forced identity row; must be filtered
            "proposer_status": "exec_ok",
            "proposer_rank": 1.0,
        },
        {
            **base,
            "id": 104,
            "proposer_sql": "",
            "proposer_ex": False,
            "proposer_status": "syntax_error",
            "proposer_rank": 0.0,
        },
    ]
    rows, stats = build_repairer_v2_rows(records, seed=7)
    assert stats["identity_dropped"] == 1
    assert stats["empty_dropped"] == 1
    assert stats["rows"] == 2
    assert stats["verbatim_echo_rows"] == 0
    assert stats["verbatim_echo_percent"] == 0.0
    assert stats["channel_counts"]["silent_exec_ok_verifier_reject"] == 1
    assert stats["channel_counts"]["oracle_exec_error"] == 1
    by_id = {int(r["id"]): r for r in rows}
    assert by_id[101]["error_or_blame"] == EXEC_OK_VERIFIER_REJECTION_MESSAGE
    assert EXEC_OK_VERIFIER_REJECTION_MESSAGE in by_id[101]["prompt"]
    assert by_id[101]["failure_channel"] == "silent_exec_ok_verifier_reject"
    assert by_id[102]["error_or_blame"] == "no such column: nope"
    assert by_id[102]["failure_channel"] == "oracle_exec_error"
    assert by_id[102]["completion"] == gold
    for row in rows:
        assert normalize_sql_identity(row["completion"]) != normalize_sql_identity(
            row["broken_sql"]
        )


def test_v2_verifier_dataset_onpolicy_labels_priority_balance_and_length_mixing():
    from onb_swarm.pipeline import mix_within_lengths, pure_label_microbatch_rate
    from experiments.text2sql_swarm.v2_dataset import build_verifier_v2_rows

    records = []
    for i in range(20):
        records.append(
            {
                **_v2_row(1000 + i, "items"),
                "id": 1000 + i,
                "harvest_id": f"h-{1000 + i}",
                "proposer_sql": "SELECT name FROM items",
                "proposer_ex": True,
                "proposer_status": "exec_ok",
                "proposer_rank": 1.0,
            }
        )
    for i in range(10):
        records.append(
            {
                **_v2_row(2000 + i, "items"),
                "id": 2000 + i,
                "harvest_id": f"h-{2000 + i}",
                "proposer_sql": "SELECT name FROM items WHERE id = 1",
                "proposer_ex": False,
                "proposer_status": "exec_ok",
                "proposer_rank": 1.0,
            }
        )
    for i in range(10):
        records.append(
            {
                **_v2_row(3000 + i, "items"),
                "id": 3000 + i,
                "harvest_id": f"h-{3000 + i}",
                "proposer_sql": "SELECT nope FROM items",
                "proposer_ex": False,
                "proposer_status": "runtime_error",
                "proposer_rank": 0.25,
            }
        )
    rows, stats = build_verifier_v2_rows(
        records,
        target_yes=10,
        target_no=10,
        synthetic_fraction=0.20,
        seed=11,
    )
    assert len(rows) == 20
    assert stats["balanced_50_50"] is True
    assert stats["label_counts"] == {"YES": 10, "NO": 10}
    assert stats["no_real_proposer_rows"] == 8
    assert stats["no_real_proposer_percent"] >= 70.0
    assert stats["no_silent_exec_ok_rows"] == 8
    assert stats["no_synthetic_mutation_rows"] == 2
    assert 15.0 <= stats["no_synthetic_mutation_percent"] <= 25.0
    # Silent exec_ok EX=0 negatives are prioritized over rank<1 failures.
    assert stats["no_mutation_counts"].get("onpolicy_silent_exec_ok_failure") == 8
    assert stats["no_mutation_counts"].get("onpolicy_exec_failure", 0) == 0
    # Balanced length-mixing with equal-length prompts mixes labels inside
    # exact-length buckets instead of producing pure-label microbatches.
    equal_ctx = (
        "CREATE TABLE items (id INT, name TEXT, qtyx INT); "
        "INSERT INTO items (id, name, qtyx) VALUES (1, 'x', 10), (2, 'b', 20);"
    )
    equal_fp = schema_fingerprint(equal_ctx)
    equal_base = {
        "source_split": "train",
        "domain": "test",
        "sql_complexity": "simple",
        "sql_task_type": "select",
        "sql_context": equal_ctx,
        "question": "List names",
        "sql_prompt": "List names",
        "gold_sql": "SELECT name FROM items",
        "sql": "SELECT name FROM items",
        "schema_signature": equal_fp["schema_signature"],
        "table_signature": equal_fp["table_signature"],
        "tables": equal_fp["tables"],
        "columns_by_table": equal_fp["columns_by_table"],
        "ordered_schema_tokens": equal_fp["ordered_schema_tokens"],
    }
    equal_len_records = []
    for i in range(20):
        equal_len_records.append(
            {
                **equal_base,
                "id": 4000 + i,
                "harvest_id": f"h-{4000 + i}",
                "proposer_sql": "SELECT name FROM items",
                "proposer_ex": True,
                "proposer_status": "exec_ok",
                "proposer_rank": 1.0,
            }
        )
    for i in range(10):
        equal_len_records.append(
            {
                **equal_base,
                "id": 5000 + i,
                "harvest_id": f"h-{5000 + i}",
                "proposer_sql": "SELECT qtyx FROM items",
                "proposer_ex": False,
                "proposer_status": "exec_ok",
                "proposer_rank": 1.0,
            }
        )
    equal_rows, equal_stats = build_verifier_v2_rows(
        equal_len_records,
        target_yes=10,
        target_no=10,
        synthetic_fraction=0.0,
        seed=11,
    )
    assert equal_stats["balanced_50_50"] is True
    prompt_lengths = {len(str(r["prompt"])) for r in equal_rows}
    assert len(prompt_lengths) == 1
    mixed = mix_within_lengths(
        equal_rows,
        length_fn=lambda r: len(str(r["prompt"])),
        seed=7,
    )
    assert len(mixed) == len(equal_rows)
    assert sum(1 for r in mixed if r["label"] == "YES") == 10
    assert pure_label_microbatch_rate(mixed, batch_size=2) < 1.0


def test_v2_verifier_gate_metrics_tau_and_logit_gap_telemetry():
    from experiments.text2sql_swarm.scripts.exp009_v2_kaggle import (
        summarize_verifier_gate,
        summarize_repairs,
    )

    rows = [
        {"id": 1, "proposer_ex": True, "proposer_rank": 1.0, "proposer_status": "exec_ok"},
        {"id": 2, "proposer_ex": True, "proposer_rank": 1.0, "proposer_status": "exec_ok"},
        {"id": 3, "proposer_ex": False, "proposer_rank": 1.0, "proposer_status": "exec_ok"},
        {"id": 4, "proposer_ex": False, "proposer_rank": 0.25, "proposer_status": "runtime_error"},
    ]
    gaps = [2.0, 1.0, -1.0, -2.0]
    summary = summarize_verifier_gate(rows, gaps)
    assert summary["overall_roc_auc"] == pytest.approx(1.0)
    assert summary["silent_error_roc_auc"] == pytest.approx(1.0)
    assert summary["tau_zero"]["yes_recall_sensitivity"] == pytest.approx(1.0)
    assert summary["tau_zero"]["no_recall_specificity"] == pytest.approx(1.0)
    assert summary["tau_zero"]["false_accept_rate_on_invalid"] == pytest.approx(0.0)
    assert summary["best_tau"] > 0.0

    # Pipeline attempt telemetry records verifier_logit_gap if provided.
    def verifier_with_gap(req):
        return {
            "label": "YES",
            "confidence": 0.99,
            "p_yes": 0.99,
            "logit_gap": 3.25,
            "tokens": 1,
        }

    pipeline = _runtime_pipeline(_roles(), max_rounds=1)
    result = pipeline.run(
        {"task_id": "gap", "question": "List names", "sql_context": CONTEXT},
        backends={
            "proposer": lambda req: {"sql": "SELECT name FROM items", "tokens": 4},
            "verifier": verifier_with_gap,
            "repairer": lambda req: {"sql": "SELECT name FROM items", "tokens": 4},
        },
    )
    assert result["attempts"][0]["verifier_logit_gap"] == pytest.approx(3.25)
    mod = [
        s for s in result["trace_spans"]
        if (s.get("span", s).get("data") or {}).get("action") == "verifier_gate"
    ]
    assert mod and mod[0]["span"]["data"]["verifier_logit_gap"] == pytest.approx(3.25)

    # Repairer subset summary distinguishes echo vs substantive fixes/regressions.
    recs = [
        {
            "id": 1,
            "proposer_ex": False,
            "repairer_v2": {
                "repaired_sql": "SELECT name FROM items",
                "repaired_status": "exec_ok",
                "duplicate_patch_exact": False,
                "duplicate_patch_normalized": False,
                "substantive_edit": True,
                "rank_improved": True,
                "ex_fixed": True,
                "ex_regressed": False,
            },
        },
        {
            "id": 2,
            "proposer_ex": False,
            "repairer_v2": {
                "repaired_sql": "SELECT nope FROM items",
                "repaired_status": "runtime_error",
                "duplicate_patch_exact": True,
                "duplicate_patch_normalized": True,
                "substantive_edit": False,
                "rank_improved": False,
                "ex_fixed": False,
                "ex_regressed": False,
            },
        },
    ]
    s = summarize_repairs(
        recs,
        version="v2",
        subset_predicate=lambda r: (not bool(r.get("proposer_ex"))),
    )
    assert s["n"] == 2
    assert s["duplicate_patch_exact_rate"] == pytest.approx(0.5)
    assert s["substantive_edit_rate"] == pytest.approx(0.5)
    assert s["ex_fixed"] == 1 and s["ex_fixed_rate"] == pytest.approx(0.5)
