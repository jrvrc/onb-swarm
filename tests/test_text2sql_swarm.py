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
