"""Focused tests for EXP-011 Semantic-BI QueryIR compiler, oracle and benchmark."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onb_swarm.semantic_sql import (  # noqa: E402
    Column,
    Dimension,
    ForeignKey,
    IRValidationError,
    Metric,
    MetricComponent,
    RankRollback,
    SemanticGuardOracle,
    SemanticLayer,
    SemanticSQLError,
    Table,
    build_queryir_gbnf,
    compile_ir_to_sql,
    execute_select,
    extract_ir_regex,
    extract_numeric_mentions,
    rows_equal,
    run_lints,
    validate_ir_detailed,
)
from experiments.semantic_sql.benchmark import (  # noqa: E402
    _question_tokens,
    question_skeleton,
    schema_name_tokens,
)
from experiments.semantic_sql.schemas import (  # noqa: E402
    DEV_SCHEMA_NAMES,
    TEST_SCHEMA_NAMES,
    all_schemas,
    build_schema_db,
)

ARTIFACTS = REPO_ROOT / "experiments" / "semantic_sql" / "artifacts"


def _load_rows(name: str) -> List[Dict[str, Any]]:
    with (ARTIFACTS / f"{name}.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@pytest.fixture(scope="module")
def layers():
    return all_schemas()


@pytest.fixture(scope="module")
def dev_rows():
    return _load_rows("dev")


@pytest.fixture(scope="module")
def test_rows():
    return _load_rows("test")


def _db(layer_name: str, tmp_path: Path, variant: str = "primary") -> Path:
    layer = all_schemas()[layer_name]
    path = tmp_path / f"{layer_name}_{variant}.sqlite"
    build_schema_db(layer, path, variant=variant)
    return path


# ---------------------------------------------------------------------------
# Valid IR compilation
# ---------------------------------------------------------------------------


def test_single_table_compile_and_execute(layers, tmp_path):
    layer = layers["projects_hr"]
    ir = {
        "metrics": ["total_project_budget"],
        "dimensions": ["project_status"],
        "filters": [],
        "order_by": [],
        "limit": None,
        "having": [],
    }
    sql = compile_ir_to_sql(ir, layer)
    assert sql.startswith("SELECT ")
    assert "FROM \"projects\"" in sql
    assert "GROUP BY" in sql
    rows, err = execute_select(_db("projects_hr", tmp_path), sql)
    assert err is None and rows


def test_three_hop_fk_join_compile(layers, tmp_path):
    layer = layers["healthcare_appointments"]
    ir = {
        "metrics": ["total_paid_amount"],
        "dimensions": ["clinic_name"],
        "filters": [],
        "order_by": [],
        "limit": None,
        "having": [],
    }
    sql = compile_ir_to_sql(ir, layer)
    assert sql.count(" JOIN ") == 3
    rows, err = execute_select(_db("healthcare_appointments", tmp_path), sql)
    assert err is None and rows


def test_composite_ratio_and_having_compile(layers, tmp_path):
    layer = layers["saas_billing"]
    ir = {
        "metrics": ["discount_rate"],
        "dimensions": ["account_country"],
        "filters": [{"field": "account_status", "op": "=", "value": "active"}],
        "order_by": [{"field": "discount_rate", "dir": "DESC"}],
        "limit": 2,
        "having": [{"metric": "discount_rate", "op": ">", "value": 0.0}],
    }
    sql = compile_ir_to_sql(ir, layer)
    assert "NULLIF" in sql
    assert "HAVING" in sql
    assert "ORDER BY" in sql and "LIMIT 2" in sql
    rows, err = execute_select(_db("saas_billing", tmp_path), sql)
    assert err is None and rows


def test_union_all_metric_compile(layers, tmp_path):
    layer = layers["sports_league"]
    ir = {
        "metrics": ["total_games"],
        "dimensions": ["participating_team"],
        "filters": [{"field": "season_year", "op": "=", "value": 2021}],
        "order_by": [{"field": "total_games", "dir": "DESC"}],
        "limit": 3,
        "having": [],
    }
    sql = compile_ir_to_sql(ir, layer)
    assert "UNION ALL" in sql
    assert "GROUP BY" in sql
    rows, err = execute_select(_db("sports_league", tmp_path), sql)
    assert err is None and rows


def test_dynamic_gbnf_enumerates_schema(layers):
    layer = layers["saas_billing"]
    grammar = build_queryir_gbnf(layer)
    assert grammar.startswith("root ::=")
    for metric in layer.metrics:
        assert metric in grammar
    for dim in layer.dimensions:
        assert dim in grammar
    assert 'ASC' in grammar and 'DESC' in grammar
    assert 'BETWEEN' in grammar and 'IN' in grammar


# ---------------------------------------------------------------------------
# Closed-world safety
# ---------------------------------------------------------------------------


def test_unknown_keys_metrics_dimensions_rejected(layers):
    layer = layers["saas_billing"]
    base = {
        "metrics": ["gross_revenue"],
        "dimensions": [],
        "filters": [],
        "order_by": [],
        "limit": None,
        "having": [],
    }
    bad_key = dict(base, sql="SELECT * FROM accounts")
    issues = validate_ir_detailed(bad_key, layer)
    assert any(i.blame_id.startswith("ir_unknown_key:sql") for i in issues)
    bad_metric = dict(base, metrics=["not_a_metric"])
    issues = validate_ir_detailed(bad_metric, layer)
    assert "unknown_metric:not_a_metric" in [i.blame_id for i in issues]
    bad_dim = dict(base, dimensions=["not_a_dim"])
    issues = validate_ir_detailed(bad_dim, layer)
    assert "unknown_dimension:not_a_dim" in [i.blame_id for i in issues]
    with pytest.raises(IRValidationError):
        compile_ir_to_sql(bad_metric, layer)


def test_disconnected_tables_fail_closed():
    a = Table("alpha", (Column("id", "int", primary_key=True), Column("v", "int")))
    b = Table("beta", (Column("id", "int", primary_key=True), Column("w", "int")))
    layer = SemanticLayer(
        name="tiny",
        tables=(a, b),
        foreign_keys=(),
        dimensions=(Dimension("alpha_v", "alpha", "v", "int", "Alpha value"),),
        metrics=(
            Metric(
                name="beta_sum",
                description="Sum of beta values",
                components=(MetricComponent("v", "beta", "SUM", "{t}.w"),),
            ),
        ),
    )
    ir = {
        "metrics": ["beta_sum"],
        "dimensions": ["alpha_v"],
        "filters": [],
        "order_by": [],
        "limit": None,
        "having": [],
    }
    with pytest.raises(SemanticSQLError) as exc:
        compile_ir_to_sql(ir, layer)
    assert any(b.startswith("unreachable_join") for b in exc.value.blame_ids)


def test_sql_injection_literal_escaping(layers, tmp_path):
    layer = layers["saas_billing"]
    db = _db("saas_billing", tmp_path)
    payload = "Germany'; DROP TABLE accounts; --"
    ir = {
        "metrics": ["active_account_count"],
        "dimensions": [],
        "filters": [{"field": "account_country", "op": "=", "value": payload}],
        "order_by": [],
        "limit": None,
        "having": [],
    }
    sql = compile_ir_to_sql(ir, layer)
    assert "''" in sql  # escaped single quote
    rows, err = execute_select(db, sql)
    assert err is None and rows is not None
    check, cerr = execute_select(db, 'SELECT COUNT(*) FROM "accounts"')
    assert cerr is None and check and check[0][0] > 0


def test_type_operator_mismatch_rejected(layers):
    layer = layers["saas_billing"]
    base = {
        "metrics": ["gross_revenue"],
        "dimensions": [],
        "filters": [],
        "order_by": [],
        "limit": None,
        "having": [],
    }
    bad_like = dict(
        base,
        filters=[{"field": "invoice_gross_amount", "op": "LIKE", "value": "x%"}],
    )
    issues = validate_ir_detailed(bad_like, layer)
    assert any(b.startswith("type_mismatch:invoice_gross_amount LIKE") for b in [i.blame_id for i in issues])
    bad_cmp = dict(
        base,
        filters=[{"field": "account_country", "op": ">", "value": 5}],
    )
    issues = validate_ir_detailed(bad_cmp, layer)
    assert any(b.startswith("type_mismatch:account_country >") for b in [i.blame_id for i in issues])
    bad_in = dict(
        base,
        filters=[{"field": "account_country", "op": "IN", "value": []}],
    )
    issues = validate_ir_detailed(bad_in, layer)
    assert any(b.startswith("empty_in_list:account_country") for b in [i.blame_id for i in issues])
    bad_dir = dict(base, order_by=[{"field": "gross_revenue", "dir": "UP"}])
    issues = validate_ir_detailed(bad_dir, layer)
    assert any(b.startswith("invalid_sort_dir:UP") for b in [i.blame_id for i in issues])


# ---------------------------------------------------------------------------
# Grounding / intent lints
# ---------------------------------------------------------------------------


def test_lint_missing_year_and_normalized_numbers(layers):
    layer = layers["saas_billing"]
    ir_no_year = {
        "metrics": ["gross_revenue"],
        "dimensions": [],
        "filters": [],
        "order_by": [],
        "limit": None,
        "having": [],
    }
    findings = run_lints("How much revenue was booked before 2022?", ir_no_year, layer)
    assert "missing_question_year:2022" in [f.blame_id for f in findings]

    # normalize word/shorthand numbers
    assert any(v == 5 for v, _, _ in extract_numeric_mentions("at least five users"))
    assert any(v == 500_000 for v, _, _ in extract_numeric_mentions("at least 500k"))
    assert any(v == 500_000 for v, _, _ in extract_numeric_mentions("half a million"))
    assert any(v == 12 for v, _, _ in extract_numeric_mentions("a dozen"))

    ir_wrong_num = dict(
        ir_no_year,
        filters=[{"field": "invoice_gross_amount", "op": ">=", "value": 500001}],
    )
    findings = run_lints(
        "How much revenue at least half a million?", ir_wrong_num, layer
    )
    assert "missing_numeric_value:500000" in [f.blame_id for f in findings]


def test_lint_top_k_missing_order_or_limit(layers):
    layer = layers["saas_billing"]
    ir = {
        "metrics": ["gross_revenue"],
        "dimensions": ["account_country"],
        "filters": [],
        "order_by": [],
        "limit": None,
        "having": [],
    }
    findings = run_lints("Show the top 5 account_country rows by gross_revenue.", ir, layer)
    ids = [f.blame_id for f in findings]
    assert "missing_order_by_for_top_k:5" in ids
    assert "missing_limit_for_top_k:5" in ids


def test_gold_lint_fp_zero_and_gold_parity(layers, dev_rows, test_rows):
    rows = dev_rows + test_rows
    assert len(rows) == 192
    for row in rows:
        layer = layers[row["schema"]]
        ir = row["gold_ir"]
        assert run_lints(row["question"], ir, layer) == [], row["id"]
        sql = compile_ir_to_sql(ir, layer)
        assert sql == row["gold_sql"]
        for variant in ("primary", "hidden"):
            db = ARTIFACTS / "dbs" / f"{row['schema']}_{variant}.sqlite"
            gold_rows, gerr = execute_select(db, row["gold_sql"])
            pred_rows, perr = execute_select(db, sql)
            assert gerr is None and perr is None
            assert rows_equal(
                gold_rows or [],
                pred_rows or [],
                ordered=bool(ir.get("order_by")),
            ), (row["id"], variant)
        oracle = SemanticGuardOracle(layer)
        res = oracle.score(
            row["question"], ir, ARTIFACTS / "dbs" / f"{row['schema']}_primary.sqlite"
        )
        assert res.rank == 1.00, (row["id"], res.blame_ids)


# ---------------------------------------------------------------------------
# Rollback on regress
# ---------------------------------------------------------------------------


def test_rollback_on_regress_with_semantic_guard_oracle(layers, tmp_path):
    layer = layers["saas_billing"]
    db = _db("saas_billing", tmp_path)
    oracle = SemanticGuardOracle(layer)
    question = "What is gross_revenue for invoices before 2022?"
    good = {
        "metrics": ["gross_revenue"],
        "dimensions": [],
        "filters": [{"field": "invoice_issue_date", "op": "<", "value": "2022-01-01"}],
        "order_by": [],
        "limit": None,
        "having": [],
    }
    bad_metric = dict(good, metrics=["not_a_metric"])
    bad_lint = dict(good, filters=[])
    r_bad = oracle.score(question, bad_metric, db)
    r_good = oracle.score(question, good, db)
    r_lint = oracle.score(question, bad_lint, db)
    assert r_bad.rank == 0.25
    assert r_good.rank == 1.00
    assert r_lint.rank == 0.60
    rollback = RankRollback()
    assert rollback.consider(r_bad.rank, "bad") is True
    assert rollback.best_rank == 0.25
    assert rollback.consider(r_good.rank, "good") is True
    assert rollback.best_payload == "good"
    assert rollback.consider(r_lint.rank, "lint") is False
    assert rollback.best_rank == 1.00 and rollback.best_payload == "good"
    assert rollback.rollbacks_fired == 1


# ---------------------------------------------------------------------------
# Arm R regex baseline
# ---------------------------------------------------------------------------


def test_regex_baseline_deterministic_and_no_gold_cheating(layers, tmp_path):
    layer = layers["saas_billing"]
    q = "What is net_revenue by plan_tier for account_status active?"
    ir1 = extract_ir_regex(q, layer)
    ir2 = extract_ir_regex(q, layer)
    assert ir1 == ir2
    assert isinstance(ir1, dict)
    assert set(ir1) == {"metrics", "dimensions", "filters", "order_by", "limit", "having"}
    # It must be a pure function of (question, schema layer): on a paraphrase
    # with zero lexical overlap it cannot conjure the hidden gold metric.
    para = "What was the final earnings figure after reductions and levies for firms based in Germany?"
    ir_para = extract_ir_regex(para, layer)
    assert ir_para == extract_ir_regex(para, layer)
    assert ir_para["metrics"] == []
    # Lexical extraction compiles (or fails validation as an ordinary baseline,
    # never by reading gold metadata).
    if ir1["metrics"]:
        try:
            sql = compile_ir_to_sql(ir1, layer)
            db = _db("saas_billing", tmp_path)
            rows, err = execute_select(db, sql)
            assert err is None and rows is not None
        except SemanticSQLError:
            pass


# ---------------------------------------------------------------------------
# Split / leakage audits
# ---------------------------------------------------------------------------


def test_zero_schema_table_template_overlap_and_lexical_audit(
    layers, dev_rows, test_rows
):
    dev_names = set()
    test_names = set()
    for s in DEV_SCHEMA_NAMES:
        dev_names.update(layers[s].tables)
        dev_names.update(layers[s].metrics)
        dev_names.update(layers[s].dimensions)
    for s in TEST_SCHEMA_NAMES:
        test_names.update(layers[s].tables)
        test_names.update(layers[s].metrics)
        test_names.update(layers[s].dimensions)
    assert dev_names & test_names == set()
    assert not set(DEV_SCHEMA_NAMES) & set(TEST_SCHEMA_NAMES)

    dev_skel = {question_skeleton(r["question"], layers[r["schema"]]) for r in dev_rows}
    test_skel = {question_skeleton(r["question"], layers[r["schema"]]) for r in test_rows}
    assert dev_skel & test_skel == set()

    paraphrase_rows = [
        r for r in dev_rows + test_rows if r["slice"] == "paraphrase_synonym"
    ]
    assert len(paraphrase_rows) == 48
    for row in paraphrase_rows:
        layer = layers[row["schema"]]
        overlap = _question_tokens(row["question"]) & schema_name_tokens(layer)
        assert overlap == set(), (row["id"], row["question"], sorted(overlap))

    audit = json.loads((ARTIFACTS / "audit.json").read_text(encoding="utf-8"))
    assert audit["schema_name_overlap_dev_test"] == []
    assert audit["template_skeleton_overlap"]["shared_count"] == 0
    assert audit["paraphrase_lexical_overlap"]["violations"] == []
    assert audit["gold_invariants"]["gold_oracle_rank_1_percent"] == 100.0
    assert audit["gold_invariants"]["lint_fp_on_gold_percent"] == 0.0
    assert audit["hidden_db_mutation_distinguishability"]["wrong_metric"][
        "distinguishability_percent"
    ] == 100.0
