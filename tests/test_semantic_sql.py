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
    QUERYIR_FEWSHOT_TOY,
    RankRollback,
    SemanticGuardOracle,
    SemanticLayer,
    SemanticSQLError,
    Table,
    TOP_LEVEL_IR_KEYS,
    build_queryir_gbnf,
    build_queryir_prompt,
    build_queryir_repair_prompt,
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


# ---------------------------------------------------------------------------
# EXP-011 Phase-1 fix: typed field-conditioned GBNF + compact grounded prompt
# ---------------------------------------------------------------------------


def _gbnf_read_literal(text: str, pos: int):
    pos += 1
    out = []
    while pos < len(text):
        ch = text[pos]
        if ch == '"':
            return "".join(out), pos + 1
        if ch == "\\":
            pos += 1
            esc = text[pos]
            if esc == "n":
                out.append("\n")
            elif esc == "r":
                out.append("\r")
            elif esc == "t":
                out.append("\t")
            elif esc == "x":
                out.append(chr(int(text[pos + 1 : pos + 3], 16)))
                pos += 2
            else:
                out.append(esc)
            pos += 1
        else:
            out.append(ch)
            pos += 1
    raise ValueError("unterminated GBNF literal")


def _gbnf_read_class(text: str, pos: int):
    pos += 1
    out = ["["]
    while pos < len(text):
        ch = text[pos]
        if ch == "]":
            out.append("]")
            return "".join(out), pos + 1
        if ch == "\\":
            nxt = text[pos + 1]
            if nxt == '"':
                out.append('"')
            elif nxt == "\\":
                out.append("\\\\")
            elif nxt in ("/",):
                out.append(nxt)
            elif nxt == "n":
                out.append("\\n")
            elif nxt == "t":
                out.append("\\t")
            elif nxt == "r":
                out.append("\\r")
            else:
                out.append("\\" + nxt)
            pos += 2
        else:
            out.append(ch)
            pos += 1
    raise ValueError("unterminated GBNF class")


def _gbnf_tokenize(body: str):
    toks = []
    i = 0
    while i < len(body):
        ch = body[i]
        if ch.isspace():
            i += 1
        elif ch == '"':
            lit, i = _gbnf_read_literal(body, i)
            toks.append(("lit", lit))
        elif ch == "[":
            cls, i = _gbnf_read_class(body, i)
            toks.append(("class", cls))
        elif ch in "()|?*+":
            toks.append(("op", ch))
            i += 1
        elif ch.isalnum() or ch in "_-":
            j = i
            while j < len(body) and (body[j].isalnum() or body[j] in "_-"):
                j += 1
            toks.append(("ref", body[i:j]))
            i = j
        else:
            raise ValueError(f"unsupported GBNF char {ch!r} in {body!r}")
    return toks


class _GbnfParser:
    def __init__(self, toks):
        self.toks = toks
        self.i = 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take(self):
        tok = self.toks[self.i]
        self.i += 1
        return tok

    def parse_alt(self):
        parts = [self.parse_seq()]
        while self.peek() == ("op", "|"):
            self.take()
            parts.append(self.parse_seq())
        return ("alt", parts) if len(parts) > 1 else parts[0]

    def parse_seq(self):
        items = []
        while True:
            tok = self.peek()
            if tok is None or tok == ("op", "|") or tok == ("op", ")"):
                break
            items.append(self.parse_post())
        if not items:
            return ("seq", [])
        return ("seq", items) if len(items) > 1 else items[0]

    def parse_post(self):
        atom = self.parse_atom()
        tok = self.peek()
        if tok is not None and tok[0] == "op" and tok[1] in "?*+":
            self.take()
            return ("post", tok[1], atom)
        return atom

    def parse_atom(self):
        tok = self.take()
        if tok == ("op", "("):
            inner = self.parse_alt()
            assert self.take() == ("op", ")")
            return inner
        if tok[0] in ("lit", "class", "ref"):
            return tok
        raise ValueError(f"unexpected GBNF token {tok!r}")


def _gbnf_to_regex(grammar: str):
    rules = {}
    for line in grammar.splitlines():
        line = line.strip()
        if not line:
            continue
        name, body = line.split(" ::= ", 1)
        rules[name.strip()] = _GbnfParser(_gbnf_tokenize(body)).parse_alt()
    cache = {}

    def expand_node(node, stack):
        kind = node[0]
        if kind == "lit":
            return re.escape(node[1])
        if kind == "class":
            return node[1]
        if kind == "ref":
            name = node[1]
            if name not in cache:
                assert name not in stack, f"cyclic GBNF rule {name}"
                cache[name] = expand_node(rules[name], stack + (name,))
            return "(?:" + cache[name] + ")"
        if kind == "seq":
            return "".join(expand_node(x, stack) for x in node[1])
        if kind == "alt":
            return "(?:" + "|".join(expand_node(x, stack) for x in node[1]) + ")"
        if kind == "post":
            return "(?:" + expand_node(node[2], stack) + ")" + node[1]
        raise ValueError(kind)

    return re.compile(expand_node(rules["root"], ()))


def _canonical_ir_json(ir: Dict[str, Any]) -> str:
    ordered = {k: ir[k] for k in TOP_LEVEL_IR_KEYS}
    ordered["filters"] = [
        {"field": f["field"], "op": f["op"], "value": f["value"]}
        for f in ir.get("filters", [])
    ]
    ordered["order_by"] = [
        {"field": o["field"], "dir": o["dir"]} for o in ir.get("order_by", [])
    ]
    ordered["having"] = [
        {"metric": h["metric"], "op": h["op"], "value": h["value"]}
        for h in ir.get("having", [])
    ]
    return json.dumps(ordered, ensure_ascii=False, separators=(",", ":"))


def test_typed_gbnf_enforces_field_types_and_ops(layers):
    saas_re = _gbnf_to_regex(build_queryir_gbnf(layers["saas_billing"]))
    base = {
        "metrics": ["gross_revenue"],
        "dimensions": [],
        "filters": [],
        "order_by": [],
        "limit": None,
        "having": [],
    }

    def matches(ir, regex=saas_re):
        return bool(regex.fullmatch(_canonical_ir_json(ir)))

    # int dimension (seats): JSON integer yes; quoted string or float rejected.
    assert matches(dict(base, filters=[{"field": "seats", "op": "=", "value": 2021}]))
    assert not matches(dict(base, filters=[{"field": "seats", "op": "=", "value": "2021"}]))
    assert not matches(dict(base, filters=[{"field": "seats", "op": "=", "value": 2021.5}]))
    # float dimension: JSON number (int or decimal) yes; quoted string rejected.
    assert matches(
        dict(base, filters=[{"field": "invoice_gross_amount", "op": ">=", "value": 500000}])
    )
    assert matches(
        dict(base, filters=[{"field": "invoice_gross_amount", "op": ">=", "value": 0.5}])
    )
    assert not matches(
        dict(base, filters=[{"field": "invoice_gross_amount", "op": ">=", "value": "500000"}])
    )
    # date dimension: quoted ISO date yes; partial/unquoted rejected.
    assert matches(
        dict(base, filters=[{"field": "invoice_issue_date", "op": "<", "value": "2022-01-01"}])
    )
    assert not matches(
        dict(base, filters=[{"field": "invoice_issue_date", "op": "<", "value": "2022"}])
    )
    # str dimension: quoted string yes; incompatible operator rejected.
    assert matches(
        dict(base, filters=[{"field": "account_country", "op": "=", "value": "Germany"}])
    )
    assert matches(dict(base, filters=[{"field": "account_country", "op": "LIKE", "value": "Ger%"}]))
    assert not matches(
        dict(base, filters=[{"field": "account_country", "op": ">", "value": 5}])
    )
    assert not matches(
        dict(base, filters=[{"field": "mrr", "op": "LIKE", "value": "x%"}])
    )
    # IN / BETWEEN typed lists.
    assert matches(
        dict(
            base,
            filters=[{"field": "account_country", "op": "IN", "value": ["Germany", "US"]}],
        )
    )
    assert not matches(
        dict(
            base,
            filters=[{"field": "account_country", "op": "IN", "value": [2021, 2022]}],
        )
    )
    assert matches(
        dict(
            base,
            filters=[{"field": "invoice_gross_amount", "op": "BETWEEN", "value": [100, 500]}],
        )
    )
    assert not matches(
        dict(
            base,
            filters=[{"field": "account_country", "op": "BETWEEN", "value": ["A", "B"]}],
        )
    )

    # bool field: JSON true/false yes; quoted strings rejected.
    eco_re = _gbnf_to_regex(build_queryir_gbnf(layers["ecommerce_orders"]))
    eco_base = dict(base, metrics=["gross_sales"])
    assert matches(
        dict(
            eco_base,
            filters=[{"field": "product_active_flag", "op": "=", "value": True}],
        ),
        eco_re,
    )
    assert not matches(
        dict(
            eco_base,
            filters=[{"field": "product_active_flag", "op": "=", "value": "true"}],
        ),
        eco_re,
    )


def test_gbnf_forbids_union_and_nonunion_metric_mix(layers):
    sports_re = _gbnf_to_regex(build_queryir_gbnf(layers["sports_league"]))
    base = {
        "dimensions": [],
        "filters": [],
        "order_by": [],
        "limit": None,
        "having": [],
    }

    def matches(ir):
        return bool(sports_re.fullmatch(_canonical_ir_json(ir)))

    assert matches(dict(base, metrics=["total_games"]))
    assert not matches(dict(base, metrics=["total_games", "total_points_scored"]))
    assert not matches(dict(base, metrics=["total_points_scored", "total_games"]))
    assert matches(dict(base, metrics=["total_points_scored", "gross_ticket_revenue"]))


def test_all_192_gold_ir_match_typed_gbnf(layers, dev_rows, test_rows):
    rows = dev_rows + test_rows
    assert len(rows) == 192
    cache = {}
    for row in rows:
        schema = row["schema"]
        if schema not in cache:
            cache[schema] = _gbnf_to_regex(build_queryir_gbnf(layers[schema]))
        text = _canonical_ir_json(row["gold_ir"])
        assert cache[schema].fullmatch(text), (row["id"], text)


def test_fewshot_toy_example_zero_benchmark_leakage(layers):
    all_names = set()
    for layer in layers.values():
        all_names.update(layer.tables)
        all_names.update(layer.metrics)
        all_names.update(layer.dimensions)
        for table in layer.tables.values():
            all_names.update(c.name for c in table.columns)
    for name in sorted(all_names):
        pattern = r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])"
        assert not re.search(pattern, QUERYIR_FEWSHOT_TOY), name
    # Full, untruncated schema names/types appear in the rendered prompt.
    for layer in layers.values():
        prompt = build_queryir_prompt(layer, "UNIQUE_TEST_QUESTION")
        assert "UNIQUE_TEST_QUESTION" in prompt
        assert QUERYIR_FEWSHOT_TOY in prompt
        for metric in layer.metrics:
            assert metric in prompt
        for dim in layer.dimensions:
            assert dim in prompt
        assert "TABLES:" not in prompt


def test_redundant_dimension_with_equality_filter_lint(layers, tmp_path):
    layer = layers["saas_billing"]
    question = "What is active_account_count for account_country Germany?"
    ir = {
        "metrics": ["active_account_count"],
        "dimensions": ["account_country"],
        "filters": [{"field": "account_country", "op": "=", "value": "Germany"}],
        "order_by": [],
        "limit": None,
        "having": [],
    }
    findings = run_lints(question, ir, layer)
    ids = [f.blame_id for f in findings]
    assert ids == ["redundant_dimension_with_equality_filter:account_country"]
    # Oracle ranks this as a 0.60 lint error and surfaces actionable guidance.
    oracle = SemanticGuardOracle(layer)
    res = oracle.score(question, ir, _db("saas_billing", tmp_path))
    assert res.rank == 0.60
    assert res.blame_ids == ids
    assert "Remove account_country from 'dimensions'" in res.repair_hints[0]

    # Grouping cue suppresses the lint even with an equality filter present.
    grouped_findings = run_lints(
        "Show gross_revenue by account_country for account_country Germany?",
        dict(ir, metrics=["gross_revenue"]),
        layer,
    )
    assert "redundant_dimension_with_equality_filter:account_country" not in [
        f.blame_id for f in grouped_findings
    ]
    # Non-equality filter is not caught by this equality-only lint.
    neq = dict(
        ir,
        filters=[{"field": "account_country", "op": "!=", "value": "Germany"}],
    )
    neq_ids = [f.blame_id for f in run_lints(question, neq, layer)]
    assert "redundant_dimension_with_equality_filter:account_country" not in neq_ids


def test_redundant_dimension_lint_zero_fp_on_all_192_gold(layers, dev_rows, test_rows):
    rows = dev_rows + test_rows
    assert len(rows) == 192
    fp = []
    for row in rows:
        findings = run_lints(row["question"], row["gold_ir"], layers[row["schema"]])
        for finding in findings:
            if finding.blame_id.startswith(
                "redundant_dimension_with_equality_filter:"
            ):
                fp.append((row["id"], finding.blame_id))
    assert fp == []


def test_repair_prompt_diagnostic_no_echo_and_positive_dimension_rule(layers):
    layer = layers["saas_billing"]
    question = "What is active_account_count for account_country Germany?"
    previous = '{"metrics":["active_account_count"],"dimensions":["account_country"]}'
    prompt = build_queryir_repair_prompt(
        layer,
        question,
        ["redundant_dimension_with_equality_filter:account_country"],
        [
            "Question filters account_country to a single value without asking for a "
            "breakdown. Remove account_country from 'dimensions'."
        ],
    )
    assert previous not in prompt
    assert prompt.endswith(
        "Generate the corrected QueryIR JSON adhering to the guidance above:\nJSON:"
    )
    assert "The previous query attempt had a validation error:" in prompt
    assert "Error: redundant_dimension_with_equality_filter:account_country" in prompt
    assert "Correction guidance: Question filters account_country" in prompt
    # Base prompt uses the restored compact grounded wording (B_prev).
    base = build_queryir_prompt(layer, question)
    assert "ONLY grouping keys ('by X', 'per X', 'break down by X'" in base
    assert "never repeat a filter field in dimensions" in base
    assert "What is patron_count for shelf_code A1" not in base
