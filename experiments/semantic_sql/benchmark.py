"""EXP-011 Semantic-BI benchmark: 8 schemas, 4 slices, dev/test splits and audits.

Every question is stored with a typed QueryIR gold and a deterministic compiled
gold SQL.  The benchmark is deliberately labelled Semantic-BI (NL -> QueryIR ->
SQL), not unconstrained Text-to-SQL.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onb_swarm.semantic_sql import (  # noqa: E402
    EXPRESSIVITY_LIMITS,
    SemanticGuardOracle,
    SemanticSQLError,
    build_queryir_gbnf,
    canonical_rows,
    compile_ir_to_sql,
    execute_select,
    extract_numeric_mentions,
    rows_equal,
    run_lints,
    validate_ir_detailed,
)
from experiments.semantic_sql.schemas import (  # noqa: E402
    DEV_SCHEMA_NAMES,
    DISTRACTOR_PAIRS,
    TEST_SCHEMA_NAMES,
    all_schemas,
    build_schema_db,
)

SLICES: Tuple[str, ...] = (
    "lexical",
    "paraphrase_synonym",
    "negation_and_distractor",
    "composite_multihop",
)


def IR(
    metrics: Sequence[str],
    dimensions: Sequence[str] = (),
    filters: Sequence[Mapping[str, Any]] = (),
    order_by: Sequence[Mapping[str, Any]] = (),
    limit: Optional[int] = None,
    having: Sequence[Mapping[str, Any]] = (),
) -> Dict[str, Any]:
    return {
        "metrics": list(metrics),
        "dimensions": list(dimensions),
        "filters": [dict(f) for f in filters],
        "order_by": [dict(o) for o in order_by],
        "limit": limit,
        "having": [dict(h) for h in having],
    }


def F(field: str, op: str, value: Any) -> Dict[str, Any]:
    return {"field": field, "op": op, "value": value}


def O(field: str, direction: str) -> Dict[str, str]:
    return {"field": field, "dir": direction}


def H(metric: str, op: str, value: Any) -> Dict[str, Any]:
    return {"metric": metric, "op": op, "value": value}


def spec(
    schema: str,
    slice_name: str,
    template_id: str,
    question: str,
    gold_ir: Dict[str, Any],
    *,
    pair_id: Optional[str] = None,
    pair_kind: Optional[str] = None,
    variant_of: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "schema": schema,
        "slice": slice_name,
        "template_id": template_id,
        "question": question,
        "gold_ir": gold_ir,
        "pair_id": pair_id,
        "pair_kind": pair_kind,
        "variant_of": variant_of,
    }


# ---------------------------------------------------------------------------
# DEV: saas_billing (20 base + 4 perturbation variants)
# ---------------------------------------------------------------------------

SAAS_BASE: List[Dict[str, Any]] = [
    # lexical (5)
    spec("saas_billing", "lexical", "saas_lex_01",
         "What is active_account_count for account_country Germany?",
         IR(["active_account_count"], filters=[F("account_country", "=", "Germany")])),
    spec("saas_billing", "lexical", "saas_lex_02",
         "Return the top 3 account_country rows by gross_revenue.",
         IR(["gross_revenue"], ["account_country"], order_by=[O("gross_revenue", "DESC")], limit=3)),
    spec("saas_billing", "lexical", "saas_lex_03",
         "For account_status active, break net_revenue down by plan_tier.",
         IR(["net_revenue"], ["plan_tier"], [F("account_status", "=", "active")])),
    spec("saas_billing", "lexical", "saas_lex_04",
         "List refund_amount by refund_reason.",
         IR(["refund_amount"], ["refund_reason"])),
    spec("saas_billing", "lexical", "saas_lex_05",
         "What is avg_active_users by usage_event_type?",
         IR(["avg_active_users"], ["usage_event_type"])),
    # paraphrase_synonym (5)
    spec("saas_billing", "paraphrase_synonym", "saas_para_01",
         "What was the final earnings figure after reductions and levies for firms based in Germany?",
         IR(["net_revenue"], filters=[F("account_country", "=", "Germany")])),
    spec("saas_billing", "paraphrase_synonym", "saas_para_02",
         "How much cash was returned to unhappy buyers, grouped by why it was given back?",
         IR(["refund_amount"], ["refund_reason"])),
    spec("saas_billing", "paraphrase_synonym", "saas_para_03",
         "How much top-line turnover was booked before 2022?",
         IR(["gross_revenue"], filters=[F("invoice_issue_date", "<", "2022-01-01")])),
    spec("saas_billing", "paraphrase_synonym", "saas_para_04",
         "What share of billed charges was given up as a price concession?",
         IR(["discount_rate"])),
    spec("saas_billing", "paraphrase_synonym", "saas_para_05",
         "Which firms generated top-line turnover on bills of at least half a million?",
         IR(["gross_revenue"], ["company_name"], [F("invoice_gross_amount", ">=", 500000)])),
    # negation_and_distractor (5)
    spec("saas_billing", "negation_and_distractor", "saas_neg_01",
         "What is net_revenue for invoices excluding account_country Germany?",
         IR(["net_revenue"], filters=[F("account_country", "!=", "Germany")])),
    spec("saas_billing", "negation_and_distractor", "saas_neg_02",
         "What is total_api_calls for usage_event_type other than export?",
         IR(["total_api_calls"], filters=[F("usage_event_type", "!=", "export")])),
    spec("saas_billing", "negation_and_distractor", "saas_neg_03",
         "What is gross_revenue for invoices with invoice_gross_amount more than 500k?",
         IR(["gross_revenue"], filters=[F("invoice_gross_amount", ">", 500000)])),
    spec("saas_billing", "negation_and_distractor", "saas_neg_04",
         "What is gross_revenue for invoices with invoice_gross_amount at most 500k, excluding invoice_status 'void'?",
         IR(["gross_revenue"], filters=[
             F("invoice_gross_amount", "<=", 500000), F("invoice_status", "!=", "void")
         ])),
    spec("saas_billing", "negation_and_distractor", "saas_neg_05",
         "What is gross_revenue for invoices with invoice_paid_date before 2022, other than invoice_status 'void'?",
         IR(["gross_revenue"], filters=[
             F("invoice_paid_date", "<", "2022-01-01"), F("invoice_status", "!=", "void")
         ])),
    # composite_multihop (5)
    spec("saas_billing", "composite_multihop", "saas_comp_01",
         "Show net_revenue by account_country for account_status active, having net_revenue more than half a million.",
         IR(["net_revenue"], ["account_country"], [F("account_status", "=", "active")],
            having=[H("net_revenue", ">", 500000)])),
    spec("saas_billing", "composite_multihop", "saas_comp_02",
         "What is refund_amount by account_country for invoices with invoice_status paid?",
         IR(["refund_amount"], ["account_country"], [
             F("invoice_status", "=", "paid")
         ])),
    spec("saas_billing", "composite_multihop", "saas_comp_03",
         "For account_status active, break discount_rate down by account_country.",
         IR(["discount_rate"], ["account_country"], [F("account_status", "=", "active")])),
    spec("saas_billing", "composite_multihop", "saas_comp_04",
         "What is total_api_calls by usage_event_type for account_status active?",
         IR(["total_api_calls"], ["usage_event_type"], [F("account_status", "=", "active")])),
    spec("saas_billing", "composite_multihop", "saas_comp_05",
         "What is gross_revenue by plan_tier for invoices with invoice_status paid and invoice_gross_amount at least 500k?",
         IR(["gross_revenue"], ["plan_tier"], [
             F("invoice_status", "=", "paid"), F("invoice_gross_amount", ">=", 500000)
         ])),
]

SAAS_DEV: List[Dict[str, Any]] = SAAS_BASE + [
    spec("saas_billing", "lexical", "saas_lex_01v",
         "What is active_account_count for account_country France?",
         IR(["active_account_count"], filters=[F("account_country", "=", "France")]),
         pair_id="saas_pair_01", pair_kind="value_entity_swap", variant_of="saas_lex_01"),
    spec("saas_billing", "lexical", "saas_lex_02v",
         "Return the bottom 3 account_country rows by gross_revenue.",
         IR(["gross_revenue"], ["account_country"], order_by=[O("gross_revenue", "ASC")], limit=3),
         pair_id="saas_pair_02", pair_kind="top_bottom_flip", variant_of="saas_lex_02"),
    spec("saas_billing", "paraphrase_synonym", "saas_para_02v",
         "For each explanation code, how much payout went back to dissatisfied purchasers?",
         IR(["refund_amount"], ["refund_reason"]),
         pair_id="saas_pair_03", pair_kind="paraphrase_invariance", variant_of="saas_para_02"),
    spec("saas_billing", "composite_multihop", "saas_comp_01v",
         "Show net_revenue by account_country for account_status churned, having net_revenue more than half a million.",
         IR(["net_revenue"], ["account_country"], [F("account_status", "=", "churned")],
            having=[H("net_revenue", ">", 500000)]),
         pair_id="saas_pair_04", pair_kind="value_entity_swap", variant_of="saas_comp_01"),
]


# ---------------------------------------------------------------------------
# DEV: ecommerce_orders (20 base + 4 perturbation variants)
# ---------------------------------------------------------------------------

ECOM_BASE: List[Dict[str, Any]] = [
    spec("ecommerce_orders", "lexical", "ecom_lex_01",
         "What is order_count for customer_country Germany?",
         IR(["order_count"], filters=[F("customer_country", "=", "Germany")])),
    spec("ecommerce_orders", "lexical", "ecom_lex_02",
         "Return the top 3 product_category rows by gross_sales.",
         IR(["gross_sales"], ["product_category"], order_by=[O("gross_sales", "DESC")], limit=3)),
    spec("ecommerce_orders", "lexical", "ecom_lex_03",
         "List gross_sales by product_category.",
         IR(["gross_sales"], ["product_category"])),
    spec("ecommerce_orders", "lexical", "ecom_lex_04",
         "Report net_sales by sales_channel.",
         IR(["net_sales"], ["sales_channel"])),
    spec("ecommerce_orders", "lexical", "ecom_lex_05",
         "What is refunded_return_amount by return_resolution?",
         IR(["refunded_return_amount"], ["return_resolution"])),
    # paraphrase (5)
    spec("ecommerce_orders", "paraphrase_synonym", "ecom_para_01",
         "How much did the business keep after markdowns and merchandise sent back?",
         IR(["net_sales"])),
    spec("ecommerce_orders", "paraphrase_synonym", "ecom_para_02",
         "How many purchases were placed by shoppers from Germany?",
         IR(["order_count"], filters=[F("customer_country", "=", "Germany")])),
    spec("ecommerce_orders", "paraphrase_synonym", "ecom_para_03",
         "How much did merchandise bring in on purchase lines with more than a dozen pieces?",
         IR(["gross_sales"], filters=[F("item_quantity", ">", 12)])),
    spec("ecommerce_orders", "paraphrase_synonym", "ecom_para_04",
         "How much turnover came from purchases placed before 2022?",
         IR(["gross_sales"], filters=[F("order_date", "<", "2022-01-01")])),
    spec("ecommerce_orders", "paraphrase_synonym", "ecom_para_05",
         "How many catalogue entries are currently offered for sale?",
         IR(["active_product_count"])),
    # negation/distractor (5)
    spec("ecommerce_orders", "negation_and_distractor", "ecom_neg_01",
         "Report net_sales by order_status, omitting 'canceled'.",
         IR(["net_sales"], ["order_status"], [F("order_status", "!=", "canceled")])),
    spec("ecommerce_orders", "negation_and_distractor", "ecom_neg_02",
         "What is gross_sales by product_category for orders with order_total_value at least 500k?",
         IR(["gross_sales"], ["product_category"], [F("order_total_value", ">=", 500000)])),
    spec("ecommerce_orders", "negation_and_distractor", "ecom_neg_03",
         "What is order_count for customer_segment vip, excluding order_status 'canceled'?",
         IR(["order_count"], filters=[
             F("customer_segment", "=", "vip"), F("order_status", "!=", "canceled")
         ])),
    spec("ecommerce_orders", "negation_and_distractor", "ecom_neg_04",
         "What is avg_order_value for orders with order_total_value under 500k and order_status not shipped?",
         IR(["avg_order_value"], filters=[
             F("order_total_value", "<", 500000), F("order_status", "!=", "shipped")
         ])),
    spec("ecommerce_orders", "negation_and_distractor", "ecom_neg_05",
         "What is refunded_return_amount by return_resolution other than 'rejected'?",
         IR(["refunded_return_amount"], ["return_resolution"], [F("return_resolution", "!=", "rejected")])),
    # composite (5)
    spec("ecommerce_orders", "composite_multihop", "ecom_comp_01",
         "Show net_sales by customer_country for customer_segment vip, having net_sales > 1000.",
         IR(["net_sales"], ["customer_country"], [F("customer_segment", "=", "vip")],
            having=[H("net_sales", ">", 1000)])),
    spec("ecommerce_orders", "composite_multihop", "ecom_comp_02",
         "What is item_return_rate by product_category for product_active_flag true?",
         IR(["item_return_rate"], ["product_category"], [F("product_active_flag", "=", True)])),
    spec("ecommerce_orders", "composite_multihop", "ecom_comp_03",
         "For customer_country Germany, break net_sales down by order_status.",
         IR(["net_sales"], ["order_status"], [F("customer_country", "=", "Germany")])),
    spec("ecommerce_orders", "composite_multihop", "ecom_comp_04",
         "Return the top 5 product_category rows by net_sales for customer_segment retail.",
         IR(["net_sales"], ["product_category"], [F("customer_segment", "=", "retail")],
            [O("net_sales", "DESC")], 5)),
    spec("ecommerce_orders", "composite_multihop", "ecom_comp_05",
         "What is gross_sales by product_category for sales_channel mobile and order_status delivered?",
         IR(["gross_sales"], ["product_category"], [
             F("sales_channel", "=", "mobile"), F("order_status", "=", "delivered")
         ])),
]

ECOM_DEV: List[Dict[str, Any]] = ECOM_BASE + [
    spec("ecommerce_orders", "lexical", "ecom_lex_01v",
         "What is order_count for customer_country France?",
         IR(["order_count"], filters=[F("customer_country", "=", "France")]),
         pair_id="ecom_pair_01", pair_kind="value_entity_swap", variant_of="ecom_lex_01"),
    spec("ecommerce_orders", "lexical", "ecom_lex_02v",
         "Return the bottom 3 product_category rows by gross_sales.",
         IR(["gross_sales"], ["product_category"], order_by=[O("gross_sales", "ASC")], limit=3),
         pair_id="ecom_pair_02", pair_kind="top_bottom_flip", variant_of="ecom_lex_02"),
    spec("ecommerce_orders", "paraphrase_synonym", "ecom_para_02v",
         "How many acquisitions were made by purchasers located in Germany?",
         IR(["order_count"], filters=[F("customer_country", "=", "Germany")]),
         pair_id="ecom_pair_03", pair_kind="paraphrase_invariance", variant_of="ecom_para_02"),
    spec("ecommerce_orders", "composite_multihop", "ecom_comp_03v",
         "For customer_country France, break net_sales down by order_status.",
         IR(["net_sales"], ["order_status"], [F("customer_country", "=", "France")]),
         pair_id="ecom_pair_04", pair_kind="value_entity_swap", variant_of="ecom_comp_03"),
]


# ---------------------------------------------------------------------------
# DEV: sports_league (20 base + 4 perturbation variants)
# ---------------------------------------------------------------------------

SPORTS_BASE: List[Dict[str, Any]] = [
    spec("sports_league", "lexical", "sports_lex_01",
         "What is avg_home_score for conference East?",
         IR(["avg_home_score"], filters=[F("conference", "=", "East")])),
    spec("sports_league", "lexical", "sports_lex_02",
         "Return the top 3 participating_team rows by total_games.",
         IR(["total_games"], ["participating_team"], order_by=[O("total_games", "DESC")], limit=3)),
    spec("sports_league", "lexical", "sports_lex_03",
         "Break net_ticket_revenue down by ticket_channel.",
         IR(["net_ticket_revenue"], ["ticket_channel"])),
    spec("sports_league", "lexical", "sports_lex_04",
         "Report sponsorship_value by sponsor_tier.",
         IR(["sponsorship_value"], ["sponsor_tier"])),
    spec("sports_league", "lexical", "sports_lex_05",
         "Break active_player_count down by player_position.",
         IR(["active_player_count"], ["player_position"])),
    # paraphrase (5)
    spec("sports_league", "paraphrase_synonym", "sports_para_01",
         "How many fixtures did each side appear in?",
         IR(["total_games"], ["participating_team"])),
    spec("sports_league", "paraphrase_synonym", "sports_para_02",
         "How much admission income remained after money handed back to holders?",
         IR(["net_ticket_revenue"])),
    spec("sports_league", "paraphrase_synonym", "sports_para_03",
         "How much did gate receipts earn during Q4 2021?",
         IR(["gross_ticket_revenue"],
            filters=[F("ticket_sale_date", "BETWEEN", ["2021-10-01", "2021-12-31"])])),
    spec("sports_league", "paraphrase_synonym", "sports_para_04",
         "How many roster members are currently eligible?",
         IR(["active_player_count"])),
    spec("sports_league", "paraphrase_synonym", "sports_para_05",
         "How much corporate backing money was pledged?",
         IR(["sponsorship_value"])),
    # negation/distractor (5)
    spec("sports_league", "negation_and_distractor", "sports_neg_01",
         "Break total_points_scored down by player_position, omitting 'center'.",
         IR(["total_points_scored"], ["player_position"], [F("player_position", "!=", "center")])),
    spec("sports_league", "negation_and_distractor", "sports_neg_02",
         "What is total_points_scored for player_salary at least half a million?",
         IR(["total_points_scored"], filters=[F("player_salary", ">=", 500000)])),
    spec("sports_league", "negation_and_distractor", "sports_neg_03",
         "What is avg_player_salary for players with player_active_flag true and player_salary more than 500k?",
         IR(["avg_player_salary"], filters=[
             F("player_active_flag", "=", True), F("player_salary", ">", 500000)
         ])),
    spec("sports_league", "negation_and_distractor", "sports_neg_04",
         "Report sponsorship_value by sponsor_tier, omitting 'bronze'.",
         IR(["sponsorship_value"], ["sponsor_tier"], [F("sponsor_tier", "!=", "bronze")])),
    spec("sports_league", "negation_and_distractor", "sports_neg_05",
         "Break net_ticket_revenue down by ticket_channel, omitting ticket_status 'canceled'.",
         IR(["net_ticket_revenue"], ["ticket_channel"], [F("ticket_status", "!=", "canceled")])),
    # composite (5)
    spec("sports_league", "composite_multihop", "sports_comp_01",
         "Show total_games by participating_team for season_year 2021.",
         IR(["total_games"], ["participating_team"], [F("season_year", "=", 2021)])),
    spec("sports_league", "composite_multihop", "sports_comp_02",
         "What is net_ticket_revenue by conference for games with game_status completed?",
         IR(["net_ticket_revenue"], ["conference"], [F("game_status", "=", "completed")])),
    spec("sports_league", "composite_multihop", "sports_comp_03",
         "Show total_games by participating_team for game_status in completed or scheduled.",
         IR(["total_games"], ["participating_team"], [F("game_status", "IN", ["completed", "scheduled"])])),
    spec("sports_league", "composite_multihop", "sports_comp_04",
         "Break avg_player_points down by player_position, keeping only rows where avg_player_points > 10.",
         IR(["avg_player_points"], ["player_position"], having=[H("avg_player_points", ">", 10)])),
    spec("sports_league", "composite_multihop", "sports_comp_05",
         "For conference East, break net_ticket_revenue down by team_label.",
         IR(["net_ticket_revenue"], ["team_label"], [F("conference", "=", "East")])),
]

SPORTS_DEV: List[Dict[str, Any]] = SPORTS_BASE + [
    spec("sports_league", "lexical", "sports_lex_01v",
         "What is avg_home_score for conference West?",
         IR(["avg_home_score"], filters=[F("conference", "=", "West")]),
         pair_id="sports_pair_01", pair_kind="value_entity_swap", variant_of="sports_lex_01"),
    spec("sports_league", "lexical", "sports_lex_02v",
         "Return the bottom 3 participating_team rows by total_games.",
         IR(["total_games"], ["participating_team"], order_by=[O("total_games", "ASC")], limit=3),
         pair_id="sports_pair_02", pair_kind="top_bottom_flip", variant_of="sports_lex_02"),
    spec("sports_league", "paraphrase_synonym", "sports_para_01v",
         "How many matches included each side?",
         IR(["total_games"], ["participating_team"]),
         pair_id="sports_pair_03", pair_kind="paraphrase_invariance", variant_of="sports_para_01"),
    spec("sports_league", "composite_multihop", "sports_comp_05v",
         "For conference West, break net_ticket_revenue down by team_label.",
         IR(["net_ticket_revenue"], ["team_label"], [F("conference", "=", "West")]),
         pair_id="sports_pair_04", pair_kind="value_entity_swap", variant_of="sports_comp_05"),
]


# ---------------------------------------------------------------------------
# TEST: projects_hr (24)
# ---------------------------------------------------------------------------

PROJECTS_TEST: List[Dict[str, Any]] = [
    spec("projects_hr", "lexical", "proj_lex_01",
         "What is total_employee_count by employee_status?",
         IR(["total_employee_count"], ["employee_status"])),
    spec("projects_hr", "lexical", "proj_lex_02",
         "What is active_employee_count by department_name?",
         IR(["active_employee_count"], ["department_name"])),
    spec("projects_hr", "lexical", "proj_lex_03",
         "Show total_project_budget by project_status.",
         IR(["total_project_budget"], ["project_status"])),
    spec("projects_hr", "lexical", "proj_lex_04",
         "What is net_project_variance by project_priority?",
         IR(["net_project_variance"], ["project_priority"])),
    spec("projects_hr", "lexical", "proj_lex_05",
         "What are the top 3 department_name rows by department_budget_total?",
         IR(["department_budget_total"], ["department_name"], order_by=[O("department_budget_total", "DESC")], limit=3)),
    spec("projects_hr", "lexical", "proj_lex_06",
         "What is approved_expense_total by expense_category?",
         IR(["approved_expense_total"], ["expense_category"])),
    # paraphrase (6)
    spec("projects_hr", "paraphrase_synonym", "proj_para_01",
         "How many people are employed here?",
         IR(["total_employee_count"])),
    spec("projects_hr", "paraphrase_synonym", "proj_para_02",
         "How many currently working staff belong to Engineering?",
         IR(["active_employee_count"], filters=[F("department_name", "=", "Engineering")])),
    spec("projects_hr", "paraphrase_synonym", "proj_para_03",
         "How much funding is allocated to each geographic area?",
         IR(["department_budget_total"], ["region"])),
    spec("projects_hr", "paraphrase_synonym", "proj_para_04",
         "What proportion of planned spending has actually been consumed?",
         IR(["budget_utilization_ratio"])),
    spec("projects_hr", "paraphrase_synonym", "proj_para_05",
         "How much funding was set aside for initiatives with a pot of at least half a million?",
         IR(["total_project_budget"], filters=[F("project_budget_value", ">=", 500000)])),
    spec("projects_hr", "paraphrase_synonym", "proj_para_06",
         "How many ongoing initiatives are there?",
         IR(["active_project_count"])),
    # negation (6)
    spec("projects_hr", "negation_and_distractor", "proj_neg_01",
         "What is total_project_budget by project_status other than 'canceled'?",
         IR(["total_project_budget"], ["project_status"], [F("project_status", "!=", "canceled")])),
    spec("projects_hr", "negation_and_distractor", "proj_neg_02",
         "What is submitted_expense_total for expenses with expense_value at least 5000 and expense_approval_status other than 'rejected'?",
         IR(["submitted_expense_total"], filters=[
             F("expense_value", ">=", 5000), F("expense_approval_status", "!=", "rejected")
         ])),
    spec("projects_hr", "negation_and_distractor", "proj_neg_03",
         "What is submitted_expense_total for expenses with expense_value under 5000?",
         IR(["submitted_expense_total"], filters=[F("expense_value", "<", 5000)])),
    spec("projects_hr", "negation_and_distractor", "proj_neg_04",
         "What is active_employee_count by role_level excluding department_name 'Finance'?",
         IR(["active_employee_count"], ["role_level"], [F("department_name", "!=", "Finance")])),
    spec("projects_hr", "negation_and_distractor", "proj_neg_05",
         "What is total_employee_count for department_name not equal to 'Finance' and location_city Berlin?",
         IR(["total_employee_count"], filters=[
             F("department_name", "!=", "Finance"), F("location_city", "=", "Berlin")
         ])),
    spec("projects_hr", "negation_and_distractor", "proj_neg_06",
         "What is total_project_budget for projects with project_budget_value more than 500k, excluding project_priority low?",
         IR(["total_project_budget"], filters=[
             F("project_budget_value", ">", 500000), F("project_priority", "!=", "low")
         ])),
    # composite (6)
    spec("projects_hr", "composite_multihop", "proj_comp_01",
         "What is net_project_variance by department_name, having net_project_variance > 100000?",
         IR(["net_project_variance"], ["department_name"], having=[H("net_project_variance", ">", 100000)])),
    spec("projects_hr", "composite_multihop", "proj_comp_02",
         "What is budget_utilization_ratio by project_status for project_priority high?",
         IR(["budget_utilization_ratio"], ["project_status"], [F("project_priority", "=", "high")])),
    spec("projects_hr", "composite_multihop", "proj_comp_03",
         "What is total_employee_count by location_city for department_name Engineering?",
         IR(["total_employee_count"], ["location_city"], [F("department_name", "=", "Engineering")])),
    spec("projects_hr", "composite_multihop", "proj_comp_04",
         "What is total_project_budget by project_priority for project_status active and project_budget_value at least 500000?",
         IR(["total_project_budget"], ["project_priority"], [
             F("project_status", "=", "active"), F("project_budget_value", ">=", 500000)
         ])),
    spec("projects_hr", "composite_multihop", "proj_comp_05",
         "What is budget_utilization_ratio by department_name for project_status completed?",
         IR(["budget_utilization_ratio"], ["department_name"], [F("project_status", "=", "completed")])),
    spec("projects_hr", "composite_multihop", "proj_comp_06",
         "What are the top 3 department_name rows by approved_expense_total for expense_category travel?",
         IR(["approved_expense_total"], ["department_name"], [F("expense_category", "=", "travel")],
            [O("approved_expense_total", "DESC")], 3)),
]


# ---------------------------------------------------------------------------
# TEST: logistics_cargo (24)
# ---------------------------------------------------------------------------

LOGISTICS_TEST: List[Dict[str, Any]] = [
    spec("logistics_cargo", "lexical", "log_lex_01",
         "What is total_cargo_value by cargo_type?",
         IR(["total_cargo_value"], ["cargo_type"])),
    spec("logistics_cargo", "lexical", "log_lex_02",
         "What is net_cargo_value by cargo_status?",
         IR(["net_cargo_value"], ["cargo_status"])),
    spec("logistics_cargo", "lexical", "log_lex_03",
         "What is total_claims_amount by claim_status?",
         IR(["total_claims_amount"], ["claim_status"])),
    spec("logistics_cargo", "lexical", "log_lex_04",
         "What is avg_distance_nm by voyage_status?",
         IR(["avg_distance_nm"], ["voyage_status"])),
    spec("logistics_cargo", "lexical", "log_lex_05",
         "What are the top 3 vessel_type rows by registered_vessel_count?",
         IR(["registered_vessel_count"], ["vessel_type"], order_by=[O("registered_vessel_count", "DESC")], limit=3)),
    spec("logistics_cargo", "lexical", "log_lex_06",
         "What is total_downtime_hours by severity?",
         IR(["total_downtime_hours"], ["severity"])),
    # paraphrase (6)
    spec("logistics_cargo", "paraphrase_synonym", "log_para_01",
         "How much merchandise was listed on all freight records?",
         IR(["total_cargo_value"])),
    spec("logistics_cargo", "paraphrase_synonym", "log_para_02",
         "How much compensation was requested across all filings?",
         IR(["total_claims_amount"])),
    spec("logistics_cargo", "paraphrase_synonym", "log_para_03",
         "How much was listed on freight records worth at least half a million?",
         IR(["total_cargo_value"], filters=[F("cargo_declared_value", ">=", 500000)])),
    spec("logistics_cargo", "paraphrase_synonym", "log_para_04",
         "How many trips reached their endpoint?",
         IR(["completed_voyage_count"])),
    spec("logistics_cargo", "paraphrase_synonym", "log_para_05",
         "How much compensation was granted?",
         IR(["approved_claims_amount"])),
    spec("logistics_cargo", "paraphrase_synonym", "log_para_06",
         "What was the typical trip length in nautical miles?",
         IR(["avg_distance_nm"])),
    # negation (6)
    spec("logistics_cargo", "negation_and_distractor", "log_neg_01",
         "What is total_cargo_value by cargo_type excluding cargo_status 'lost'?",
         IR(["total_cargo_value"], ["cargo_type"], [F("cargo_status", "!=", "lost")])),
    spec("logistics_cargo", "negation_and_distractor", "log_neg_02",
         "What is insured_cargo_value for cargo items with cargo_declared_value at least 500k, other than cargo_status damaged?",
         IR(["insured_cargo_value"], filters=[
             F("cargo_declared_value", ">=", 500000), F("cargo_status", "!=", "damaged")
         ])),
    spec("logistics_cargo", "negation_and_distractor", "log_neg_03",
         "What is total_claims_amount for claim_status other than 'denied' with claimed_value under 50000?",
         IR(["total_claims_amount"], filters=[
             F("claim_status", "!=", "denied"), F("claimed_value", "<", 50000)
         ])),
    spec("logistics_cargo", "negation_and_distractor", "log_neg_04",
         "What is voyage_count by voyage_status excluding 'canceled'?",
         IR(["voyage_count"], ["voyage_status"], [F("voyage_status", "!=", "canceled")])),
    spec("logistics_cargo", "negation_and_distractor", "log_neg_05",
         "What is total_downtime_hours for incidents with downtime_hours more than 100, excluding severity 'minor'?",
         IR(["total_downtime_hours"], filters=[
             F("downtime_hours", ">", 100), F("severity", "!=", "minor")
         ])),
    spec("logistics_cargo", "negation_and_distractor", "log_neg_06",
         "What is active_vessel_count by vessel_type for vessels with capacity_teu at least 5000, excluding flag_country Panama?",
         IR(["active_vessel_count"], ["vessel_type"], [
             F("capacity_teu", ">=", 5000), F("flag_country", "!=", "Panama")
         ])),
    # composite (6)
    spec("logistics_cargo", "composite_multihop", "log_comp_01",
         "What is total_cargo_value by cargo_type for port_country Germany?",
         IR(["total_cargo_value"], ["cargo_type"], [F("port_country", "=", "Germany")])),
    spec("logistics_cargo", "composite_multihop", "log_comp_02",
         "What is insured_cargo_share by cargo_type excluding voyage_status 'canceled'?",
         IR(["insured_cargo_share"], ["cargo_type"], [F("voyage_status", "!=", "canceled")])),
    spec("logistics_cargo", "composite_multihop", "log_comp_03",
         "What is net_cargo_value by cargo_type having net_cargo_value > 500000?",
         IR(["net_cargo_value"], ["cargo_type"], having=[H("net_cargo_value", ">", 500000)])),
    spec("logistics_cargo", "composite_multihop", "log_comp_04",
         "What are the top 3 vessel_type rows by total_downtime_hours?",
         IR(["total_downtime_hours"], ["vessel_type"], order_by=[O("total_downtime_hours", "DESC")], limit=3)),
    spec("logistics_cargo", "composite_multihop", "log_comp_05",
         "What is insured_cargo_share by cargo_type for cargo_declared_value at least half a million and cargo_status other than 'lost'?",
         IR(["insured_cargo_share"], ["cargo_type"], [
             F("cargo_declared_value", ">=", 500000), F("cargo_status", "!=", "lost")
         ])),
    spec("logistics_cargo", "composite_multihop", "log_comp_06",
         "What is total_downtime_hours by vessel_type for severity 'critical'?",
         IR(["total_downtime_hours"], ["vessel_type"], [F("severity", "=", "critical")])),
]


# ---------------------------------------------------------------------------
# TEST: healthcare_appointments (24)
# ---------------------------------------------------------------------------

HEALTH_TEST: List[Dict[str, Any]] = [
    spec("healthcare_appointments", "lexical", "health_lex_01",
         "What is total_appointments by appointment_status?",
         IR(["total_appointments"], ["appointment_status"])),
    spec("healthcare_appointments", "lexical", "health_lex_02",
         "What is total_billed_amount by claim_status?",
         IR(["total_billed_amount"], ["claim_status"])),
    spec("healthcare_appointments", "lexical", "health_lex_03",
         "What is active_patient_count by insurance_plan?",
         IR(["active_patient_count"], ["insurance_plan"])),
    spec("healthcare_appointments", "lexical", "health_lex_04",
         "What is total_prescription_cost by drug_class?",
         IR(["total_prescription_cost"], ["drug_class"])),
    spec("healthcare_appointments", "lexical", "health_lex_05",
         "What are the top 3 specialty rows by active_provider_count?",
         IR(["active_provider_count"], ["specialty"], order_by=[O("active_provider_count", "DESC")], limit=3)),
    spec("healthcare_appointments", "lexical", "health_lex_06",
         "What is avg_appointment_duration by visit_type?",
         IR(["avg_appointment_duration"], ["visit_type"])),
    # paraphrase (6)
    spec("healthcare_appointments", "paraphrase_synonym", "health_para_01",
         "How many encounters were booked?",
         IR(["total_appointments"])),
    spec("healthcare_appointments", "paraphrase_synonym", "health_para_02",
         "How many encounters finished successfully?",
         IR(["completed_appointments"])),
    spec("healthcare_appointments", "paraphrase_synonym", "health_para_03",
         "What is the typical length of a consultation?",
         IR(["avg_appointment_duration"])),
    spec("healthcare_appointments", "paraphrase_synonym", "health_para_04",
         "What share of charges ended up reimbursed?",
         IR(["collection_rate"])),
    spec("healthcare_appointments", "paraphrase_synonym", "health_para_05",
         "How many encounters lasted at least 45?",
         IR(["total_appointments"], filters=[F("duration_minutes", ">=", 45)])),
    spec("healthcare_appointments", "paraphrase_synonym", "health_para_06",
         "What gap remains between what was charged and what was reimbursed?",
         IR(["net_collected_amount"])),
    # negation (6)
    spec("healthcare_appointments", "negation_and_distractor", "health_neg_01",
         "What is total_appointments by appointment_status other than 'canceled'?",
         IR(["total_appointments"], ["appointment_status"], [F("appointment_status", "!=", "canceled")])),
    spec("healthcare_appointments", "negation_and_distractor", "health_neg_02",
         "What is total_billed_amount for claims with billed_value at least 50000, excluding claim_status 'denied'?",
         IR(["total_billed_amount"], filters=[
             F("billed_value", ">=", 50000), F("claim_status", "!=", "denied")
         ])),
    spec("healthcare_appointments", "negation_and_distractor", "health_neg_03",
         "What is total_paid_amount for claims with paid_value under 20000, other than claim_status pending?",
         IR(["total_paid_amount"], filters=[
             F("paid_value", "<", 20000), F("claim_status", "!=", "pending")
         ])),
    spec("healthcare_appointments", "negation_and_distractor", "health_neg_04",
         "What is avg_appointment_duration by visit_type excluding appointment_status 'no_show'?",
         IR(["avg_appointment_duration"], ["visit_type"], [F("appointment_status", "!=", "no_show")])),
    spec("healthcare_appointments", "negation_and_distractor", "health_neg_05",
         "What is active_provider_count by specialty for providers with hourly_rate at least 100, excluding specialty 'general'?",
         IR(["active_provider_count"], ["specialty"], [
             F("hourly_rate", ">=", 100), F("specialty", "!=", "general")
         ])),
    spec("healthcare_appointments", "negation_and_distractor", "health_neg_06",
         "What is total_prescription_cost by drug_class for unit_price more than 50, excluding drug_class 'other'?",
         IR(["total_prescription_cost"], ["drug_class"], [
             F("unit_price", ">", 50), F("drug_class", "!=", "other")
         ])),
    # composite (6)
    spec("healthcare_appointments", "composite_multihop", "health_comp_01",
         "What is total_billed_amount by clinic_name for appointment_status completed?",
         IR(["total_billed_amount"], ["clinic_name"], [F("appointment_status", "=", "completed")])),
    spec("healthcare_appointments", "composite_multihop", "health_comp_02",
         "What is collection_rate by insurance_plan?",
         IR(["collection_rate"], ["insurance_plan"])),
    spec("healthcare_appointments", "composite_multihop", "health_comp_03",
         "What is net_collected_amount by claim_status having net_collected_amount > 100000?",
         IR(["net_collected_amount"], ["claim_status"], having=[H("net_collected_amount", ">", 100000)])),
    spec("healthcare_appointments", "composite_multihop", "health_comp_04",
         "What are the top 3 clinic_name rows by total_paid_amount for claim_status paid?",
         IR(["total_paid_amount"], ["clinic_name"], [F("claim_status", "=", "paid")],
            [O("total_paid_amount", "DESC")], 3)),
    spec("healthcare_appointments", "composite_multihop", "health_comp_05",
         "What is total_prescription_cost by drug_class for prescriptions with unit_price at least 50 and refill_count more than 2?",
         IR(["total_prescription_cost"], ["drug_class"], [
             F("unit_price", ">=", 50), F("refill_count", ">", 2)
         ])),
    spec("healthcare_appointments", "composite_multihop", "health_comp_06",
         "What is collection_rate by claim_status having collection_rate > 0.1?",
         IR(["collection_rate"], ["claim_status"], having=[H("collection_rate", ">", 0.1)])),
]


# ---------------------------------------------------------------------------
# TEST: university_enrollments (24)
# ---------------------------------------------------------------------------

UNIVERSITY_TEST: List[Dict[str, Any]] = [
    spec("university_enrollments", "lexical", "uni_lex_01",
         "What is total_enrollments by term?",
         IR(["total_enrollments"], ["term"])),
    spec("university_enrollments", "lexical", "uni_lex_02",
         "What is gross_tuition_revenue by degree_level?",
         IR(["gross_tuition_revenue"], ["degree_level"])),
    spec("university_enrollments", "lexical", "uni_lex_03",
         "What is net_tuition_revenue by campus_name?",
         IR(["net_tuition_revenue"], ["campus_name"])),
    spec("university_enrollments", "lexical", "uni_lex_04",
         "What is total_scholarship_amount by scholarship_type?",
         IR(["total_scholarship_amount"], ["scholarship_type"])),
    spec("university_enrollments", "lexical", "uni_lex_05",
         "What are the top 3 home_state rows by registered_student_count?",
         IR(["registered_student_count"], ["home_state"], order_by=[O("registered_student_count", "DESC")], limit=3)),
    spec("university_enrollments", "lexical", "uni_lex_06",
         "What is online_course_count by delivery_mode?",
         IR(["online_course_count"], ["delivery_mode"])),
    # paraphrase (6)
    spec("university_enrollments", "paraphrase_synonym", "uni_para_01",
         "How many class registrations were recorded?",
         IR(["total_enrollments"])),
    spec("university_enrollments", "paraphrase_synonym", "uni_para_02",
         "How many class registrations finished with a passing outcome?",
         IR(["completed_enrollments"])),
    spec("university_enrollments", "paraphrase_synonym", "uni_para_03",
         "What proportion of class registrations were finished?",
         IR(["completion_rate"])),
    spec("university_enrollments", "paraphrase_synonym", "uni_para_04",
         "How much was billed before any reductions?",
         IR(["gross_tuition_revenue"])),
    spec("university_enrollments", "paraphrase_synonym", "uni_para_05",
         "How many seats are available across classes that can hold at least a dozen attendees?",
         IR(["total_course_capacity"], filters=[F("course_capacity", ">=", 12)])),
    spec("university_enrollments", "paraphrase_synonym", "uni_para_06",
         "How many learners currently attend?",
         IR(["active_student_count"])),
    # negation (6)
    spec("university_enrollments", "negation_and_distractor", "uni_neg_01",
         "What is total_enrollments by term excluding grade 'W'?",
         IR(["total_enrollments"], ["term"], [F("grade", "!=", "W")])),
    spec("university_enrollments", "negation_and_distractor", "uni_neg_02",
         "What is gross_tuition_revenue by degree_level for enrollments with tuition_charged at least 5000, excluding enrollment_year 2019?",
         IR(["gross_tuition_revenue"], ["degree_level"], [
             F("charged_tuition_value", ">=", 5000), F("enrollment_year", "!=", 2019)
         ])),
    spec("university_enrollments", "negation_and_distractor", "uni_neg_03",
         "What is total_scholarship_amount for scholarships with award_value under 10000, other than renewal_status 'revoked'?",
         IR(["total_scholarship_amount"], filters=[
             F("award_value", "<", 10000), F("renewal_status", "!=", "revoked")
         ])),
    spec("university_enrollments", "negation_and_distractor", "uni_neg_04",
         "What is registered_student_count by home_state excluding status 'withdrawn'?",
         IR(["registered_student_count"], ["home_state"], [F("student_status", "!=", "withdrawn")])),
    spec("university_enrollments", "negation_and_distractor", "uni_neg_05",
         "What is net_tuition_revenue by degree_level for enrollments with tuition_charged more than 20000, excluding term 'Fall2022'?",
         IR(["net_tuition_revenue"], ["degree_level"], [
             F("charged_tuition_value", ">", 20000), F("term", "!=", "Fall2022")
         ])),
    spec("university_enrollments", "negation_and_distractor", "uni_neg_06",
         "What is need_based_scholarship_amount by scholarship_type excluding renewal_status 'revoked'?",
         IR(["need_based_scholarship_amount"], ["scholarship_type"], [F("renewal_status", "!=", "revoked")])),
    # composite (6)
    spec("university_enrollments", "composite_multihop", "uni_comp_01",
         "What is gross_tuition_revenue by campus_name for degree_level bachelor?",
         IR(["gross_tuition_revenue"], ["campus_name"], [F("degree_level", "=", "bachelor")])),
    spec("university_enrollments", "composite_multihop", "uni_comp_02",
         "What is completion_rate by degree_level?",
         IR(["completion_rate"], ["degree_level"])),
    spec("university_enrollments", "composite_multihop", "uni_comp_03",
         "What is net_tuition_revenue by degree_level having net_tuition_revenue > 50000?",
         IR(["net_tuition_revenue"], ["degree_level"], having=[H("net_tuition_revenue", ">", 50000)])),
    spec("university_enrollments", "composite_multihop", "uni_comp_04",
         "What are the top 3 scholarship_type rows by total_scholarship_amount?",
         IR(["total_scholarship_amount"], ["scholarship_type"], order_by=[O("total_scholarship_amount", "DESC")], limit=3)),
    spec("university_enrollments", "composite_multihop", "uni_comp_05",
         "What is total_enrollments by term for grade in 'A' or 'B' and student_status other than 'withdrawn'?",
         IR(["total_enrollments"], ["term"], [
             F("grade", "IN", ["A", "B"]), F("student_status", "!=", "withdrawn")
         ])),
    spec("university_enrollments", "composite_multihop", "uni_comp_06",
         "What is net_tuition_revenue by term for campus_name North Campus?",
         IR(["net_tuition_revenue"], ["term"], [F("campus_name", "=", "North Campus")])),
]


# ---------------------------------------------------------------------------
# TEST: support_tickets (24)
# ---------------------------------------------------------------------------

SUPPORT_TEST: List[Dict[str, Any]] = [
    spec("support_tickets", "lexical", "supp_lex_01",
         "What is ticket_count by case_status?",
         IR(["ticket_count"], ["case_status"])),
    spec("support_tickets", "lexical", "supp_lex_02",
         "What is resolved_ticket_count by priority?",
         IR(["resolved_ticket_count"], ["priority"])),
    spec("support_tickets", "lexical", "supp_lex_03",
         "What is sla_breach_rate by sla_type?",
         IR(["sla_breach_rate"], ["sla_type"])),
    spec("support_tickets", "lexical", "supp_lex_04",
         "What is total_logged_minutes by agent_team?",
         IR(["total_logged_minutes"], ["agent_team"])),
    spec("support_tickets", "lexical", "supp_lex_05",
         "What are the top 3 client_plan rows by active_client_count?",
         IR(["active_client_count"], ["client_plan"], order_by=[O("active_client_count", "DESC")], limit=3)),
    spec("support_tickets", "lexical", "supp_lex_06",
         "What is avg_response_minutes by message_direction?",
         IR(["avg_response_minutes"], ["message_direction"])),
    # paraphrase (6)
    spec("support_tickets", "paraphrase_synonym", "supp_para_01",
         "How many support cases were opened?",
         IR(["ticket_count"])),
    spec("support_tickets", "paraphrase_synonym", "supp_para_02",
         "What is the typical happiness rating given by clients?",
         IR(["avg_satisfaction"])),
    spec("support_tickets", "paraphrase_synonym", "supp_para_03",
         "What share of service-level deadlines were missed?",
         IR(["sla_breach_rate"])),
    spec("support_tickets", "paraphrase_synonym", "supp_para_04",
         "How much effort was recorded by staff?",
         IR(["total_logged_minutes"])),
    spec("support_tickets", "paraphrase_synonym", "supp_para_05",
         "What was the typical reply delay for staff responses longer than 200?",
         IR(["avg_response_minutes"], filters=[
             F("response_minutes", ">", 200), F("message_direction", "=", "agent")
         ])),
    spec("support_tickets", "paraphrase_synonym", "supp_para_06",
         "How many helpers are currently on the payroll roster?",
         IR(["active_agent_count"])),
    # negation (6)
    spec("support_tickets", "negation_and_distractor", "supp_neg_01",
         "What is ticket_count by priority excluding case_status 'closed'?",
         IR(["ticket_count"], ["priority"], [F("case_status", "!=", "closed")])),
    spec("support_tickets", "negation_and_distractor", "supp_neg_02",
         "What is ticket_count for tickets with satisfaction_score at least 4, other than case_status 'reopened'?",
         IR(["ticket_count"], filters=[
             F("satisfaction_score", ">=", 4), F("case_status", "!=", "reopened")
         ])),
    spec("support_tickets", "negation_and_distractor", "supp_neg_03",
         "What is avg_response_minutes for ticket messages with response_minutes under 100, excluding message_direction 'customer'?",
         IR(["avg_response_minutes"], filters=[
             F("response_minutes", "<", 100), F("message_direction", "!=", "customer")
         ])),
    spec("support_tickets", "negation_and_distractor", "supp_neg_04",
         "What is total_logged_minutes by agent_team for time entries with logged_minutes more than a dozen, excluding agent_location 'Tokyo'?",
         IR(["total_logged_minutes"], ["agent_team"], [
             F("logged_minutes", ">", 12), F("agent_location", "!=", "Tokyo")
         ])),
    spec("support_tickets", "negation_and_distractor", "supp_neg_05",
         "What is avg_satisfaction by client_plan for customers with active_flag true, other than client_country Germany?",
         IR(["avg_satisfaction"], ["client_plan"], [
             F("client_active_flag", "=", True), F("client_country", "!=", "Germany")
         ])),
    spec("support_tickets", "negation_and_distractor", "supp_neg_06",
         "What is billable_minutes by agent_team excluding agent_location 'Tokyo'?",
         IR(["billable_minutes"], ["agent_team"], [F("agent_location", "!=", "Tokyo")])),
    # composite (6)
    spec("support_tickets", "composite_multihop", "supp_comp_01",
         "What is ticket_count by client_country for priority urgent?",
         IR(["ticket_count"], ["client_country"], [F("priority", "=", "urgent")])),
    spec("support_tickets", "composite_multihop", "supp_comp_02",
         "What is sla_breach_rate by client_plan for priority high?",
         IR(["sla_breach_rate"], ["client_plan"], [F("priority", "=", "high")])),
    spec("support_tickets", "composite_multihop", "supp_comp_03",
         "What is unbilled_labor_cost by agent_team having unbilled_labor_cost > 100?",
         IR(["unbilled_labor_cost"], ["agent_team"], having=[H("unbilled_labor_cost", ">", 100)])),
    spec("support_tickets", "composite_multihop", "supp_comp_04",
         "What are the top 3 client_industry rows by ticket_count for case_channel email?",
         IR(["ticket_count"], ["client_industry"], [F("case_channel", "=", "email")],
            [O("ticket_count", "DESC")], 3)),
    spec("support_tickets", "composite_multihop", "supp_comp_05",
         "What is avg_satisfaction by priority for case_status in resolved or closed and satisfaction_score at least 3?",
         IR(["avg_satisfaction"], ["priority"], [
             F("case_status", "IN", ["resolved", "closed"]), F("satisfaction_score", ">=", 3)
         ])),
    spec("support_tickets", "composite_multihop", "supp_comp_06",
         "What is avg_first_response_minutes by client_plan excluding case_status 'closed'?",
         IR(["avg_first_response_minutes"], ["client_plan"], [F("case_status", "!=", "closed")])),
]


DEV_SPECS: List[Dict[str, Any]] = SAAS_DEV + ECOM_DEV + SPORTS_DEV
TEST_SPECS: List[Dict[str, Any]] = (
    PROJECTS_TEST
    + LOGISTICS_TEST
    + HEALTH_TEST
    + UNIVERSITY_TEST
    + SUPPORT_TEST
)


# ---------------------------------------------------------------------------
# Audits & artifact builder
# ---------------------------------------------------------------------------


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _question_tokens(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def schema_name_tokens(layer) -> set:
    toks: set = set()
    for name in list(layer.metrics) + list(layer.dimensions):
        toks.update(re.findall(r"[a-z0-9]+", name.lower()))
    return toks


def question_skeleton(question: str, layer) -> str:
    text = question.lower()
    # Replace enum values first (longest first).
    enum_values: List[str] = []
    for table in layer.tables.values():
        for col in table.columns:
            for v in col.enum_values:
                if v not in enum_values:
                    enum_values.append(v)
    for v in sorted(enum_values, key=len, reverse=True):
        text = re.sub(r"(?<![a-z0-9])" + re.escape(v.lower()) + r"(?![a-z0-9])", " <val> ", text)
    # Replace metric/dimension names (both original and underscore->space).
    refs: List[str] = []
    for name in list(layer.metrics) + list(layer.dimensions):
        refs.append(name.lower().replace("_", " "))
        refs.append(name.lower())
    for ref in sorted(set(refs), key=len, reverse=True):
        text = text.replace(ref, " <ref> ")
    # Quoted strings, years, numeric tokens.
    text = re.sub(r"['\"][^'\"]{1,80}['\"]", " <quote> ", text)
    text = re.sub(r"\b(?:19|20)\d{2}\b", " <year> ", text)
    text = re.sub(r"\b\d[\d,]*(?:\.\d+)?\s*(?:k|thousand|million|bn|billion|m)?\b", " <num> ", text)
    text = text.replace("half a million", " <num> ")
    text = text.replace("half million", " <num> ")
    text = re.sub(r"\bdozen\b", " <num> ", text)
    text = re.sub(r"[^a-z0-9<>]+", " ", text)
    return " ".join(text.split())


def build_question_row(
    raw: Mapping[str, Any], layer, split: str, index: int
) -> Dict[str, Any]:
    spec_obj = dict(raw)
    ir = spec_obj["gold_ir"]
    issues = validate_ir_detailed(ir, layer)
    if issues:
        raise AssertionError(f"invalid gold IR {spec_obj['template_id']}: {issues}")
    gold_sql = compile_ir_to_sql(ir, layer)
    lints = run_lints(spec_obj["question"], ir, layer)
    if lints:
        raise AssertionError(
            f"gold IR fails lints {spec_obj['template_id']}: "
            f"{[l.blame_id for l in lints]} question={spec_obj['question']!r}"
        )
    row = {
        "id": f"{split}_{index:03d}",
        "schema": layer.name,
        "split": split,
        "slice": spec_obj["slice"],
        "template_id": spec_obj["template_id"],
        "question": spec_obj["question"],
        "gold_ir": ir,
        "gold_sql": gold_sql,
        "pair_id": spec_obj.get("pair_id"),
        "pair_kind": spec_obj.get("pair_kind"),
        "variant_of": spec_obj.get("variant_of"),
        "skeleton": question_skeleton(spec_obj["question"], layer),
    }
    # paraphrase lexical-overlap audit
    if row["slice"] == "paraphrase_synonym":
        overlap = sorted(_question_tokens(row["question"]) & schema_name_tokens(layer))
        row["paraphrase_lexical_overlap"] = overlap
    return row


def _mutate_ir_for_audit(
    ir: Mapping[str, Any], layer, pair_list: Sequence[Tuple[str, str]]
) -> List[Tuple[str, Dict[str, Any]]]:
    """Deterministically generate valid wrong-IR mutations of each type."""
    mutations: List[Tuple[str, Dict[str, Any]]] = []

    def clone() -> Dict[str, Any]:
        return json.loads(json.dumps(ir))

    # wrong_metric: prefer confusable distractor metric pair, then any other
    # metric whose mutated IR compiles cleanly (no compile-error mutations).
    for idx, mname in enumerate(ir.get("metrics", [])):
        candidates: List[str] = []
        for a, b in pair_list:
            if a == mname and b in layer.metrics and b not in candidates:
                candidates.append(b)
            if b == mname and a in layer.metrics and a not in candidates:
                candidates.append(a)
        for cand in layer.metrics:
            if cand != mname and cand not in candidates:
                candidates.append(cand)
        chosen = False
        for partner in candidates:
            mut = clone()
            mut["metrics"][idx] = partner
            if mut.get("having"):
                mut["having"] = [
                    {**h, "metric": partner} if h.get("metric") == mname else h
                    for h in mut["having"]
                ]
            try:
                compile_ir_to_sql(mut, layer)
            except SemanticSQLError:
                continue
            mutations.append(("wrong_metric", mut))
            chosen = True
            break
        if chosen:
            break

    # wrong_distractor_dimension (date/column): replace a used dimension with
    # its confusable partner of the same type when compatible.
    used_dim_positions: List[Tuple[str, Any]] = []
    for i, d in enumerate(ir.get("dimensions", [])):
        used_dim_positions.append(("dimension", (i, d)))
    for i, flt in enumerate(ir.get("filters", [])):
        if flt["field"] in layer.dimensions:
            used_dim_positions.append(("filter", (i, flt["field"])))
    for i, ob in enumerate(ir.get("order_by", [])):
        if ob["field"] in layer.dimensions:
            used_dim_positions.append(("order_by", (i, ob["field"])))
    for kind, (idx, dname) in used_dim_positions:
        partner = None
        for a, b in pair_list:
            if a == dname and b in layer.dimensions:
                partner = b
                break
            if b == dname and a in layer.dimensions:
                partner = a
                break
        if partner is None or partner == dname:
            continue
        if layer.dimensions[partner].type != layer.dimensions[dname].type:
            continue
        mut = clone()
        if kind == "dimension":
            mut["dimensions"][idx] = partner
        elif kind == "filter":
            mut["filters"][idx]["field"] = partner
            # keep value only if it matches partner type; otherwise skip
            if layer.dimensions[partner].type != layer.dimensions[dname].type:
                continue
        elif kind == "order_by":
            mut["order_by"][idx]["field"] = partner
        mutations.append(("wrong_distractor_column", mut))
        break

    # flip equality = <-> !=
    for idx, flt in enumerate(ir.get("filters", [])):
        if flt["op"] in ("=", "!="):
            mut = clone()
            mut["filters"][idx]["op"] = "!=" if flt["op"] == "=" else "="
            mutations.append(("flip_equality", mut))
            break
    # flip comparison </>/<=/>=
    for idx, flt in enumerate(ir.get("filters", [])):
        if flt["op"] in ("<", ">", "<=", ">="):
            mut = clone()
            op_flip = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}
            mut["filters"][idx]["op"] = op_flip[flt["op"]]
            mutations.append(("flip_comparison", mut))
            break
    if not any(m[0] == "flip_comparison" for m in mutations):
        for idx, hav in enumerate(ir.get("having", [])):
            if hav["op"] in ("<", ">", "<=", ">="):
                mut = clone()
                op_flip = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}
                mut["having"][idx]["op"] = op_flip[hav["op"]]
                mutations.append(("flip_comparison", mut))
                break

    # wrong_year
    for idx, flt in enumerate(ir.get("filters", [])):
        val = flt.get("value")
        vals = val if isinstance(val, list) else [val]
        changed = []
        hit = False
        for v in vals:
            if isinstance(v, str):
                m = re.search(r"(19|20)\d{2}", v)
                if m:
                    year = int(m.group(0))
                    new_year = year + 1 if year < 2099 else year - 1
                    changed.append(v[: m.start()] + str(new_year) + v[m.end():])
                    hit = True
                    continue
            if isinstance(v, int) and not isinstance(v, bool) and 1900 <= v <= 2099:
                changed.append(v + 1 if v < 2099 else v - 1)
                hit = True
                continue
            changed.append(v)
        if hit:
            mut = clone()
            mut["filters"][idx]["value"] = changed if isinstance(val, list) else changed[0]
            mutations.append(("wrong_year", mut))
            break

    # dropped_filter: audit dropping each filter independently.
    for fidx in range(len(ir.get("filters", []))):
        mut = clone()
        mut["filters"] = [
            f for j, f in enumerate(mut["filters"]) if j != fidx
        ]
        mutations.append(("dropped_filter", mut))

    # flip_sort
    if ir.get("order_by"):
        mut = clone()
        for ob in mut["order_by"]:
            ob["dir"] = "ASC" if ob["dir"] == "DESC" else "DESC"
        mutations.append(("flip_sort", mut))
    return mutations


def build_all(out_root: str | Path = None) -> Dict[str, Any]:
    root = Path(out_root) if out_root else REPO_ROOT / "experiments" / "semantic_sql"
    artifacts = root / "artifacts"
    db_dir = artifacts / "dbs"
    artifacts.mkdir(parents=True, exist_ok=True)
    db_dir.mkdir(parents=True, exist_ok=True)

    layers = all_schemas()
    db_paths: Dict[str, Dict[str, Path]] = {}
    db_meta: Dict[str, Any] = {}
    for sname, layer in layers.items():
        db_paths[sname] = {}
        for variant in ("primary", "hidden"):
            path = db_dir / f"{sname}_{variant}.sqlite"
            meta = build_schema_db(layer, path, variant=variant)
            meta["sha256"] = sha256_file(path)
            db_paths[sname][variant] = path
            db_meta.setdefault(sname, {})[variant] = meta

    # Build rows and check gold invariants.
    dev_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []
    for split, specs, bucket in (
        ("dev", DEV_SPECS, dev_rows),
        ("test", TEST_SPECS, test_rows),
    ):
        for i, raw in enumerate(specs):
            layer = layers[raw["schema"]]
            row = build_question_row(raw, layer, split, i)
            # Gold execution on primary & hidden DBs.
            for variant in ("primary", "hidden"):
                rows, err = execute_select(db_paths[layer.name][variant], row["gold_sql"])
                row[f"gold_exec_ok_{variant}"] = err is None and rows is not None and len(rows) > 0
                row[f"gold_row_count_{variant}"] = 0 if rows is None else len(rows)
                row[f"gold_error_{variant}"] = err
                if not row[f"gold_exec_ok_{variant}"]:
                    raise AssertionError(
                        f"gold SQL empty/error on {variant} for {row['id']} {row['template_id']}: "
                        f"err={err} sql={row['gold_sql']} question={row['question']!r}"
                    )
            # Oracle 1.00 on gold IR (primary)
            oracle = SemanticGuardOracle(layer)
            res = oracle.score(row["question"], row["gold_ir"], db_paths[layer.name]["primary"])
            row["oracle_rank"] = res.rank
            row["oracle_blame_ids"] = res.blame_ids
            if res.rank != 1.00:
                raise AssertionError(
                    f"gold oracle rank={res.rank} for {row['id']} {row['template_id']}: {res.blame_ids}"
                )
            bucket.append(row)

    # Propagate perturbation pair metadata onto both base and variant rows so
    # paired consistency can group the two members of each pair by pair_id.
    for split_rows in (dev_rows, test_rows):
        by_template = {
            (r["schema"], r["template_id"]): r for r in split_rows
        }
        for row in split_rows:
            if row.get("variant_of"):
                base = by_template.get((row["schema"], row["variant_of"]))
                if base is None:
                    raise AssertionError(
                        f"variant {row['template_id']} references missing base {row['variant_of']}"
                    )
                base["pair_id"] = row["pair_id"]
                base["pair_kind"] = row["pair_kind"]
                row["pair_member"] = "perturbed"
                base["pair_member"] = "base"

    # Paraphrase lexical-overlap audit.
    para_overlaps = [
        {"id": r["id"], "schema": r["schema"], "overlap": r.get("paraphrase_lexical_overlap", [])}
        for r in [*dev_rows, *test_rows]
        if r["slice"] == "paraphrase_synonym"
    ]
    para_bad = [p for p in para_overlaps if p["overlap"]]

    # Template skeleton overlap audit (dev vs test).
    dev_skeletons = {r["skeleton"] for r in dev_rows}
    test_skeletons = {r["skeleton"] for r in test_rows}
    skeleton_overlap = sorted(dev_skeletons & test_skeletons)

    # Schema terminology disjointness audit.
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
    schema_name_overlap = sorted(dev_names & test_names)

    # Hidden-DB mutation distinguishability audit.
    mutation_counts: Dict[str, Dict[str, int]] = {
        k: {"applicable": 0, "distinguished": 0, "compile_error": 0, "exec_error": 0}
        for k in (
            "wrong_metric",
            "wrong_distractor_column",
            "flip_equality",
            "flip_comparison",
            "wrong_year",
            "dropped_filter",
            "flip_sort",
        )
    }
    for row in [*dev_rows, *test_rows]:
        layer = layers[row["schema"]]
        hidden = db_paths[row["schema"]]["hidden"]
        gold_rows, gerr = execute_select(hidden, row["gold_sql"])
        assert gerr is None and gold_rows is not None
        ordered = bool(row["gold_ir"].get("order_by"))
        for mtype, mut_ir in _mutate_ir_for_audit(
            row["gold_ir"], layer, DISTRACTOR_PAIRS.get(row["schema"], [])
        ):
            bucket = mutation_counts[mtype]
            try:
                mut_sql = compile_ir_to_sql(mut_ir, layer)
            except SemanticSQLError:
                bucket["compile_error"] += 1
                continue
            bucket["applicable"] += 1
            mrows, merr = execute_select(hidden, mut_sql)
            if merr is not None or mrows is None:
                bucket["exec_error"] += 1
                bucket["distinguished"] += 1
                continue
            if not rows_equal(gold_rows, mrows, ordered=ordered):
                bucket["distinguished"] += 1
    for mtype, b in mutation_counts.items():
        b["distinguishability_percent"] = (
            round(100.0 * b["distinguished"] / b["applicable"], 2) if b["applicable"] else None
        )

    # Write schemas.json, splits, audit, manifest.
    schemas_json = {
        "schemas": {name: layer.to_dict() for name, layer in layers.items()},
        "dev_schemas": list(DEV_SCHEMA_NAMES),
        "test_schemas": list(TEST_SCHEMA_NAMES),
        "distractor_pairs": {k: [list(p) for p in v] for k, v in DISTRACTOR_PAIRS.items()},
        "expressivity_limits": list(EXPRESSIVITY_LIMITS),
    }
    (artifacts / "schemas.json").write_text(
        json.dumps(schemas_json, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    for name, rows in (("dev", dev_rows), ("test", test_rows)):
        with (artifacts / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    def summarize(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        counts: Dict[str, Any] = {}
        for s in SLICES:
            sub = [r for r in rows if r["slice"] == s]
            counts[s] = len(sub)
        schema_counts = {}
        for r in rows:
            schema_counts[r["schema"]] = schema_counts.get(r["schema"], 0) + 1
        return {
            "n": len(rows),
            "slice_counts": counts,
            "schema_counts": schema_counts,
            "base_n": sum(1 for r in rows if not r.get("variant_of")),
            "perturbation_variants_n": sum(1 for r in rows if r.get("variant_of")),
        }

    audit = {
        "label": "Semantic-BI (NL -> typed QueryIR -> deterministic SQL compiler)",
        "not": "unconstrained Text-to-SQL",
        "dev": summarize(dev_rows),
        "test": summarize(test_rows),
        "slice_share_dev_percent": {
            s: round(100.0 * sum(1 for r in dev_rows if r["slice"] == s) / len(dev_rows), 2)
            for s in SLICES
        },
        "slice_share_test_percent": {
            s: round(100.0 * sum(1 for r in test_rows if r["slice"] == s) / len(test_rows), 2)
            for s in SLICES
        },
        "non_lexical_share_dev_percent": round(
            100.0 * sum(1 for r in dev_rows if r["slice"] != "lexical") / len(dev_rows), 2
        ),
        "non_lexical_share_test_percent": round(
            100.0 * sum(1 for r in test_rows if r["slice"] != "lexical") / len(test_rows), 2
        ),
        "schemas": {
            name: {
                "tables": len(layer.tables),
                "foreign_keys": len(layer.foreign_keys),
                "metrics": len(layer.metrics),
                "composite_metrics": [
                    m.name for m in layer.metrics.values() if m.family != "simple"
                ],
                "dimensions": len(layer.dimensions),
                "primary_db": db_meta[name]["primary"],
                "hidden_db": db_meta[name]["hidden"],
            }
            for name, layer in layers.items()
        },
        "distractor_pairs": {k: [list(p) for p in v] for k, v in DISTRACTOR_PAIRS.items()},
        "paraphrase_lexical_overlap": {
            "n_paraphrase_questions": len(para_overlaps),
            "violations": para_bad,
            "max_overlap_tokens": max((len(p["overlap"]) for p in para_overlaps), default=0),
        },
        "template_skeleton_overlap": {
            "dev_unique_skeletons": len(dev_skeletons),
            "test_unique_skeletons": len(test_skeletons),
            "shared_skeletons": skeleton_overlap,
            "shared_count": len(skeleton_overlap),
        },
        "schema_name_overlap_dev_test": schema_name_overlap,
        "gold_invariants": {
            "gold_ir_compile_ok_percent": 100.0,
            "gold_oracle_rank_1_percent": 100.0,
            "gold_primary_exec_percent": 100.0,
            "gold_hidden_exec_percent": 100.0,
            "lint_fp_on_gold_percent": 0.0,
            "n_rows": len(dev_rows) + len(test_rows),
        },
        "hidden_db_mutation_distinguishability": mutation_counts,
        "expressivity_limits": list(EXPRESSIVITY_LIMITS),
        "gbnf_grammar_sha256": {
            name: hashlib.sha256(build_queryir_gbnf(layer).encode()).hexdigest()
            for name, layer in layers.items()
        },
    }
    (artifacts / "audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    manifest_files = [
        artifacts / "schemas.json",
        artifacts / "dev.jsonl",
        artifacts / "test.jsonl",
        artifacts / "audit.json",
        *[p for s in layers for p in db_paths[s].values()],
    ]
    for extra_name in ("cpu_baseline_report.json", "cpu_baseline_full.json", "phase1_report.md"):
        extra_path = artifacts / extra_name
        if extra_path.exists():
            manifest_files.append(extra_path)
    manifest = {
        "experiment": "EXP-011",
        "phase": 1,
        "label": "Semantic-BI (NL -> QueryIR -> SQL)",
        "split_policy": "schema-disjoint and phrasing-template-disjoint; dev=3 schemas, test=5 schemas",
        "dev_schemas": list(DEV_SCHEMA_NAMES),
        "test_schemas": list(TEST_SCHEMA_NAMES),
        "counts": {"dev": len(dev_rows), "test": len(test_rows)},
        "expressivity_limits": list(EXPRESSIVITY_LIMITS),
        "files": {
            str(p.relative_to(root)): {
                "sha256": sha256_file(p),
                "bytes": p.stat().st_size,
            }
            for p in manifest_files
        },
        "note": "No per-question answer metrics or paraphrase aliases are embedded in schema prompts.",
    }
    (artifacts / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {"audit": audit, "manifest": manifest, "dev": dev_rows, "test": test_rows}


def main() -> int:
    result = build_all()
    print(json.dumps(result["audit"], indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
