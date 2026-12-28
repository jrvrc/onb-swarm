"""Eight schema-disjoint enterprise Semantic-BI schemas and deterministic DB builders.

All metric/dimension descriptions are neutral schema documentation; no test
question paraphrases or alias hints are placed in the semantic layer.  Each
schema has realistic confusable distractors (gross vs net vs refund, date
variants, registered vs active counts, etc.).
"""

from __future__ import annotations

import datetime as _dt
import random
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from onb_swarm.semantic_sql import (  # noqa: E402
    Column,
    Dimension,
    ForeignKey,
    Metric,
    MetricComponent,
    SemanticLayer,
    Table,
    UnionBranch,
)


def C(name: str, ctype: str, *, pk: bool = False, enum: Sequence[str] = ()) -> Column:
    return Column(name=name, type=ctype, primary_key=pk, enum_values=tuple(enum))


def T(name: str, *cols: Column) -> Table:
    return Table(name=name, columns=tuple(cols))


def FK(lt: str, lc: str, rt: str, rc: str) -> ForeignKey:
    return ForeignKey(left_table=lt, left_column=lc, right_table=rt, right_column=rc)


def DIM(name: str, table: str, column: str, description: str) -> Tuple[str, str, str, str]:
    return (name, table, column, description)


def COMP(key: str, table: str, agg: str, expr: str) -> MetricComponent:
    return MetricComponent(key=key, table=table, agg=agg, expr=expr)


def SIMPLE(name: str, description: str, table: str, agg: str, expr: str) -> Metric:
    return Metric(
        name=name,
        description=description,
        family="simple",
        components=(COMP("v", table, agg, expr),),
        formula="{v}",
    )


def COMBO(
    name: str,
    description: str,
    family: str,
    components: Sequence[MetricComponent],
    formula: str,
) -> Metric:
    return Metric(
        name=name,
        description=description,
        family=family,
        components=tuple(components),
        formula=formula,
    )


def UNION_METRIC(
    name: str,
    description: str,
    branches: Sequence[UnionBranch],
    *,
    union_agg: str = "SUM",
) -> Metric:
    return Metric(
        name=name,
        description=description,
        family="union_all",
        union_branches=tuple(branches),
        union_agg=union_agg,
    )


def UBR(table: str, value_expr: str, dim_map: Mapping[str, str]) -> UnionBranch:
    return UnionBranch(table=table, value_expr=value_expr, dimension_map=tuple(dim_map.items()))


def _make_layer(
    name: str,
    tables: Sequence[Table],
    fks: Sequence[ForeignKey],
    dims: Sequence[Tuple[str, str, str, str]],
    metrics: Sequence[Metric],
) -> SemanticLayer:
    tmap = {t.name: t for t in tables}
    dim_objs: List[Dimension] = []
    for dname, tname, cname, desc in dims:
        col = tmap[tname].column(cname)
        dim_objs.append(
            Dimension(
                name=dname,
                table=tname,
                column=cname,
                type=col.type,
                description=desc,
                enum_values=col.enum_values,
            )
        )
    return SemanticLayer(
        name=name,
        tables=tables,
        foreign_keys=fks,
        dimensions=dim_objs,
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# DEV schema 1: SaaS Billing / Subscriptions
# ---------------------------------------------------------------------------


def _saas_billing() -> SemanticLayer:
    tables = [
        T(
            "accounts",
            C("id", "int", pk=True),
            C("company_name", "str"),
            C("country", "str", enum=("US", "Germany", "France", "Japan", "Brazil")),
            C("plan_tier", "str", enum=("Starter", "Growth", "Enterprise")),
            C("created_date", "date"),
            C("status", "str", enum=("active", "churned", "trial")),
            C("seats", "int"),
        ),
        T(
            "subscriptions",
            C("id", "int", pk=True),
            C("account_id", "int"),
            C("plan_type", "str", enum=("monthly", "annual", "usage")),
            C("started_date", "date"),
            C("canceled_date", "date"),
            C("mrr", "float"),
            C("billing_currency", "str", enum=("USD", "EUR", "JPY", "GBP")),
        ),
        T(
            "invoices",
            C("id", "int", pk=True),
            C("subscription_id", "int"),
            C("issue_date", "date"),
            C("due_date", "date"),
            C("paid_date", "date"),
            C("gross_amount", "float"),
            C("discount_amount", "float"),
            C("tax_amount", "float"),
            C("status", "str", enum=("paid", "unpaid", "overdue", "void")),
        ),
        T(
            "refunds",
            C("id", "int", pk=True),
            C("invoice_id", "int"),
            C("refund_date", "date"),
            C("refund_amount", "float"),
            C("reason_code", "str", enum=("duplicate", "dissatisfaction", "billing_error", "other")),
            C("status", "str", enum=("approved", "pending", "rejected")),
        ),
        T(
            "usage_events",
            C("id", "int", pk=True),
            C("subscription_id", "int"),
            C("event_date", "date"),
            C("active_users", "int"),
            C("api_calls", "int"),
            C("storage_gb", "float"),
            C("event_type", "str", enum=("api", "storage", "export")),
        ),
    ]
    fks = [
        FK("subscriptions", "account_id", "accounts", "id"),
        FK("invoices", "subscription_id", "subscriptions", "id"),
        FK("refunds", "invoice_id", "invoices", "id"),
        FK("usage_events", "subscription_id", "subscriptions", "id"),
    ]
    dims = [
        DIM("company_name", "accounts", "company_name", "Registered company name."),
        DIM("account_country", "accounts", "country", "Billing country of the account."),
        DIM("plan_tier", "accounts", "plan_tier", "Contracted plan tier."),
        DIM("account_status", "accounts", "status", "Lifecycle status of the account."),
        DIM("account_created_date", "accounts", "created_date", "Date account record was created."),
        DIM("seats", "accounts", "seats", "Licensed seat count."),
        DIM("plan_type", "subscriptions", "plan_type", "Billing cadence of the subscription."),
        DIM("subscription_started_date", "subscriptions", "started_date", "Subscription start date."),
        DIM("subscription_canceled_date", "subscriptions", "canceled_date", "Subscription cancellation date."),
        DIM("mrr", "subscriptions", "mrr", "Monthly recurring revenue recorded on the subscription."),
        DIM("billing_currency", "subscriptions", "billing_currency", "Currency used for billing."),
        DIM("invoice_issue_date", "invoices", "issue_date", "Invoice issue date."),
        DIM("invoice_due_date", "invoices", "due_date", "Invoice due date."),
        DIM("invoice_paid_date", "invoices", "paid_date", "Date invoice was paid."),
        DIM("invoice_status", "invoices", "status", "Invoice payment status."),
        DIM("invoice_gross_amount", "invoices", "gross_amount", "Gross invoice amount."),
        DIM("invoice_discount_amount", "invoices", "discount_amount", "Discount applied to the invoice."),
        DIM("invoice_tax_amount", "invoices", "tax_amount", "Tax charged on the invoice."),
        DIM("refund_date", "refunds", "refund_date", "Date refund was issued."),
        DIM("refund_reason", "refunds", "reason_code", "Coded reason for refund."),
        DIM("refund_status", "refunds", "status", "Refund approval status."),
        DIM("refund_value", "refunds", "refund_amount", "Refund amount stored on refund records."),
        DIM("usage_event_date", "usage_events", "event_date", "Date of usage event."),
        DIM("usage_event_type", "usage_events", "event_type", "Type of usage event."),
        DIM("active_users_usage", "usage_events", "active_users", "Active users counted in usage event."),
        DIM("api_calls", "usage_events", "api_calls", "API calls counted in usage event."),
        DIM("storage_gb", "usage_events", "storage_gb", "Storage volume in GB."),
    ]
    metrics = [
        SIMPLE("gross_revenue", "Sum of gross invoice amounts.", "invoices", "SUM", "{t}.gross_amount"),
        SIMPLE("discount_total", "Sum of invoice discount amounts.", "invoices", "SUM", "{t}.discount_amount"),
        SIMPLE("tax_total", "Sum of invoice tax amounts.", "invoices", "SUM", "{t}.tax_amount"),
        COMBO(
            "net_revenue",
            "Gross invoice value minus discounts plus tax.",
            "net",
            [
                COMP("gross", "invoices", "SUM", "{t}.gross_amount"),
                COMP("discount", "invoices", "SUM", "{t}.discount_amount"),
                COMP("tax", "invoices", "SUM", "{t}.tax_amount"),
            ],
            "{gross} - {discount} + {tax}",
        ),
        COMBO(
            "discount_rate",
            "Invoice discount value divided by gross invoice value.",
            "ratio",
            [
                COMP("discount", "invoices", "SUM", "{t}.discount_amount"),
                COMP("gross", "invoices", "SUM", "{t}.gross_amount"),
            ],
            "(1.0 * {discount}) / NULLIF({gross}, 0)",
        ),
        SIMPLE(
            "refund_amount",
            "Sum of approved refund amounts.",
            "refunds",
            "SUM",
            "CASE WHEN {t}.status = 'approved' THEN {t}.refund_amount ELSE 0 END",
        ),
        SIMPLE(
            "gross_refund_amount",
            "Sum of all refund amounts regardless of status.",
            "refunds",
            "SUM",
            "{t}.refund_amount",
        ),
        SIMPLE("avg_invoice_value", "Average gross invoice amount.", "invoices", "AVG", "{t}.gross_amount"),
        SIMPLE(
            "paid_invoice_count",
            "Number of invoices with paid status.",
            "invoices",
            "COUNT",
            "CASE WHEN {t}.status = 'paid' THEN 1 ELSE NULL END",
        ),
        SIMPLE(
            "active_account_count",
            "Distinct accounts with active status.",
            "accounts",
            "COUNT_DISTINCT",
            "CASE WHEN {t}.status = 'active' THEN {t}.id ELSE NULL END",
        ),
        SIMPLE(
            "registered_account_count",
            "Distinct accounts on record.",
            "accounts",
            "COUNT_DISTINCT",
            "{t}.id",
        ),
        SIMPLE("avg_active_users", "Average active users per usage event.", "usage_events", "AVG", "{t}.active_users"),
        SIMPLE("total_api_calls", "Sum of API calls in usage events.", "usage_events", "SUM", "{t}.api_calls"),
    ]
    return _make_layer("saas_billing", tables, fks, dims, metrics)


# ---------------------------------------------------------------------------
# DEV schema 2: E-Commerce Orders / Returns
# ---------------------------------------------------------------------------


def _ecommerce_orders() -> SemanticLayer:
    tables = [
        T(
            "customers",
            C("id", "int", pk=True),
            C("full_name", "str"),
            C("country", "str", enum=("US", "Germany", "France", "Japan", "Canada")),
            C("segment", "str", enum=("retail", "wholesale", "vip")),
            C("signup_date", "date"),
            C("status", "str", enum=("active", "inactive", "blocked")),
            C("lifetime_orders", "int"),
        ),
        T(
            "products",
            C("id", "int", pk=True),
            C("product_name", "str"),
            C("category", "str", enum=("electronics", "home", "apparel", "books", "sports")),
            C("list_price", "float"),
            C("cost_price", "float"),
            C("launch_date", "date"),
            C("active_flag", "bool"),
        ),
        T(
            "orders",
            C("id", "int", pk=True),
            C("customer_id", "int"),
            C("order_date", "date"),
            C("shipped_date", "date"),
            C("delivered_date", "date"),
            C("order_status", "str", enum=("pending", "shipped", "delivered", "canceled", "returned")),
            C("channel", "str", enum=("web", "mobile", "store")),
            C("shipping_fee", "float"),
            C("order_total", "float"),
            C("discount_value", "float"),
        ),
        T(
            "order_items",
            C("id", "int", pk=True),
            C("order_id", "int"),
            C("product_id", "int"),
            C("quantity", "int"),
            C("unit_price", "float"),
            C("item_discount", "float"),
            C("item_status", "str", enum=("fulfilled", "returned", "canceled")),
        ),
        T(
            "returns",
            C("id", "int", pk=True),
            C("order_item_id", "int"),
            C("return_date", "date"),
            C("return_amount", "float"),
            C("reason", "str", enum=("damaged", "wrong_item", "changed_mind", "late_delivery")),
            C("resolution", "str", enum=("refunded", "replaced", "rejected")),
        ),
    ]
    fks = [
        FK("orders", "customer_id", "customers", "id"),
        FK("order_items", "order_id", "orders", "id"),
        FK("order_items", "product_id", "products", "id"),
        FK("returns", "order_item_id", "order_items", "id"),
    ]
    dims = [
        DIM("customer_name", "customers", "full_name", "Customer full name."),
        DIM("customer_country", "customers", "country", "Customer billing country."),
        DIM("customer_segment", "customers", "segment", "Customer commercial segment."),
        DIM("signup_date", "customers", "signup_date", "Customer signup date."),
        DIM("customer_status", "customers", "status", "Customer account status."),
        DIM("lifetime_orders", "customers", "lifetime_orders", "Lifetime order count on customer."),
        DIM("product_name", "products", "product_name", "Product display name."),
        DIM("product_category", "products", "category", "Product category."),
        DIM("list_price", "products", "list_price", "Product list price."),
        DIM("cost_price", "products", "cost_price", "Product cost price."),
        DIM("product_launch_date", "products", "launch_date", "Product launch date."),
        DIM("product_active_flag", "products", "active_flag", "Whether product is active."),
        DIM("order_date", "orders", "order_date", "Date order was placed."),
        DIM("shipped_date", "orders", "shipped_date", "Date order was shipped."),
        DIM("delivered_date", "orders", "delivered_date", "Date order was delivered."),
        DIM("order_status", "orders", "order_status", "Current order status."),
        DIM("sales_channel", "orders", "channel", "Sales channel."),
        DIM("shipping_fee", "orders", "shipping_fee", "Shipping fee on order."),
        DIM("order_total_value", "orders", "order_total", "Order total amount."),
        DIM("order_discount_value", "orders", "discount_value", "Order discount amount."),
        DIM("item_quantity", "order_items", "quantity", "Quantity on order item."),
        DIM("item_unit_price", "order_items", "unit_price", "Unit price on order item."),
        DIM("item_discount_value", "order_items", "item_discount", "Discount on order item."),
        DIM("item_status", "order_items", "item_status", "Fulfillment status of order item."),
        DIM("return_date", "returns", "return_date", "Date return was recorded."),
        DIM("return_value", "returns", "return_amount", "Return amount recorded."),
        DIM("return_reason", "returns", "reason", "Coded return reason."),
        DIM("return_resolution", "returns", "resolution", "Return resolution status."),
    ]
    metrics = [
        SIMPLE(
            "gross_sales",
            "Sum of quantity times unit price on order items.",
            "order_items",
            "SUM",
            "{t}.quantity * {t}.unit_price",
        ),
        SIMPLE(
            "item_discount_total",
            "Sum of discounts on order items.",
            "order_items",
            "SUM",
            "{t}.item_discount",
        ),
        COMBO(
            "net_sales",
            "Order-item gross value minus item discounts minus returned-item value.",
            "net",
            [
                COMP("gross", "order_items", "SUM", "{t}.quantity * {t}.unit_price"),
                COMP("discount", "order_items", "SUM", "{t}.item_discount"),
                COMP(
                    "returned",
                    "order_items",
                    "SUM",
                    "CASE WHEN {t}.item_status = 'returned' THEN {t}.quantity * {t}.unit_price ELSE 0 END",
                ),
            ],
            "{gross} - {discount} - {returned}",
        ),
        COMBO(
            "item_return_rate",
            "Returned-item value divided by gross order-item value.",
            "ratio",
            [
                COMP(
                    "returned",
                    "order_items",
                    "SUM",
                    "CASE WHEN {t}.item_status = 'returned' THEN {t}.quantity * {t}.unit_price ELSE 0 END",
                ),
                COMP("gross", "order_items", "SUM", "{t}.quantity * {t}.unit_price"),
            ],
            "(1.0 * {returned}) / NULLIF({gross}, 0)",
        ),
        SIMPLE(
            "refunded_return_amount",
            "Sum of return amounts with refunded resolution.",
            "returns",
            "SUM",
            "CASE WHEN {t}.resolution = 'refunded' THEN {t}.return_amount ELSE 0 END",
        ),
        SIMPLE(
            "requested_return_amount",
            "Sum of all requested return amounts.",
            "returns",
            "SUM",
            "{t}.return_amount",
        ),
        SIMPLE("order_count", "Number of orders.", "orders", "COUNT", "1"),
        SIMPLE(
            "delivered_order_count",
            "Number of delivered orders.",
            "orders",
            "COUNT",
            "CASE WHEN {t}.order_status = 'delivered' THEN 1 ELSE NULL END",
        ),
        SIMPLE(
            "canceled_order_count",
            "Number of canceled orders.",
            "orders",
            "COUNT",
            "CASE WHEN {t}.order_status = 'canceled' THEN 1 ELSE NULL END",
        ),
        SIMPLE("avg_order_value", "Average order total.", "orders", "AVG", "{t}.order_total"),
        SIMPLE(
            "active_product_count",
            "Distinct active products.",
            "products",
            "COUNT_DISTINCT",
            "CASE WHEN {t}.active_flag = 1 THEN {t}.id ELSE NULL END",
        ),
        SIMPLE(
            "registered_product_count",
            "Distinct products on record.",
            "products",
            "COUNT_DISTINCT",
            "{t}.id",
        ),
        SIMPLE(
            "purchasing_customer_count",
            "Distinct customers with at least one order row.",
            "orders",
            "COUNT_DISTINCT",
            "{t}.customer_id",
        ),
        SIMPLE(
            "registered_customer_count",
            "Distinct customers on record.",
            "customers",
            "COUNT_DISTINCT",
            "{t}.id",
        ),
        SIMPLE("total_shipping_fees", "Sum of shipping fees.", "orders", "SUM", "{t}.shipping_fee"),
    ]
    return _make_layer("ecommerce_orders", tables, fks, dims, metrics)


# ---------------------------------------------------------------------------
# DEV schema 3: Sports League
# ---------------------------------------------------------------------------


def _sports_league() -> SemanticLayer:
    teams = ("Harbor Hawks", "Meadow Bears", "Ridge Wolves", "Summit Foxes", "Valley Otters", "North Giants")
    cities = ("Boston", "Denver", "Seattle", "Austin", "Miami", "Portland")
    tables = [
        T(
            "teams",
            C("id", "int", pk=True),
            C("team_name", "str", enum=teams),
            C("city", "str", enum=cities),
            C("conference", "str", enum=("East", "West")),
            C("founded_year", "int"),
            C("stadium_capacity", "int"),
        ),
        T(
            "players",
            C("id", "int", pk=True),
            C("team_id", "int"),
            C("player_name", "str"),
            C("position", "str", enum=("guard", "forward", "center", "pitcher", "catcher")),
            C("birth_date", "date"),
            C("salary", "float"),
            C("active_flag", "bool"),
        ),
        T(
            "games",
            C("id", "int", pk=True),
            C("home_team_id", "int"),
            C("season_year", "int"),
            C("game_date", "date"),
            C("home_team", "str", enum=teams),
            C("away_team", "str", enum=teams),
            C("home_score", "int"),
            C("away_score", "int"),
            C("game_status", "str", enum=("scheduled", "completed", "postponed", "canceled")),
            C("venue_city", "str", enum=cities),
        ),
        T(
            "player_game_stats",
            C("id", "int", pk=True),
            C("game_id", "int"),
            C("player_id", "int"),
            C("points", "int"),
            C("rebounds", "int"),
            C("assists", "int"),
            C("minutes_played", "int"),
            C("starter_flag", "bool"),
        ),
        T(
            "tickets",
            C("id", "int", pk=True),
            C("game_id", "int"),
            C("sale_date", "date"),
            C("price", "float"),
            C("quantity", "int"),
            C("channel", "str", enum=("online", "box_office", "resale")),
            C("status", "str", enum=("sold", "refunded", "canceled")),
        ),
        T(
            "sponsorships",
            C("id", "int", pk=True),
            C("team_id", "int"),
            C("sponsor_name", "str"),
            C("tier", "str", enum=("gold", "silver", "bronze")),
            C("start_date", "date"),
            C("end_date", "date"),
            C("annual_value", "float"),
        ),
    ]
    fks = [
        FK("players", "team_id", "teams", "id"),
        FK("games", "home_team_id", "teams", "id"),
        FK("player_game_stats", "game_id", "games", "id"),
        FK("player_game_stats", "player_id", "players", "id"),
        FK("tickets", "game_id", "games", "id"),
        FK("sponsorships", "team_id", "teams", "id"),
    ]
    dims = [
        DIM("team_label", "teams", "team_name", "Franchise team name."),
        DIM("team_city", "teams", "city", "Franchise city."),
        DIM("conference", "teams", "conference", "Conference affiliation."),
        DIM("founded_year", "teams", "founded_year", "Year franchise was founded."),
        DIM("stadium_capacity", "teams", "stadium_capacity", "Stadium seating capacity."),
        DIM("player_name", "players", "player_name", "Player full name."),
        DIM("player_position", "players", "position", "Player position."),
        DIM("player_birth_date", "players", "birth_date", "Player birth date."),
        DIM("player_salary", "players", "salary", "Player annual salary."),
        DIM("player_active_flag", "players", "active_flag", "Whether player is active."),
        DIM("season_year", "games", "season_year", "Season year of game."),
        DIM("game_date", "games", "game_date", "Game date."),
        DIM("home_team_name", "games", "home_team", "Home team name on game record."),
        DIM("away_team_name", "games", "away_team", "Away team name on game record."),
        DIM("participating_team", "games", "home_team", "Team participating in a game record."),
        DIM("game_status", "games", "game_status", "Scheduled/completed state of game."),
        DIM("venue_city", "games", "venue_city", "City hosting the game."),
        DIM("home_score", "games", "home_score", "Home team score."),
        DIM("away_score", "games", "away_score", "Away team score."),
        DIM("stat_points", "player_game_stats", "points", "Points recorded in player game stat."),
        DIM("stat_rebounds", "player_game_stats", "rebounds", "Rebounds recorded in player game stat."),
        DIM("stat_assists", "player_game_stats", "assists", "Assists recorded in player game stat."),
        DIM("starter_flag", "player_game_stats", "starter_flag", "Whether player started the game."),
        DIM("ticket_sale_date", "tickets", "sale_date", "Date ticket was sold."),
        DIM("ticket_price", "tickets", "price", "Unit ticket price."),
        DIM("ticket_quantity", "tickets", "quantity", "Tickets sold on record."),
        DIM("ticket_channel", "tickets", "channel", "Ticket sales channel."),
        DIM("ticket_status", "tickets", "status", "Ticket status."),
        DIM("sponsor_tier", "sponsorships", "tier", "Sponsorship tier."),
        DIM("sponsorship_annual_value", "sponsorships", "annual_value", "Annual sponsorship value."),
    ]
    metrics = [
        UNION_METRIC(
            "total_games",
            "Count of participating team-game appearances across home and away roles.",
            [
                UBR(
                    "games",
                    "1",
                    {
                        "participating_team": "home_team",
                        "season_year": "season_year",
                        "game_date": "game_date",
                        "game_status": "game_status",
                        "venue_city": "venue_city",
                    },
                ),
                UBR(
                    "games",
                    "1",
                    {
                        "participating_team": "away_team",
                        "season_year": "season_year",
                        "game_date": "game_date",
                        "game_status": "game_status",
                        "venue_city": "venue_city",
                    },
                ),
            ],
            union_agg="SUM",
        ),
        SIMPLE("total_points_scored", "Sum of points in player game stats.", "player_game_stats", "SUM", "{t}.points"),
        SIMPLE("avg_player_points", "Average points in player game stats.", "player_game_stats", "AVG", "{t}.points"),
        SIMPLE("total_rebounds", "Sum of rebounds in player game stats.", "player_game_stats", "SUM", "{t}.rebounds"),
        SIMPLE("total_assists", "Sum of assists in player game stats.", "player_game_stats", "SUM", "{t}.assists"),
        SIMPLE(
            "home_win_count",
            "Count of games where home score exceeded away score.",
            "games",
            "COUNT",
            "CASE WHEN {t}.home_score > {t}.away_score THEN 1 ELSE NULL END",
        ),
        SIMPLE("avg_home_score", "Average home team score.", "games", "AVG", "{t}.home_score"),
        SIMPLE(
            "gross_ticket_revenue",
            "Sum of ticket price times quantity sold.",
            "tickets",
            "SUM",
            "{t}.price * {t}.quantity",
        ),
        COMBO(
            "net_ticket_revenue",
            "Ticket revenue minus refunded ticket value.",
            "net",
            [
                COMP("gross", "tickets", "SUM", "{t}.price * {t}.quantity"),
                COMP(
                    "refunded",
                    "tickets",
                    "SUM",
                    "CASE WHEN {t}.status = 'refunded' THEN {t}.price * {t}.quantity ELSE 0 END",
                ),
            ],
            "{gross} - {refunded}",
        ),
        SIMPLE("sponsorship_value", "Sum of annual sponsorship values.", "sponsorships", "SUM", "{t}.annual_value"),
        SIMPLE(
            "gold_sponsor_value",
            "Sum of annual values for gold-tier sponsorships.",
            "sponsorships",
            "SUM",
            "CASE WHEN {t}.tier = 'gold' THEN {t}.annual_value ELSE 0 END",
        ),
        SIMPLE(
            "active_player_count",
            "Distinct active players.",
            "players",
            "COUNT_DISTINCT",
            "CASE WHEN {t}.active_flag = 1 THEN {t}.id ELSE NULL END",
        ),
        SIMPLE(
            "registered_player_count",
            "Distinct players on record.",
            "players",
            "COUNT_DISTINCT",
            "{t}.id",
        ),
        SIMPLE("avg_player_salary", "Average player annual salary.", "players", "AVG", "{t}.salary"),
    ]
    return _make_layer("sports_league", tables, fks, dims, metrics)


# ---------------------------------------------------------------------------
# TEST schema 4: Projects & HR / Locations
# ---------------------------------------------------------------------------


def _projects_hr() -> SemanticLayer:
    tables = [
        T(
            "locations",
            C("id", "int", pk=True),
            C("city", "str", enum=("Berlin", "Paris", "Austin", "Tokyo", "Toronto")),
            C("region", "str", enum=("EMEA", "AMER", "APAC")),
            C("opened_date", "date"),
            C("headcount_capacity", "int"),
            C("cost_index", "float"),
        ),
        T(
            "departments",
            C("id", "int", pk=True),
            C("department_name", "str", enum=("Engineering", "Sales", "Marketing", "Operations", "Finance")),
            C("location_id", "int"),
            C("budget", "float"),
            C("headcount_target", "int"),
            C("created_date", "date"),
        ),
        T(
            "employees",
            C("id", "int", pk=True),
            C("department_id", "int"),
            C("employee_name", "str"),
            C("role_level", "str", enum=("junior", "mid", "senior", "lead")),
            C("hire_date", "date"),
            C("termination_date", "date"),
            C("salary", "float"),
            C("status", "str", enum=("active", "leave", "terminated")),
        ),
        T(
            "projects",
            C("id", "int", pk=True),
            C("department_id", "int"),
            C("project_name", "str"),
            C("start_date", "date"),
            C("end_date", "date"),
            C("project_status", "str", enum=("planned", "active", "completed", "canceled")),
            C("priority", "str", enum=("low", "medium", "high", "critical")),
            C("budget", "float"),
            C("actual_cost", "float"),
        ),
        T(
            "assignments",
            C("id", "int", pk=True),
            C("employee_id", "int"),
            C("project_id", "int"),
            C("assigned_date", "date"),
            C("hours_logged", "float"),
            C("billable_hours", "float"),
            C("role_on_project", "str", enum=("developer", "manager", "analyst", "designer")),
        ),
        T(
            "expenses",
            C("id", "int", pk=True),
            C("project_id", "int"),
            C("expense_date", "date"),
            C("expense_amount", "float"),
            C("category", "str", enum=("travel", "software", "hardware", "training", "contractor")),
            C("approval_status", "str", enum=("approved", "pending", "rejected")),
        ),
    ]
    fks = [
        FK("departments", "location_id", "locations", "id"),
        FK("employees", "department_id", "departments", "id"),
        FK("projects", "department_id", "departments", "id"),
        FK("assignments", "employee_id", "employees", "id"),
        FK("assignments", "project_id", "projects", "id"),
        FK("expenses", "project_id", "projects", "id"),
    ]
    dims = [
        DIM("location_city", "locations", "city", "City of the office location."),
        DIM("region", "locations", "region", "Geographic region of location."),
        DIM("location_opened_date", "locations", "opened_date", "Date location opened."),
        DIM("headcount_capacity", "locations", "headcount_capacity", "Seating capacity at location."),
        DIM("cost_index", "locations", "cost_index", "Relative cost index for location."),
        DIM("department_name", "departments", "department_name", "Department name."),
        DIM("department_budget_value", "departments", "budget", "Department budget amount."),
        DIM("headcount_target", "departments", "headcount_target", "Target headcount for department."),
        DIM("department_created_date", "departments", "created_date", "Date department was created."),
        DIM("employee_name", "employees", "employee_name", "Employee name."),
        DIM("role_level", "employees", "role_level", "Employee seniority level."),
        DIM("hire_date", "employees", "hire_date", "Employee hire date."),
        DIM("termination_date", "employees", "termination_date", "Employee termination date."),
        DIM("employee_status", "employees", "status", "Employee status."),
        DIM("base_salary", "employees", "salary", "Employee annual base salary."),
        DIM("project_name", "projects", "project_name", "Project name."),
        DIM("project_start_date", "projects", "start_date", "Project start date."),
        DIM("project_end_date", "projects", "end_date", "Project end date."),
        DIM("project_status", "projects", "project_status", "Project lifecycle status."),
        DIM("project_priority", "projects", "priority", "Project priority."),
        DIM("project_budget_value", "projects", "budget", "Approved project budget."),
        DIM("project_actual_cost", "projects", "actual_cost", "Actual cost recorded for project."),
        DIM("assignment_date", "assignments", "assigned_date", "Date employee assigned to project."),
        DIM("hours_logged", "assignments", "hours_logged", "Hours logged on assignment."),
        DIM("billable_hours", "assignments", "billable_hours", "Billable hours on assignment."),
        DIM("role_on_project", "assignments", "role_on_project", "Role of employee on project."),
        DIM("expense_date", "expenses", "expense_date", "Expense date."),
        DIM("expense_value", "expenses", "expense_amount", "Expense amount."),
        DIM("expense_category", "expenses", "category", "Expense category."),
        DIM("expense_approval_status", "expenses", "approval_status", "Expense approval status."),
    ]
    metrics = [
        SIMPLE("total_employee_count", "Distinct employees on record.", "employees", "COUNT_DISTINCT", "{t}.id"),
        SIMPLE(
            "active_employee_count",
            "Distinct employees with active status.",
            "employees",
            "COUNT_DISTINCT",
            "CASE WHEN {t}.status = 'active' THEN {t}.id ELSE NULL END",
        ),
        SIMPLE(
            "terminated_employee_count",
            "Distinct employees with terminated status.",
            "employees",
            "COUNT_DISTINCT",
            "CASE WHEN {t}.status = 'terminated' THEN {t}.id ELSE NULL END",
        ),
        SIMPLE("department_budget_total", "Sum of department budgets.", "departments", "SUM", "{t}.budget"),
        SIMPLE("total_project_budget", "Sum of project budgets.", "projects", "SUM", "{t}.budget"),
        COMBO(
            "net_project_variance",
            "Project budget minus actual project cost.",
            "net",
            [
                COMP("budget", "projects", "SUM", "{t}.budget"),
                COMP("actual", "projects", "SUM", "{t}.actual_cost"),
            ],
            "{budget} - {actual}",
        ),
        COMBO(
            "budget_utilization_ratio",
            "Actual project cost divided by project budget.",
            "ratio",
            [
                COMP("actual", "projects", "SUM", "{t}.actual_cost"),
                COMP("budget", "projects", "SUM", "{t}.budget"),
            ],
            "(1.0 * {actual}) / NULLIF({budget}, 0)",
        ),
        SIMPLE(
            "approved_expense_total",
            "Sum of approved expense amounts.",
            "expenses",
            "SUM",
            "CASE WHEN {t}.approval_status = 'approved' THEN {t}.expense_amount ELSE 0 END",
        ),
        SIMPLE(
            "submitted_expense_total",
            "Sum of all submitted expense amounts.",
            "expenses",
            "SUM",
            "{t}.expense_amount",
        ),
        SIMPLE("avg_expense_amount", "Average submitted expense amount.", "expenses", "AVG", "{t}.expense_amount"),
        SIMPLE(
            "active_project_count",
            "Distinct projects with active status.",
            "projects",
            "COUNT_DISTINCT",
            "CASE WHEN {t}.project_status = 'active' THEN {t}.id ELSE NULL END",
        ),
        SIMPLE("total_project_count", "Distinct projects on record.", "projects", "COUNT_DISTINCT", "{t}.id"),
    ]
    return _make_layer("projects_hr", tables, fks, dims, metrics)


# ---------------------------------------------------------------------------
# TEST schema 5: Logistics / Cargo / Safety
# ---------------------------------------------------------------------------


def _logistics_cargo() -> SemanticLayer:
    port_names = ("Hamburg", "Rotterdam", "Singapore", "Tokyo", "Houston", "Busan")
    tables = [
        T(
            "vessels",
            C("id", "int", pk=True),
            C("vessel_name", "str"),
            C("vessel_type", "str", enum=("cargo", "tanker", "container", "reefer")),
            C("flag_country", "str", enum=("Panama", "Liberia", "Germany", "Japan", "Greece")),
            C("built_year", "int"),
            C("capacity_teu", "int"),
            C("active_flag", "bool"),
        ),
        T(
            "ports",
            C("id", "int", pk=True),
            C("port_name", "str", enum=port_names),
            C("country", "str", enum=("Germany", "Netherlands", "Singapore", "Japan", "US", "South Korea")),
            C("region", "str", enum=("Europe", "Asia", "Americas")),
            C("port_charge", "float"),
        ),
        T(
            "voyages",
            C("id", "int", pk=True),
            C("vessel_id", "int"),
            C("origin_port_id", "int"),
            C("destination_port", "str", enum=port_names),
            C("departure_date", "date"),
            C("arrival_date", "date"),
            C("voyage_status", "str", enum=("scheduled", "in_transit", "completed", "delayed", "canceled")),
            C("cargo_tonnage", "float"),
            C("distance_nm", "float"),
        ),
        T(
            "cargo_items",
            C("id", "int", pk=True),
            C("voyage_id", "int"),
            C("cargo_type", "str", enum=("grain", "electronics", "machinery", "chemicals", "apparel")),
            C("declared_value", "float"),
            C("weight_tons", "float"),
            C("insured_flag", "bool"),
            C("item_status", "str", enum=("loaded", "delivered", "damaged", "lost")),
        ),
        T(
            "safety_incidents",
            C("id", "int", pk=True),
            C("voyage_id", "int"),
            C("incident_date", "date"),
            C("severity", "str", enum=("minor", "moderate", "major", "critical")),
            C("incident_type", "str", enum=("spill", "collision", "fire", "equipment_failure", "weather")),
            C("resolved_flag", "bool"),
            C("downtime_hours", "float"),
        ),
        T(
            "claims",
            C("id", "int", pk=True),
            C("cargo_item_id", "int"),
            C("claim_date", "date"),
            C("claim_amount", "float"),
            C("claim_status", "str", enum=("open", "approved", "denied")),
            C("claim_reason", "str", enum=("damage", "delay", "loss", "contamination")),
        ),
    ]
    fks = [
        FK("voyages", "vessel_id", "vessels", "id"),
        FK("voyages", "origin_port_id", "ports", "id"),
        FK("cargo_items", "voyage_id", "voyages", "id"),
        FK("safety_incidents", "voyage_id", "voyages", "id"),
        FK("claims", "cargo_item_id", "cargo_items", "id"),
    ]
    dims = [
        DIM("vessel_name", "vessels", "vessel_name", "Vessel name."),
        DIM("vessel_type", "vessels", "vessel_type", "Vessel class."),
        DIM("flag_country", "vessels", "flag_country", "Vessel flag country."),
        DIM("built_year", "vessels", "built_year", "Year vessel was built."),
        DIM("capacity_teu", "vessels", "capacity_teu", "Container capacity in TEU."),
        DIM("port_name", "ports", "port_name", "Origin port name."),
        DIM("port_country", "ports", "country", "Origin port country."),
        DIM("port_region", "ports", "region", "Origin port region."),
        DIM("port_charge", "ports", "port_charge", "Port charge amount."),
        DIM("destination_port", "voyages", "destination_port", "Destination port name."),
        DIM("departure_date", "voyages", "departure_date", "Voyage departure date."),
        DIM("arrival_date", "voyages", "arrival_date", "Voyage arrival date."),
        DIM("voyage_status", "voyages", "voyage_status", "Voyage status."),
        DIM("cargo_tonnage", "voyages", "cargo_tonnage", "Cargo tonnage on voyage."),
        DIM("distance_nm", "voyages", "distance_nm", "Voyage distance in nautical miles."),
        DIM("cargo_type", "cargo_items", "cargo_type", "Cargo type."),
        DIM("cargo_declared_value", "cargo_items", "declared_value", "Declared value of cargo item."),
        DIM("weight_tons", "cargo_items", "weight_tons", "Cargo weight in tons."),
        DIM("insured_flag", "cargo_items", "insured_flag", "Whether cargo item is insured."),
        DIM("cargo_status", "cargo_items", "item_status", "Cargo item status."),
        DIM("incident_date", "safety_incidents", "incident_date", "Safety incident date."),
        DIM("severity", "safety_incidents", "severity", "Safety incident severity."),
        DIM("incident_type", "safety_incidents", "incident_type", "Safety incident type."),
        DIM("resolved_flag", "safety_incidents", "resolved_flag", "Whether incident is resolved."),
        DIM("downtime_hours", "safety_incidents", "downtime_hours", "Downtime hours caused by incident."),
        DIM("claim_date", "claims", "claim_date", "Claim date."),
        DIM("claimed_value", "claims", "claim_amount", "Claim amount recorded."),
        DIM("claim_status", "claims", "claim_status", "Claim status."),
        DIM("claim_reason", "claims", "claim_reason", "Coded claim reason."),
    ]
    metrics = [
        SIMPLE("total_cargo_value", "Sum of declared cargo item values.", "cargo_items", "SUM", "{t}.declared_value"),
        SIMPLE(
            "insured_cargo_value",
            "Sum of declared value for insured cargo items.",
            "cargo_items",
            "SUM",
            "CASE WHEN {t}.insured_flag = 1 THEN {t}.declared_value ELSE 0 END",
        ),
        COMBO(
            "net_cargo_value",
            "Declared cargo value minus value of damaged or lost items.",
            "net",
            [
                COMP("declared", "cargo_items", "SUM", "{t}.declared_value"),
                COMP(
                    "impaired",
                    "cargo_items",
                    "SUM",
                    "CASE WHEN {t}.item_status IN ('damaged','lost') THEN {t}.declared_value ELSE 0 END",
                ),
            ],
            "{declared} - {impaired}",
        ),
        COMBO(
            "insured_cargo_share",
            "Insured cargo value divided by total declared cargo value.",
            "ratio",
            [
                COMP(
                    "insured",
                    "cargo_items",
                    "SUM",
                    "CASE WHEN {t}.insured_flag = 1 THEN {t}.declared_value ELSE 0 END",
                ),
                COMP("declared", "cargo_items", "SUM", "{t}.declared_value"),
            ],
            "(1.0 * {insured}) / NULLIF({declared}, 0)",
        ),
        SIMPLE("total_claims_amount", "Sum of all claim amounts.", "claims", "SUM", "{t}.claim_amount"),
        SIMPLE(
            "approved_claims_amount",
            "Sum of approved claim amounts.",
            "claims",
            "SUM",
            "CASE WHEN {t}.claim_status = 'approved' THEN {t}.claim_amount ELSE 0 END",
        ),
        SIMPLE("voyage_count", "Distinct voyages.", "voyages", "COUNT_DISTINCT", "{t}.id"),
        SIMPLE(
            "completed_voyage_count",
            "Distinct voyages with completed status.",
            "voyages",
            "COUNT_DISTINCT",
            "CASE WHEN {t}.voyage_status = 'completed' THEN {t}.id ELSE NULL END",
        ),
        SIMPLE(
            "delayed_voyage_count",
            "Distinct voyages with delayed status.",
            "voyages",
            "COUNT_DISTINCT",
            "CASE WHEN {t}.voyage_status = 'delayed' THEN {t}.id ELSE NULL END",
        ),
        SIMPLE("avg_distance_nm", "Average voyage distance in nautical miles.", "voyages", "AVG", "{t}.distance_nm"),
        SIMPLE("safety_incident_count", "Count of safety incidents.", "safety_incidents", "COUNT", "1"),
        SIMPLE(
            "critical_incident_count",
            "Count of safety incidents with critical severity.",
            "safety_incidents",
            "COUNT",
            "CASE WHEN {t}.severity = 'critical' THEN 1 ELSE NULL END",
        ),
        SIMPLE(
            "total_downtime_hours",
            "Sum of downtime hours from safety incidents.",
            "safety_incidents",
            "SUM",
            "{t}.downtime_hours",
        ),
        SIMPLE(
            "active_vessel_count",
            "Distinct vessels with active flag.",
            "vessels",
            "COUNT_DISTINCT",
            "CASE WHEN {t}.active_flag = 1 THEN {t}.id ELSE NULL END",
        ),
        SIMPLE(
            "registered_vessel_count",
            "Distinct vessels on record.",
            "vessels",
            "COUNT_DISTINCT",
            "{t}.id",
        ),
    ]
    return _make_layer("logistics_cargo", tables, fks, dims, metrics)


# ---------------------------------------------------------------------------
# TEST schema 6: Healthcare Appointments
# ---------------------------------------------------------------------------


def _healthcare_appointments() -> SemanticLayer:
    tables = [
        T(
            "clinics",
            C("id", "int", pk=True),
            C("clinic_name", "str", enum=("North Clinic", "Harbor Clinic", "Central Clinic", "Valley Clinic")),
            C("city", "str", enum=("Boston", "Seattle", "Austin", "Denver")),
            C("region", "str", enum=("East", "West", "Central")),
            C("opened_date", "date"),
            C("room_count", "int"),
        ),
        T(
            "providers",
            C("id", "int", pk=True),
            C("clinic_id", "int"),
            C("provider_name", "str"),
            C("specialty", "str", enum=("cardiology", "pediatrics", "dermatology", "orthopedics", "general")),
            C("hire_date", "date"),
            C("hourly_rate", "float"),
            C("employment_status", "str", enum=("active", "leave", "departed")),
        ),
        T(
            "patients",
            C("id", "int", pk=True),
            C("patient_name", "str"),
            C("birth_date", "date"),
            C("gender", "str", enum=("F", "M", "X")),
            C("city", "str", enum=("Boston", "Seattle", "Austin", "Denver", "Miami")),
            C("insurance_plan", "str", enum=("basic", "silver", "gold", "none")),
            C("registered_date", "date"),
            C("active_flag", "bool"),
        ),
        T(
            "appointments",
            C("id", "int", pk=True),
            C("patient_id", "int"),
            C("provider_id", "int"),
            C("scheduled_date", "date"),
            C("appointment_date", "date"),
            C("appointment_status", "str", enum=("scheduled", "completed", "canceled", "no_show")),
            C("visit_type", "str", enum=("in_person", "telehealth", "follow_up")),
            C("duration_minutes", "int"),
            C("copay_amount", "float"),
        ),
        T(
            "billing_claims",
            C("id", "int", pk=True),
            C("appointment_id", "int"),
            C("submitted_date", "date"),
            C("paid_date", "date"),
            C("billed_amount", "float"),
            C("allowed_amount", "float"),
            C("paid_amount", "float"),
            C("claim_status", "str", enum=("submitted", "paid", "denied", "pending")),
        ),
        T(
            "prescriptions",
            C("id", "int", pk=True),
            C("appointment_id", "int"),
            C("drug_class", "str", enum=("antibiotic", "analgesic", "cardiovascular", "dermatologic", "other")),
            C("prescribed_date", "date"),
            C("quantity", "int"),
            C("unit_price", "float"),
            C("refill_count", "int"),
        ),
    ]
    fks = [
        FK("providers", "clinic_id", "clinics", "id"),
        FK("appointments", "patient_id", "patients", "id"),
        FK("appointments", "provider_id", "providers", "id"),
        FK("billing_claims", "appointment_id", "appointments", "id"),
        FK("prescriptions", "appointment_id", "appointments", "id"),
    ]
    dims = [
        DIM("clinic_name", "clinics", "clinic_name", "Clinic name."),
        DIM("clinic_city", "clinics", "city", "Clinic city."),
        DIM("clinic_region", "clinics", "region", "Clinic region."),
        DIM("provider_name", "providers", "provider_name", "Provider name."),
        DIM("specialty", "providers", "specialty", "Provider specialty."),
        DIM("provider_hire_date", "providers", "hire_date", "Provider hire date."),
        DIM("hourly_rate", "providers", "hourly_rate", "Provider hourly rate."),
        DIM("employment_status", "providers", "employment_status", "Provider employment status."),
        DIM("patient_name", "patients", "patient_name", "Patient name."),
        DIM("patient_birth_date", "patients", "birth_date", "Patient birth date."),
        DIM("patient_city", "patients", "city", "Patient city."),
        DIM("insurance_plan", "patients", "insurance_plan", "Patient insurance plan."),
        DIM("registered_date", "patients", "registered_date", "Patient registration date."),
        DIM("patient_active_flag", "patients", "active_flag", "Whether patient is active."),
        DIM("scheduled_date", "appointments", "scheduled_date", "Date appointment was scheduled."),
        DIM("appointment_date", "appointments", "appointment_date", "Appointment visit date."),
        DIM("appointment_status", "appointments", "appointment_status", "Appointment status."),
        DIM("visit_type", "appointments", "visit_type", "Appointment visit type."),
        DIM("duration_minutes", "appointments", "duration_minutes", "Appointment duration in minutes."),
        DIM("copay_amount", "appointments", "copay_amount", "Patient copay amount."),
        DIM("claim_submitted_date", "billing_claims", "submitted_date", "Claim submission date."),
        DIM("claim_paid_date", "billing_claims", "paid_date", "Claim paid date."),
        DIM("billed_value", "billing_claims", "billed_amount", "Billed amount on claim."),
        DIM("allowed_value", "billing_claims", "allowed_amount", "Allowed amount on claim."),
        DIM("paid_value", "billing_claims", "paid_amount", "Paid amount on claim."),
        DIM("claim_status", "billing_claims", "claim_status", "Billing claim status."),
        DIM("drug_class", "prescriptions", "drug_class", "Medication class."),
        DIM("prescribed_date", "prescriptions", "prescribed_date", "Prescription date."),
        DIM("unit_price", "prescriptions", "unit_price", "Prescription unit price."),
        DIM("refill_count", "prescriptions", "refill_count", "Prescription refill count."),
    ]
    metrics = [
        SIMPLE("total_appointments", "Count of appointments.", "appointments", "COUNT", "1"),
        SIMPLE(
            "completed_appointments",
            "Count of completed appointments.",
            "appointments",
            "COUNT",
            "CASE WHEN {t}.appointment_status = 'completed' THEN 1 ELSE NULL END",
        ),
        SIMPLE(
            "canceled_appointments",
            "Count of canceled appointments.",
            "appointments",
            "COUNT",
            "CASE WHEN {t}.appointment_status = 'canceled' THEN 1 ELSE NULL END",
        ),
        SIMPLE(
            "telehealth_appointments",
            "Count of telehealth appointments.",
            "appointments",
            "COUNT",
            "CASE WHEN {t}.visit_type = 'telehealth' THEN 1 ELSE NULL END",
        ),
        SIMPLE(
            "avg_appointment_duration",
            "Average appointment duration in minutes.",
            "appointments",
            "AVG",
            "{t}.duration_minutes",
        ),
        SIMPLE("total_billed_amount", "Sum of billed claim amounts.", "billing_claims", "SUM", "{t}.billed_amount"),
        SIMPLE("total_allowed_amount", "Sum of allowed claim amounts.", "billing_claims", "SUM", "{t}.allowed_amount"),
        SIMPLE("total_paid_amount", "Sum of paid claim amounts.", "billing_claims", "SUM", "{t}.paid_amount"),
        COMBO(
            "net_collected_amount",
            "Billed claim value minus paid claim value.",
            "net",
            [
                COMP("billed", "billing_claims", "SUM", "{t}.billed_amount"),
                COMP("paid", "billing_claims", "SUM", "{t}.paid_amount"),
            ],
            "{billed} - {paid}",
        ),
        COMBO(
            "collection_rate",
            "Paid claim value divided by billed claim value.",
            "ratio",
            [
                COMP("paid", "billing_claims", "SUM", "{t}.paid_amount"),
                COMP("billed", "billing_claims", "SUM", "{t}.billed_amount"),
            ],
            "(1.0 * {paid}) / NULLIF({billed}, 0)",
        ),
        SIMPLE(
            "active_patient_count",
            "Distinct patients with active flag.",
            "patients",
            "COUNT_DISTINCT",
            "CASE WHEN {t}.active_flag = 1 THEN {t}.id ELSE NULL END",
        ),
        SIMPLE(
            "registered_patient_count",
            "Distinct patients on record.",
            "patients",
            "COUNT_DISTINCT",
            "{t}.id",
        ),
        SIMPLE(
            "active_provider_count",
            "Distinct providers with active employment status.",
            "providers",
            "COUNT_DISTINCT",
            "CASE WHEN {t}.employment_status = 'active' THEN {t}.id ELSE NULL END",
        ),
        SIMPLE(
            "registered_provider_count",
            "Distinct providers on record.",
            "providers",
            "COUNT_DISTINCT",
            "{t}.id",
        ),
        SIMPLE(
            "total_prescription_cost",
            "Sum of prescription quantity times unit price.",
            "prescriptions",
            "SUM",
            "{t}.quantity * {t}.unit_price",
        ),
    ]
    return _make_layer("healthcare_appointments", tables, fks, dims, metrics)


# ---------------------------------------------------------------------------
# TEST schema 7: University Enrollments
# ---------------------------------------------------------------------------


def _university_enrollments() -> SemanticLayer:
    terms = ("Fall2022", "Spring2023", "Fall2023", "Spring2024", "Fall2024")
    tables = [
        T(
            "campuses",
            C("id", "int", pk=True),
            C("campus_name", "str", enum=("Main Campus", "North Campus", "South Campus", "Online Campus")),
            C("city", "str", enum=("Boston", "Austin", "Seattle", "Denver")),
            C("established_year", "int"),
            C("student_capacity", "int"),
        ),
        T(
            "programs",
            C("id", "int", pk=True),
            C("campus_id", "int"),
            C("program_name", "str", enum=("Computer Science", "Business", "Nursing", "Mechanical Engineering", "Psychology")),
            C("degree_level", "str", enum=("bachelor", "master", "doctorate", "certificate")),
            C("tuition_per_credit", "float"),
            C("credits_required", "int"),
            C("launch_date", "date"),
        ),
        T(
            "students",
            C("id", "int", pk=True),
            C("student_name", "str"),
            C("home_state", "str", enum=("Texas", "California", "Washington", "New York", "Florida", "Colorado")),
            C("enrollment_year", "int"),
            C("birth_date", "date"),
            C("status", "str", enum=("active", "graduated", "withdrawn", "leave")),
            C("financial_aid_flag", "bool"),
        ),
        T(
            "courses",
            C("id", "int", pk=True),
            C("program_id", "int"),
            C("course_name", "str"),
            C("credits", "int"),
            C("level", "str", enum=("100", "200", "300", "400", "500")),
            C("delivery_mode", "str", enum=("in_person", "hybrid", "online")),
            C("capacity", "int"),
        ),
        T(
            "enrollments",
            C("id", "int", pk=True),
            C("student_id", "int"),
            C("course_id", "int"),
            C("term", "str", enum=terms),
            C("enrolled_date", "date"),
            C("grade", "str", enum=("A", "B", "C", "D", "F", "W", "IP")),
            C("tuition_charged", "float"),
            C("tuition_discount", "float"),
            C("completed_flag", "bool"),
        ),
        T(
            "scholarships",
            C("id", "int", pk=True),
            C("student_id", "int"),
            C("award_year", "int"),
            C("award_amount", "float"),
            C("scholarship_type", "str", enum=("merit", "need", "athletic", "research")),
            C("renewal_status", "str", enum=("renewed", "pending", "revoked")),
        ),
    ]
    fks = [
        FK("programs", "campus_id", "campuses", "id"),
        FK("courses", "program_id", "programs", "id"),
        FK("enrollments", "student_id", "students", "id"),
        FK("enrollments", "course_id", "courses", "id"),
        FK("scholarships", "student_id", "students", "id"),
    ]
    dims = [
        DIM("campus_name", "campuses", "campus_name", "Campus name."),
        DIM("campus_city", "campuses", "city", "Campus city."),
        DIM("established_year", "campuses", "established_year", "Year campus was established."),
        DIM("student_capacity", "campuses", "student_capacity", "Campus student capacity."),
        DIM("program_name", "programs", "program_name", "Academic program name."),
        DIM("degree_level", "programs", "degree_level", "Degree level of program."),
        DIM("tuition_per_credit", "programs", "tuition_per_credit", "Program tuition per credit."),
        DIM("credits_required", "programs", "credits_required", "Credits required for program."),
        DIM("program_launch_date", "programs", "launch_date", "Program launch date."),
        DIM("home_state", "students", "home_state", "Student home state."),
        DIM("enrollment_year", "students", "enrollment_year", "Student enrollment year."),
        DIM("student_birth_date", "students", "birth_date", "Student birth date."),
        DIM("student_status", "students", "status", "Student status."),
        DIM("financial_aid_flag", "students", "financial_aid_flag", "Whether student receives financial aid."),
        DIM("course_name", "courses", "course_name", "Course name."),
        DIM("course_credits", "courses", "credits", "Course credit count."),
        DIM("course_level", "courses", "level", "Course level code."),
        DIM("delivery_mode", "courses", "delivery_mode", "Course delivery mode."),
        DIM("course_capacity", "courses", "capacity", "Course seat capacity."),
        DIM("term", "enrollments", "term", "Enrollment term."),
        DIM("enrolled_date", "enrollments", "enrolled_date", "Date student enrolled in course."),
        DIM("grade", "enrollments", "grade", "Final course grade."),
        DIM("charged_tuition_value", "enrollments", "tuition_charged", "Tuition charged for enrollment."),
        DIM("completed_flag", "enrollments", "completed_flag", "Whether enrollment was completed."),
        DIM("award_year", "scholarships", "award_year", "Scholarship award year."),
        DIM("award_value", "scholarships", "award_amount", "Scholarship award amount."),
        DIM("scholarship_type", "scholarships", "scholarship_type", "Scholarship type."),
        DIM("renewal_status", "scholarships", "renewal_status", "Scholarship renewal status."),
    ]
    metrics = [
        SIMPLE("total_enrollments", "Count of enrollment rows.", "enrollments", "COUNT", "1"),
        SIMPLE(
            "completed_enrollments",
            "Count of completed enrollment rows.",
            "enrollments",
            "COUNT",
            "CASE WHEN {t}.completed_flag = 1 THEN 1 ELSE NULL END",
        ),
        SIMPLE(
            "withdrawn_enrollments",
            "Count of enrollments with grade W.",
            "enrollments",
            "COUNT",
            "CASE WHEN {t}.grade = 'W' THEN 1 ELSE NULL END",
        ),
        COMBO(
            "completion_rate",
            "Completed enrollments divided by all enrollments.",
            "ratio",
            [
                COMP(
                    "completed",
                    "enrollments",
                    "COUNT",
                    "CASE WHEN {t}.completed_flag = 1 THEN 1 ELSE NULL END",
                ),
                COMP("total", "enrollments", "COUNT", "1"),
            ],
            "(1.0 * {completed}) / NULLIF({total}, 0)",
        ),
        SIMPLE(
            "gross_tuition_revenue",
            "Sum of tuition charged on enrollments.",
            "enrollments",
            "SUM",
            "{t}.tuition_charged",
        ),
        COMBO(
            "net_tuition_revenue",
            "Tuition charged minus tuition discount on enrollments.",
            "net",
            [
                COMP("charged", "enrollments", "SUM", "{t}.tuition_charged"),
                COMP("discount", "enrollments", "SUM", "{t}.tuition_discount"),
            ],
            "{charged} - {discount}",
        ),
        SIMPLE("total_scholarship_amount", "Sum of all scholarship award amounts.", "scholarships", "SUM", "{t}.award_amount"),
        SIMPLE(
            "renewed_scholarship_amount",
            "Sum of award amounts with renewed status.",
            "scholarships",
            "SUM",
            "CASE WHEN {t}.renewal_status = 'renewed' THEN {t}.award_amount ELSE 0 END",
        ),
        SIMPLE(
            "need_based_scholarship_amount",
            "Sum of award amounts with need scholarship type.",
            "scholarships",
            "SUM",
            "CASE WHEN {t}.scholarship_type = 'need' THEN {t}.award_amount ELSE 0 END",
        ),
        SIMPLE(
            "active_student_count",
            "Distinct students with active status.",
            "students",
            "COUNT_DISTINCT",
            "CASE WHEN {t}.status = 'active' THEN {t}.id ELSE NULL END",
        ),
        SIMPLE(
            "registered_student_count",
            "Distinct students on record.",
            "students",
            "COUNT_DISTINCT",
            "{t}.id",
        ),
        SIMPLE("avg_tuition_per_credit", "Average program tuition per credit.", "programs", "AVG", "{t}.tuition_per_credit"),
        SIMPLE(
            "online_course_count",
            "Distinct courses delivered online.",
            "courses",
            "COUNT_DISTINCT",
            "CASE WHEN {t}.delivery_mode = 'online' THEN {t}.id ELSE NULL END",
        ),
        SIMPLE(
            "total_course_capacity",
            "Sum of course seat capacities.",
            "courses",
            "SUM",
            "{t}.capacity",
        ),
    ]
    return _make_layer("university_enrollments", tables, fks, dims, metrics)


# ---------------------------------------------------------------------------
# TEST schema 8: Support Tickets / SLAs
# ---------------------------------------------------------------------------


def _support_tickets() -> SemanticLayer:
    tables = [
        T(
            "clients",
            C("id", "int", pk=True),
            C("company_name", "str"),
            C("industry", "str", enum=("retail", "finance", "healthcare", "education", "technology")),
            C("country", "str", enum=("US", "Germany", "Japan", "France", "Canada")),
            C("plan", "str", enum=("standard", "premium", "enterprise")),
            C("created_date", "date"),
            C("active_flag", "bool"),
        ),
        T(
            "agents",
            C("id", "int", pk=True),
            C("agent_name", "str"),
            C("team", "str", enum=("tier1", "tier2", "billing", "technical", "escalations")),
            C("location", "str", enum=("Austin", "Berlin", "Tokyo", "Toronto")),
            C("hire_date", "date"),
            C("active_flag", "bool"),
        ),
        T(
            "support_cases",
            C("id", "int", pk=True),
            C("customer_id", "int"),
            C("assigned_agent_id", "int"),
            C("created_at", "date"),
            C("first_response_date", "date"),
            C("resolved_date", "date"),
            C("priority", "str", enum=("low", "medium", "high", "urgent")),
            C("status", "str", enum=("open", "pending", "resolved", "closed", "reopened")),
            C("channel", "str", enum=("email", "chat", "phone", "portal")),
            C("category", "str", enum=("bug", "billing", "how_to", "outage", "feature_request")),
            C("satisfaction_score", "int"),
        ),
        T(
            "ticket_messages",
            C("id", "int", pk=True),
            C("ticket_id", "int"),
            C("message_date", "date"),
            C("direction", "str", enum=("customer", "agent")),
            C("response_minutes", "int"),
            C("char_count", "int"),
        ),
        T(
            "sla_events",
            C("id", "int", pk=True),
            C("ticket_id", "int"),
            C("event_date", "date"),
            C("sla_type", "str", enum=("first_response", "resolution", "update")),
            C("target_minutes", "int"),
            C("elapsed_minutes", "int"),
            C("breached_flag", "bool"),
        ),
        T(
            "time_entries",
            C("id", "int", pk=True),
            C("ticket_id", "int"),
            C("agent_id", "int"),
            C("work_date", "date"),
            C("logged_minutes", "int"),
            C("billable_flag", "bool"),
            C("hourly_rate", "float"),
        ),
    ]
    fks = [
        FK("support_cases", "customer_id", "clients", "id"),
        FK("support_cases", "assigned_agent_id", "agents", "id"),
        FK("ticket_messages", "ticket_id", "support_cases", "id"),
        FK("sla_events", "ticket_id", "support_cases", "id"),
        FK("time_entries", "ticket_id", "support_cases", "id"),
        FK("time_entries", "agent_id", "agents", "id"),
    ]
    dims = [
        DIM("client_company", "clients", "company_name", "Customer company name."),
        DIM("client_industry", "clients", "industry", "Customer industry."),
        DIM("client_country", "clients", "country", "Customer country."),
        DIM("client_plan", "clients", "plan", "Customer support plan."),
        DIM("client_created_date", "clients", "created_date", "Customer record creation date."),
        DIM("client_active_flag", "clients", "active_flag", "Whether customer is active."),
        DIM("agent_name", "agents", "agent_name", "Support agent name."),
        DIM("agent_team", "agents", "team", "Support team."),
        DIM("agent_location", "agents", "location", "Agent office location."),
        DIM("agent_hire_date", "agents", "hire_date", "Agent hire date."),
        DIM("agent_active_flag", "agents", "active_flag", "Whether agent is active."),
        DIM("ticket_created_date", "support_cases", "created_at", "Ticket creation date."),
        DIM("first_response_date", "support_cases", "first_response_date", "Ticket first response date."),
        DIM("resolved_date", "support_cases", "resolved_date", "Ticket resolution date."),
        DIM("priority", "support_cases", "priority", "Ticket priority."),
        DIM("case_status", "support_cases", "status", "Ticket status."),
        DIM("case_channel", "support_cases", "channel", "Ticket intake channel."),
        DIM("ticket_category", "support_cases", "category", "Ticket category."),
        DIM("satisfaction_score", "support_cases", "satisfaction_score", "Customer satisfaction score."),
        DIM("message_date", "ticket_messages", "message_date", "Message date."),
        DIM("message_direction", "ticket_messages", "direction", "Message direction."),
        DIM("response_minutes", "ticket_messages", "response_minutes", "Response time in minutes."),
        DIM("sla_type", "sla_events", "sla_type", "SLA event type."),
        DIM("target_minutes", "sla_events", "target_minutes", "SLA target in minutes."),
        DIM("elapsed_minutes", "sla_events", "elapsed_minutes", "SLA elapsed time in minutes."),
        DIM("breached_flag", "sla_events", "breached_flag", "Whether SLA was breached."),
        DIM("work_date", "time_entries", "work_date", "Time entry date."),
        DIM("logged_minutes", "time_entries", "logged_minutes", "Minutes logged on ticket."),
        DIM("billable_flag", "time_entries", "billable_flag", "Whether time entry is billable."),
        DIM("hourly_rate", "time_entries", "hourly_rate", "Hourly rate on time entry."),
    ]
    metrics = [
        SIMPLE("ticket_count", "Count of tickets.", "support_cases", "COUNT", "1"),
        SIMPLE(
            "resolved_ticket_count",
            "Count of tickets with resolved or closed status.",
            "support_cases",
            "COUNT",
            "CASE WHEN {t}.status IN ('resolved','closed') THEN 1 ELSE NULL END",
        ),
        SIMPLE(
            "reopened_ticket_count",
            "Count of reopened tickets.",
            "support_cases",
            "COUNT",
            "CASE WHEN {t}.status = 'reopened' THEN 1 ELSE NULL END",
        ),
        SIMPLE("avg_satisfaction", "Average ticket satisfaction score.", "support_cases", "AVG", "{t}.satisfaction_score"),
        SIMPLE("avg_response_minutes", "Average message response time in minutes.", "ticket_messages", "AVG", "{t}.response_minutes"),
        SIMPLE("sla_breach_count", "Count of breached SLA events.", "sla_events", "COUNT",
               "CASE WHEN {t}.breached_flag = 1 THEN 1 ELSE NULL END"),
        COMBO(
            "sla_breach_rate",
            "Breached SLA events divided by all SLA events.",
            "ratio",
            [
                COMP(
                    "breached",
                    "sla_events",
                    "COUNT",
                    "CASE WHEN {t}.breached_flag = 1 THEN 1 ELSE NULL END",
                ),
                COMP("total", "sla_events", "COUNT", "1"),
            ],
            "(1.0 * {breached}) / NULLIF({total}, 0)",
        ),
        SIMPLE(
            "avg_first_response_minutes",
            "Average elapsed minutes for first_response SLA events.",
            "sla_events",
            "AVG",
            "CASE WHEN {t}.sla_type = 'first_response' THEN {t}.elapsed_minutes ELSE NULL END",
        ),
        SIMPLE("total_logged_minutes", "Sum of logged minutes.", "time_entries", "SUM", "{t}.logged_minutes"),
        SIMPLE(
            "billable_minutes",
            "Sum of logged minutes on billable time entries.",
            "time_entries",
            "SUM",
            "CASE WHEN {t}.billable_flag = 1 THEN {t}.logged_minutes ELSE 0 END",
        ),
        COMBO(
            "unbilled_labor_cost",
            "Labor cost minus billable labor value.",
            "net",
            [
                COMP("labor", "time_entries", "SUM", "{t}.logged_minutes / 60.0 * {t}.hourly_rate"),
                COMP(
                    "billable",
                    "time_entries",
                    "SUM",
                    "CASE WHEN {t}.billable_flag = 1 THEN {t}.logged_minutes / 60.0 * {t}.hourly_rate ELSE 0 END",
                ),
            ],
            "{labor} - {billable}",
        ),
        SIMPLE(
            "active_client_count",
            "Distinct customers with active flag.",
            "clients",
            "COUNT_DISTINCT",
            "CASE WHEN {t}.active_flag = 1 THEN {t}.id ELSE NULL END",
        ),
        SIMPLE("registered_client_count", "Distinct customers on record.", "clients", "COUNT_DISTINCT", "{t}.id"),
        SIMPLE(
            "active_agent_count",
            "Distinct agents with active flag.",
            "agents",
            "COUNT_DISTINCT",
            "CASE WHEN {t}.active_flag = 1 THEN {t}.id ELSE NULL END",
        ),
    ]
    return _make_layer("support_tickets", tables, fks, dims, metrics)


DEV_SCHEMA_NAMES: Tuple[str, ...] = ("saas_billing", "ecommerce_orders", "sports_league")
TEST_SCHEMA_NAMES: Tuple[str, ...] = (
    "projects_hr",
    "logistics_cargo",
    "healthcare_appointments",
    "university_enrollments",
    "support_tickets",
)

_SCHEMA_BUILDERS = {
    "saas_billing": _saas_billing,
    "ecommerce_orders": _ecommerce_orders,
    "sports_league": _sports_league,
    "projects_hr": _projects_hr,
    "logistics_cargo": _logistics_cargo,
    "healthcare_appointments": _healthcare_appointments,
    "university_enrollments": _university_enrollments,
    "support_tickets": _support_tickets,
}


def all_schemas() -> Dict[str, SemanticLayer]:
    return {name: _SCHEMA_BUILDERS[name]() for name in (*DEV_SCHEMA_NAMES, *TEST_SCHEMA_NAMES)}


# Explicit confusable distractor pairs per schema.  Used by the hidden-DB
# mutation distinguishability audit and reported in the benchmark audit.
DISTRACTOR_PAIRS: Dict[str, List[Tuple[str, str]]] = {
    "saas_billing": [
        ("gross_revenue", "net_revenue"),
        ("refund_amount", "gross_refund_amount"),
        ("invoice_issue_date", "invoice_due_date"),
        ("invoice_issue_date", "invoice_paid_date"),
        ("active_account_count", "registered_account_count"),
        ("mrr", "invoice_gross_amount"),
    ],
    "ecommerce_orders": [
        ("gross_sales", "net_sales"),
        ("refunded_return_amount", "requested_return_amount"),
        ("order_date", "shipped_date"),
        ("order_date", "delivered_date"),
        ("active_product_count", "registered_product_count"),
        ("purchasing_customer_count", "registered_customer_count"),
        ("list_price", "cost_price"),
    ],
    "sports_league": [
        ("gross_ticket_revenue", "net_ticket_revenue"),
        ("sponsorship_value", "gold_sponsor_value"),
        ("game_date", "ticket_sale_date"),
        ("active_player_count", "registered_player_count"),
        ("home_team_name", "away_team_name"),
        ("home_score", "away_score"),
    ],
    "projects_hr": [
        ("department_budget_total", "total_project_budget"),
        ("active_employee_count", "terminated_employee_count"),
        ("active_employee_count", "total_employee_count"),
        ("project_start_date", "project_end_date"),
        ("hire_date", "termination_date"),
        ("approved_expense_total", "submitted_expense_total"),
        ("project_budget_value", "project_actual_cost"),
        ("active_project_count", "total_project_count"),
    ],
    "logistics_cargo": [
        ("total_cargo_value", "net_cargo_value"),
        ("total_claims_amount", "approved_claims_amount"),
        ("insured_cargo_value", "total_cargo_value"),
        ("departure_date", "arrival_date"),
        ("completed_voyage_count", "delayed_voyage_count"),
        ("active_vessel_count", "registered_vessel_count"),
        ("safety_incident_count", "critical_incident_count"),
    ],
    "healthcare_appointments": [
        ("total_billed_amount", "total_allowed_amount"),
        ("net_collected_amount", "total_billed_amount"),
        ("appointment_date", "scheduled_date"),
        ("claim_submitted_date", "claim_paid_date"),
        ("completed_appointments", "canceled_appointments"),
        ("active_patient_count", "registered_patient_count"),
        ("active_provider_count", "registered_provider_count"),
    ],
    "university_enrollments": [
        ("gross_tuition_revenue", "net_tuition_revenue"),
        ("total_scholarship_amount", "renewed_scholarship_amount"),
        ("renewed_scholarship_amount", "need_based_scholarship_amount"),
        ("enrollment_year", "award_year"),
        ("active_student_count", "registered_student_count"),
        ("completed_enrollments", "withdrawn_enrollments"),
        ("campus_city", "campus_name"),
    ],
    "support_tickets": [
        ("resolved_ticket_count", "reopened_ticket_count"),
        ("reopened_ticket_count", "ticket_count"),
        ("ticket_created_date", "first_response_date"),
        ("ticket_created_date", "resolved_date"),
        ("total_logged_minutes", "billable_minutes"),
        ("active_client_count", "registered_client_count"),
    ],
}


# ---------------------------------------------------------------------------
# Deterministic primary / hidden DB builders
# ---------------------------------------------------------------------------

# Explicit ranges for numeric values (some thresholds in questions rely on
# these ranges; primary and hidden use different seeds and row counts).
DATA_RANGES: Dict[Tuple[str, str, str], Tuple[float, float]] = {
    ("saas_billing", "invoices", "gross_amount"): (250000, 950000),
    ("saas_billing", "invoices", "discount_amount"): (1000, 60000),
    ("saas_billing", "invoices", "tax_amount"): (1000, 80000),
    ("saas_billing", "subscriptions", "mrr"): (1000, 50000),
    ("saas_billing", "accounts", "seats"): (10, 5000),
    ("saas_billing", "refunds", "refund_amount"): (1000, 50000),
    ("saas_billing", "usage_events", "active_users"): (5, 300),
    ("saas_billing", "usage_events", "api_calls"): (100, 5000),
    ("saas_billing", "usage_events", "storage_gb"): (10, 500),
    ("ecommerce_orders", "orders", "order_total"): (200000, 900000),
    ("ecommerce_orders", "orders", "shipping_fee"): (5, 150),
    ("ecommerce_orders", "orders", "discount_value"): (1000, 50000),
    ("ecommerce_orders", "order_items", "quantity"): (1, 40),
    ("ecommerce_orders", "order_items", "unit_price"): (10, 500),
    ("ecommerce_orders", "order_items", "item_discount"): (1, 100),
    ("ecommerce_orders", "products", "list_price"): (10, 500),
    ("ecommerce_orders", "products", "cost_price"): (5, 300),
    ("ecommerce_orders", "returns", "return_amount"): (20, 5000),
    ("ecommerce_orders", "customers", "lifetime_orders"): (1, 120),
    ("sports_league", "players", "salary"): (200000, 900000),
    ("sports_league", "teams", "founded_year"): (1950, 2020),
    ("sports_league", "teams", "stadium_capacity"): (5000, 80000),
    ("sports_league", "games", "season_year"): (2020, 2024),
    ("sports_league", "games", "home_score"): (60, 130),
    ("sports_league", "games", "away_score"): (50, 120),
    ("sports_league", "player_game_stats", "points"): (0, 40),
    ("sports_league", "player_game_stats", "rebounds"): (0, 20),
    ("sports_league", "player_game_stats", "assists"): (0, 15),
    ("sports_league", "player_game_stats", "minutes_played"): (5, 40),
    ("sports_league", "tickets", "price"): (20, 400),
    ("sports_league", "tickets", "quantity"): (1, 20),
    ("sports_league", "sponsorships", "annual_value"): (10000, 500000),
    ("projects_hr", "locations", "headcount_capacity"): (50, 500),
    ("projects_hr", "locations", "cost_index"): (0.5, 2.5),
    ("projects_hr", "departments", "budget"): (100000, 900000),
    ("projects_hr", "departments", "headcount_target"): (5, 100),
    ("projects_hr", "employees", "salary"): (50000, 300000),
    ("projects_hr", "projects", "budget"): (200000, 900000),
    ("projects_hr", "projects", "actual_cost"): (100000, 800000),
    ("projects_hr", "assignments", "hours_logged"): (10, 200),
    ("projects_hr", "assignments", "billable_hours"): (0, 180),
    ("projects_hr", "expenses", "expense_amount"): (100, 20000),
    ("logistics_cargo", "vessels", "built_year"): (1995, 2022),
    ("logistics_cargo", "vessels", "capacity_teu"): (500, 20000),
    ("logistics_cargo", "ports", "port_charge"): (100, 5000),
    ("logistics_cargo", "voyages", "cargo_tonnage"): (100, 20000),
    ("logistics_cargo", "voyages", "distance_nm"): (100, 10000),
    ("logistics_cargo", "cargo_items", "declared_value"): (100000, 900000),
    ("logistics_cargo", "cargo_items", "weight_tons"): (1, 200),
    ("logistics_cargo", "safety_incidents", "downtime_hours"): (1, 200),
    ("logistics_cargo", "claims", "claim_amount"): (1000, 200000),
    ("healthcare_appointments", "clinics", "room_count"): (3, 30),
    ("healthcare_appointments", "providers", "hourly_rate"): (50, 300),
    ("healthcare_appointments", "appointments", "duration_minutes"): (10, 120),
    ("healthcare_appointments", "appointments", "copay_amount"): (10, 200),
    ("healthcare_appointments", "billing_claims", "billed_amount"): (1000, 100000),
    ("healthcare_appointments", "billing_claims", "allowed_amount"): (800, 95000),
    ("healthcare_appointments", "billing_claims", "paid_amount"): (500, 45000),
    ("healthcare_appointments", "prescriptions", "quantity"): (1, 90),
    ("healthcare_appointments", "prescriptions", "unit_price"): (5, 200),
    ("healthcare_appointments", "prescriptions", "refill_count"): (0, 10),
    ("university_enrollments", "campuses", "established_year"): (1850, 2015),
    ("university_enrollments", "campuses", "student_capacity"): (1000, 50000),
    ("university_enrollments", "programs", "tuition_per_credit"): (100, 1500),
    ("university_enrollments", "programs", "credits_required"): (24, 120),
    ("university_enrollments", "students", "enrollment_year"): (2018, 2024),
    ("university_enrollments", "courses", "credits"): (1, 5),
    ("university_enrollments", "courses", "capacity"): (5, 30),
    ("university_enrollments", "enrollments", "tuition_charged"): (1000, 50000),
    ("university_enrollments", "enrollments", "tuition_discount"): (100, 10000),
    ("university_enrollments", "scholarships", "award_year"): (2019, 2024),
    ("university_enrollments", "scholarships", "award_amount"): (500, 30000),
    ("support_tickets", "support_cases", "satisfaction_score"): (1, 5),
    ("support_tickets", "ticket_messages", "response_minutes"): (1, 600),
    ("support_tickets", "ticket_messages", "char_count"): (20, 2000),
    ("support_tickets", "sla_events", "target_minutes"): (60, 1440),
    ("support_tickets", "sla_events", "elapsed_minutes"): (1, 1500),
    ("support_tickets", "time_entries", "logged_minutes"): (1, 300),
    ("support_tickets", "time_entries", "hourly_rate"): (20, 200),
}


def _numeric_range(layer_name: str, table: str, column: str) -> Tuple[float, float]:
    key = (layer_name, table, column)
    if key in DATA_RANGES:
        return DATA_RANGES[key]
    cl = column.lower()
    if "year" in cl:
        return (2018, 2024)
    if any(
        tok in cl
        for tok in (
            "amount",
            "amount",
            "revenue",
            "cost",
            "budget",
            "salary",
            "price",
            "value",
            "fee",
            "charge",
            "tonnage",
            "weight",
            "mrr",
        )
    ):
        return (100, 50000)
    if any(tok in cl for tok in ("minutes", "hours", "count", "quantity", "seats", "capacity")):
        return (1, 100)
    return (1, 200)


def _topo_tables(layer: SemanticLayer) -> List[Table]:
    tables = list(layer.tables.values())
    deps: Dict[str, set] = {t.name: set() for t in tables}
    for fk in layer.foreign_keys:
        # referenced table must precede referencing table
        deps[fk.left_table].add(fk.right_table)
    ordered: List[Table] = []
    placed: set = set()
    remaining = [t.name for t in tables]
    while remaining:
        ready = [n for n in remaining if deps[n] <= placed]
        if not ready:
            raise ValueError(f"cyclic FK graph in schema {layer.name}")
        name = ready[0]
        remaining.remove(name)
        placed.add(name)
        ordered.append(layer.tables[name])
    return ordered


def build_schema_db(layer: SemanticLayer, db_path: str | Path, *, variant: str = "primary") -> Dict[str, Any]:
    """Populate a deterministic SQLite database for ``layer``.

    ``variant`` is ``primary`` or ``hidden``; the hidden DB uses a different
    seed and different row counts to detect brittle ties/hardcoding.
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(str(path))
    cur = conn.cursor()
    cur.execute("PRAGMA foreign_keys = OFF")
    for table in layer.tables.values():
        col_defs = []
        for col in table.columns:
            sql_type = {
                "int": "INTEGER",
                "float": "REAL",
                "str": "TEXT",
                "date": "TEXT",
                "bool": "INTEGER",
            }[col.type]
            suffix = " PRIMARY KEY" if col.primary_key else ""
            col_defs.append(f"{col.name} {sql_type}{suffix}")
        cur.execute(f'CREATE TABLE "{table.name}" ({", ".join(col_defs)})')

    seed_base = 20261228 if variant == "primary" else 20270103
    counts: Dict[str, int] = {}
    ordered_tables = _topo_tables(layer)
    for table in ordered_tables:
        # deterministic per-table offset seed
        table_rng = random.Random(seed_base + sum(ord(c) for c in table.name) * 131)
        is_parent = not any(fk.left_table == table.name for fk in layer.foreign_keys)
        base_count = (14 if is_parent else 24) if variant == "primary" else (
            18 if is_parent else 32
        )
        # Add a small deterministic per-table variation.
        n_rows = base_count + (sum(ord(c) for c in table.name) % 3)
        counts[table.name] = n_rows

        # Precompute parent PK values.
        pk_values: Dict[str, List[int]] = {}
        for fk in layer.foreign_keys:
            if fk.left_table == table.name:
                parent = fk.right_table
                if parent not in pk_values:
                    parent_tbl = layer.tables[parent]
                    pk_col = parent_tbl.primary_key
                    # Parent rows were already inserted; read their ids.
                    cur.execute(f'SELECT "{pk_col}" FROM "{parent}"')
                    pk_values[parent] = [int(r[0]) for r in cur.fetchall()]

        # Enum assignment: ensure every enum value appears at least once, then
        # draw the remaining rows from a non-uniform random distribution so
        # counts across enum values are realistically unequal.
        enum_cycles: Dict[str, List[str]] = {}
        for col in table.columns:
            if col.enum_values and not col.primary_key:
                vals = list(col.enum_values)
                table_rng.shuffle(vals)
                cyc: List[str] = []
                if len(vals) >= n_rows:
                    cyc = list(vals[:n_rows])
                else:
                    cyc = list(vals)
                    while len(cyc) < n_rows:
                        cyc.append(table_rng.choice(vals))
                table_rng.shuffle(cyc)
                enum_cycles[col.name] = cyc

        # Date assignment: cover every calendar quarter of 2020-2023 at least
        # once when the table has enough rows (robust Q4-2021/year-slice tests).
        date_cycles: Dict[str, List[str]] = {}
        quarters = [(y, q) for y in range(2020, 2024) for q in range(1, 5)]
        for col in table.columns:
            if col.type == "date" and not col.primary_key:
                vals_dates: List[str] = []
                for i in range(n_rows):
                    y, q = quarters[i % len(quarters)]
                    month = 3 * (q - 1) + 1 + table_rng.randrange(3)
                    day = 1 + table_rng.randrange(28)
                    vals_dates.append(_dt.date(y, month, day).isoformat())
                table_rng.shuffle(vals_dates)
                date_cycles[col.name] = vals_dates

        rows: List[Tuple[Any, ...]] = []
        for i in range(1, n_rows + 1):
            row: List[Any] = []
            row_by_name: Dict[str, Any] = {}
            for col in table.columns:
                if col.primary_key:
                    val: Any = i
                elif any(fk.left_table == table.name and fk.left_column == col.name for fk in layer.foreign_keys):
                    fk = next(
                        fk
                        for fk in layer.foreign_keys
                        if fk.left_table == table.name and fk.left_column == col.name
                    )
                    parent_ids = pk_values[fk.right_table]
                    val = table_rng.choice(parent_ids)
                    # special realism constraints
                    if table.name == "games" and col.name == "home_team_id":
                        # home_team will be chosen below; keep pk aligned-ish
                        pass
                elif col.name in enum_cycles:
                    val = enum_cycles[col.name][i - 1]
                    if table.name == "games" and col.name == "away_team":
                        home_choice = row_by_name.get("home_team")
                        if home_choice == val and col.enum_values:
                            idx = col.enum_values.index(val)
                            val = col.enum_values[(idx + 1) % len(col.enum_values)]
                elif col.type == "date":
                    val = date_cycles[col.name][i - 1]
                elif col.type == "bool":
                    val = 1 if table_rng.random() < 0.6 else 0
                elif col.type == "str":
                    nm = col.name.lower()
                    if "email" in nm:
                        val = f"{table.name}_{i}@example.test"
                    elif "code" in nm:
                        val = f"{table.name[:2].upper()}-{i:03d}"
                    elif "name" in nm:
                        val = f"{table.name.replace('_', ' ').title()} {i:02d}"
                    else:
                        val = f"{col.name}_{i:02d}"
                elif col.type in ("int", "float"):
                    lo, hi = _numeric_range(layer.name, table.name, col.name)
                    if col.type == "int":
                        val = int(round(table_rng.uniform(lo, hi)))
                    else:
                        val = round(table_rng.uniform(lo, hi), 4)
                else:
                    raise ValueError(f"unsupported type {col.type}")
                row.append(val)
                row_by_name[col.name] = val
            rows.append(tuple(row))

        placeholders = ",".join("?" for _ in table.columns)
        cur.executemany(
            f'INSERT INTO "{table.name}" VALUES ({placeholders})', rows
        )

    conn.commit()
    conn.close()
    return {
        "schema": layer.name,
        "variant": variant,
        "path": str(path),
        "row_counts": counts,
    }


__all__ = [
    "DEV_SCHEMA_NAMES",
    "TEST_SCHEMA_NAMES",
    "DISTRACTOR_PAIRS",
    "DATA_RANGES",
    "all_schemas",
    "build_schema_db",
    "SemanticLayer",
]
