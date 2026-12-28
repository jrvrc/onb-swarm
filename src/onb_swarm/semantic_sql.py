"""Typed Semantic-BI query IR, deterministic SQL compiler and guard oracle.

This module implements a small, enterprise-style semantic/metric layer on top
of SQLite:

    NL question -> typed QueryIR JSON -> deterministic SQL compiler -> SQLite

It is intentionally *not* unconstrained text-to-SQL.  The schema author defines
general, reusable metrics, dimensions, typed columns and declared foreign-key
join edges.  The model emits only the closed-world QueryIR object; the compiler
resolves joins, emits safe SQL (identifier/literal quoting), enforces type and
operator rules, and can therefore guarantee the absence of Cartesian products
and arbitrary SQL injection through model outputs.

The module also provides a deterministic :class:`SemanticGuardOracle` with the
same monotonic rank semantics used by the other ONB oracles (0.00 / 0.25 /
0.60 / 1.00), plus grounding/intent lints and concise blame IDs.

Only the Python standard library is used.  ``UNION ALL`` metrics and composite
ratio/net metrics are supported; unsupported expressivity (window functions,
correlated subqueries, arbitrary ad-hoc expressions) is intentionally rejected
with a semantic validation error.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Constants / small helpers
# ---------------------------------------------------------------------------

VALID_COLUMN_TYPES: Tuple[str, ...] = ("str", "int", "float", "date", "bool")
VALID_AGGS: Tuple[str, ...] = (
    "SUM",
    "AVG",
    "COUNT",
    "COUNT_DISTINCT",
    "MIN",
    "MAX",
)
TOP_LEVEL_IR_KEYS: Tuple[str, ...] = (
    "metrics",
    "dimensions",
    "filters",
    "order_by",
    "limit",
    "having",
)
TOP_LEVEL_IR_KEY_SET = frozenset(TOP_LEVEL_IR_KEYS)
FILTER_OPS: Tuple[str, ...] = (
    "=",
    "!=",
    "<",
    "<=",
    ">",
    ">=",
    "IN",
    "LIKE",
    "BETWEEN",
)
HAVING_OPS: Tuple[str, ...] = ("=", "!=", "<", "<=", ">", ">=", "BETWEEN")
COMPARISON_OPS: Tuple[str, ...] = ("<", "<=", ">", ">=")
RANK_VALUES: Tuple[float, ...] = (0.0, 0.25, 0.60, 1.00)

EXPRESSIVITY_LIMITS: Tuple[str, ...] = (
    "No window functions (e.g. ROW_NUMBER, LAG, running totals, percentiles).",
    "No correlated or scalar subqueries inside QueryIR filters/having.",
    "No arbitrary ad-hoc expressions, DISTINCT projections, or CASE expressions authored by the model.",
    "No UNION/INTERSECT/EXCEPT authored by the model; only pre-declared schema UNION ALL metrics are allowed.",
    "No HAVING on dimensions and no nested aggregate expressions.",
    "No joins beyond the declared FK graph (disconnected tables fail closed; no Cartesian products).",
    "No free-form SQL from the model; QueryIR is closed-world and rejects unknown keys/metrics/dimensions.",
    "No output/display formatting, aliases, or multi-statement queries.",
)

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def quote_ident(name: str) -> str:
    """Quote a schema identifier (identifiers are validated schema names)."""
    if not isinstance(name, str) or not _IDENT_RE.match(name):
        raise ValueError(f"invalid SQL identifier: {name!r}")
    return '"' + name.replace('"', '""') + '"'


def sql_literal(value: Any, type_name: str) -> str:
    """Render a literal for SQLite with strict type checks and escaping."""
    if type_name == "str":
        if not isinstance(value, str):
            raise TypeError(f"expected str literal, got {type(value).__name__}")
        if "\x00" in value:
            raise ValueError("NUL byte is not allowed in SQL string literals")
        return "'" + value.replace("'", "''") + "'"
    if type_name == "bool":
        if not isinstance(value, bool):
            raise TypeError(f"expected bool literal, got {type(value).__name__}")
        return "1" if value else "0"
    if type_name == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"expected int literal, got {type(value).__name__}")
        return str(int(value))
    if type_name == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"expected float literal, got {type(value).__name__}")
        val = float(value)
        if not math.isfinite(val):
            raise ValueError("float literal must be finite")
        return repr(val)
    if type_name == "date":
        if not isinstance(value, str) or not _DATE_RE.match(value):
            raise TypeError("date literal must be a YYYY-MM-DD string")
        try:
            _dt.date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"invalid ISO date literal: {value!r}") from exc
        return "'" + value + "'"
    raise ValueError(f"unknown column type: {type_name!r}")


def _value_matches_type(value: Any, type_name: str) -> bool:
    if type_name == "str":
        return isinstance(value, str)
    if type_name == "bool":
        return isinstance(value, bool)
    if type_name == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_name == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if type_name == "date":
        if not isinstance(value, str) or not _DATE_RE.match(value):
            return False
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return False
        return True
    return False


def _normalize_text(text: str) -> str:
    return " ".join(str(text or "").strip().casefold().split())


def _canonical_value(value: Any) -> Any:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        return round(value, 6)
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    return value


def canonical_rows(rows: Sequence[Sequence[Any]]) -> Tuple[Tuple[Any, ...], ...]:
    """Canonicalize result rows for EX comparison.

    Row order is compared only by callers that know the query has ORDER BY;
    this helper sorts rows into a multiset for unordered comparisons.
    """
    normalized = [
        tuple(_canonical_value(v) for v in row) for row in rows
    ]
    return tuple(sorted(normalized, key=lambda r: repr(r)))


def rows_equal(
    gold_rows: Sequence[Sequence[Any]],
    pred_rows: Sequence[Sequence[Any]],
    *,
    ordered: bool = False,
) -> bool:
    if len(gold_rows) != len(pred_rows):
        return False
    if any(len(a) != len(b) for a, b in zip(gold_rows, pred_rows)):
        return False
    if ordered:
        return [
            tuple(_canonical_value(v) for v in row) for row in gold_rows
        ] == [
            tuple(_canonical_value(v) for v in row) for row in pred_rows
        ]
    return canonical_rows(gold_rows) == canonical_rows(pred_rows)


# ---------------------------------------------------------------------------
# Schema / semantic layer dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    primary_key: bool = False
    enum_values: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not _IDENT_RE.match(self.name):
            raise ValueError(f"invalid column name: {self.name!r}")
        if self.type not in VALID_COLUMN_TYPES:
            raise ValueError(f"invalid column type for {self.name}: {self.type!r}")


@dataclass(frozen=True)
class Table:
    name: str
    columns: Tuple[Column, ...]

    def __post_init__(self) -> None:
        if not _IDENT_RE.match(self.name):
            raise ValueError(f"invalid table name: {self.name!r}")

    def column(self, name: str) -> Column:
        for col in self.columns:
            if col.name == name:
                return col
        raise KeyError(f"table {self.name!r} has no column {name!r}")

    @property
    def primary_key(self) -> str:
        pks = [c.name for c in self.columns if c.primary_key]
        if len(pks) != 1:
            raise ValueError(f"table {self.name!r} must have exactly one primary key")
        return pks[0]


@dataclass(frozen=True)
class ForeignKey:
    left_table: str
    left_column: str
    right_table: str
    right_column: str


@dataclass(frozen=True)
class Dimension:
    name: str
    table: str
    column: str
    type: str
    description: str
    enum_values: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not _IDENT_RE.match(self.name):
            raise ValueError(f"invalid dimension name: {self.name!r}")
        if self.type not in VALID_COLUMN_TYPES:
            raise ValueError(f"invalid dimension type: {self.type!r}")


@dataclass(frozen=True)
class MetricComponent:
    key: str
    table: str
    agg: str
    expr: str  # trusted schema template; ``{t}`` expands to quoted table name

    def __post_init__(self) -> None:
        if not _IDENT_RE.match(self.key):
            raise ValueError(f"invalid component key: {self.key!r}")
        if self.agg not in VALID_AGGS:
            raise ValueError(f"invalid aggregate: {self.agg!r}")


@dataclass(frozen=True)
class UnionBranch:
    table: str
    value_expr: str
    dimension_map: Tuple[Tuple[str, str], ...]

    def dim_map(self) -> Dict[str, str]:
        return dict(self.dimension_map)


@dataclass(frozen=True)
class Metric:
    name: str
    description: str
    family: str = "simple"  # simple | net | ratio | union_all
    components: Tuple[MetricComponent, ...] = ()
    formula: str = "{v}"
    union_branches: Tuple[UnionBranch, ...] = ()
    union_agg: str = "SUM"

    def __post_init__(self) -> None:
        if not _IDENT_RE.match(self.name):
            raise ValueError(f"invalid metric name: {self.name!r}")
        if self.family not in ("simple", "net", "ratio", "union_all"):
            raise ValueError(f"invalid metric family: {self.family!r}")
        if self.family == "union_all":
            if not self.union_branches:
                raise ValueError(f"union metric {self.name!r} needs branches")
            if self.union_agg not in ("SUM", "COUNT", "MIN", "MAX", "AVG"):
                raise ValueError(f"invalid union aggregate: {self.union_agg!r}")
        else:
            if not self.components:
                raise ValueError(f"metric {self.name!r} needs components")


class SemanticLayer:
    """Schema-level semantic layer: tables, FKs, dimensions and metrics."""

    def __init__(
        self,
        *,
        name: str,
        tables: Sequence[Table],
        foreign_keys: Sequence[ForeignKey],
        dimensions: Sequence[Dimension],
        metrics: Sequence[Metric],
    ) -> None:
        self.name = name
        self.tables: Dict[str, Table] = {t.name: t for t in tables}
        if len(self.tables) != len(tables):
            raise ValueError(f"duplicate table name in schema {name!r}")
        self.foreign_keys: Tuple[ForeignKey, ...] = tuple(foreign_keys)
        self.dimensions: Dict[str, Dimension] = {d.name: d for d in dimensions}
        if len(self.dimensions) != len(dimensions):
            raise ValueError(f"duplicate dimension name in schema {name!r}")
        self.metrics: Dict[str, Metric] = {m.name: m for m in metrics}
        if len(self.metrics) != len(metrics):
            raise ValueError(f"duplicate metric name in schema {name!r}")
        self._validate()

    def _validate(self) -> None:
        if not _IDENT_RE.match(self.name):
            raise ValueError(f"invalid schema name: {self.name!r}")
        for table in self.tables.values():
            # primary_key property also checks exactly one PK.
            _ = table.primary_key
        for fk in self.foreign_keys:
            if fk.left_table not in self.tables or fk.right_table not in self.tables:
                raise ValueError(f"FK references unknown table: {fk}")
            lt = self.tables[fk.left_table]
            rt = self.tables[fk.right_table]
            lcol = lt.column(fk.left_column)
            rcol = rt.column(fk.right_column)
            if lcol.type != rcol.type:
                raise ValueError(
                    f"FK type mismatch {fk.left_table}.{fk.left_column} "
                    f"({lcol.type}) -> {fk.right_table}.{fk.right_column} ({rcol.type})"
                )
        overlap = set(self.dimensions) & set(self.metrics)
        if overlap:
            raise ValueError(f"metric/dimension names overlap: {sorted(overlap)}")
        for dim in self.dimensions.values():
            if dim.table not in self.tables:
                raise ValueError(f"dimension {dim.name!r} references unknown table {dim.table!r}")
            col = self.tables[dim.table].column(dim.column)
            if col.type != dim.type:
                raise ValueError(
                    f"dimension {dim.name!r} type {dim.type!r} != column type {col.type!r}"
                )
            if not dim.description.strip():
                raise ValueError(f"dimension {dim.name!r} needs a neutral description")
        for metric in self.metrics.values():
            if not metric.description.strip():
                raise ValueError(f"metric {metric.name!r} needs a neutral description")
            if metric.family == "union_all":
                mapped_keys: Optional[set] = None
                for branch in metric.union_branches:
                    if branch.table not in self.tables:
                        raise ValueError(
                            f"union metric {metric.name!r} references unknown table {branch.table!r}"
                        )
                    dmap = branch.dim_map()
                    for dim_name, col_name in dmap.items():
                        if dim_name not in self.dimensions:
                            raise ValueError(
                                f"union metric {metric.name!r} maps unknown dimension {dim_name!r}"
                            )
                        if col_name not in [c.name for c in self.tables[branch.table].columns]:
                            raise ValueError(
                                f"union metric {metric.name!r} maps {dim_name!r} to unknown "
                                f"column {branch.table}.{col_name}"
                            )
                    keys = set(dmap)
                    if mapped_keys is None:
                        mapped_keys = keys
                    elif keys != mapped_keys:
                        raise ValueError(
                            f"union metric {metric.name!r} branches must map the same dimensions"
                        )
            else:
                comp_keys = set()
                for comp in metric.components:
                    if comp.key in comp_keys:
                        raise ValueError(
                            f"metric {metric.name!r} has duplicate component key {comp.key!r}"
                        )
                    comp_keys.add(comp.key)
                    if comp.table not in self.tables:
                        raise ValueError(
                            f"metric {metric.name!r} references unknown table {comp.table!r}"
                        )
                placeholders = set(re.findall(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", metric.formula))
                unknown = placeholders - comp_keys
                if unknown:
                    raise ValueError(
                        f"metric {metric.name!r} formula references unknown components {sorted(unknown)}"
                    )
                if not placeholders:
                    raise ValueError(f"metric {metric.name!r} formula has no component placeholders")
                if not re.fullmatch(r"[A-Za-z0-9_{}+\-*/(). ,]+", metric.formula):
                    raise ValueError(f"metric {metric.name!r} formula contains unsupported characters")

    # -- serialization audit helpers -------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "tables": [
                {
                    "name": t.name,
                    "columns": [
                        {
                            "name": c.name,
                            "type": c.type,
                            "primary_key": c.primary_key,
                            "enum_values": list(c.enum_values),
                        }
                        for c in t.columns
                    ],
                }
                for t in self.tables.values()
            ],
            "foreign_keys": [
                {
                    "left_table": fk.left_table,
                    "left_column": fk.left_column,
                    "right_table": fk.right_table,
                    "right_column": fk.right_column,
                }
                for fk in self.foreign_keys
            ],
            "dimensions": [
                {
                    "name": d.name,
                    "table": d.table,
                    "column": d.column,
                    "type": d.type,
                    "description": d.description,
                    "enum_values": list(d.enum_values),
                }
                for d in self.dimensions.values()
            ],
            "metrics": [
                {
                    "name": m.name,
                    "description": m.description,
                    "family": m.family,
                    "components": [
                        {
                            "key": c.key,
                            "table": c.table,
                            "agg": c.agg,
                            "expr": c.expr,
                        }
                        for c in m.components
                    ],
                    "formula": m.formula,
                    "union_agg": m.union_agg,
                    "union_branches": [
                        {
                            "table": b.table,
                            "value_expr": b.value_expr,
                            "dimension_map": b.dim_map(),
                        }
                        for b in m.union_branches
                    ],
                }
                for m in self.metrics.values()
            ],
        }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ValidationIssue:
    blame_id: str
    message: str


class SemanticSQLError(ValueError):
    def __init__(self, issues: Sequence[ValidationIssue]):
        self.issues = tuple(issues)
        self.blame_ids = tuple(i.blame_id for i in issues)
        super().__init__("; ".join(f"{i.blame_id}: {i.message}" for i in issues))


class IRValidationError(SemanticSQLError):
    pass


class CompileError(SemanticSQLError):
    pass


def _unknown_keys(obj: Mapping[str, Any], allowed: Iterable[str], ctx: str) -> List[ValidationIssue]:
    allowed_set = set(allowed)
    out: List[ValidationIssue] = []
    for key in sorted(set(obj) - allowed_set):
        out.append(ValidationIssue(f"{ctx}_unknown_key:{key}", f"unknown {ctx} key {key!r}"))
    return out


def validate_ir_detailed(ir: Any, layer: SemanticLayer) -> List[ValidationIssue]:
    issues: List[ValidationIssue] = []
    if not isinstance(ir, Mapping):
        return [ValidationIssue("invalid_ir_type", "QueryIR must be a JSON object")]
    issues.extend(_unknown_keys(ir, TOP_LEVEL_IR_KEYS, "ir"))
    # Reject non-string keys as unknown keys too.
    for key in ir:
        if not isinstance(key, str):
            issues.append(ValidationIssue(f"ir_unknown_key:{key}", "QueryIR keys must be strings"))

    # metrics
    metrics = ir.get("metrics")
    if not isinstance(metrics, list) or not metrics:
        issues.append(ValidationIssue("missing_metrics", "metrics must be a non-empty list"))
        metrics = []
    seen_metrics = set()
    for item in metrics:
        if not isinstance(item, str):
            issues.append(ValidationIssue("invalid_metric_name", f"metric name must be string: {item!r}"))
            continue
        if item not in layer.metrics:
            issues.append(ValidationIssue(f"unknown_metric:{item}", f"unknown metric {item!r}"))
            continue
        if item in seen_metrics:
            issues.append(ValidationIssue(f"duplicate_metric:{item}", f"duplicate metric {item!r}"))
        seen_metrics.add(item)

    # dimensions
    dims = ir.get("dimensions", [])
    if not isinstance(dims, list):
        issues.append(ValidationIssue("invalid_dimensions", "dimensions must be a list"))
        dims = []
    seen_dims = set()
    for item in dims:
        if not isinstance(item, str):
            issues.append(ValidationIssue("invalid_dimension_name", f"dimension must be string: {item!r}"))
            continue
        if item not in layer.dimensions:
            issues.append(ValidationIssue(f"unknown_dimension:{item}", f"unknown dimension {item!r}"))
            continue
        if item in seen_dims:
            issues.append(ValidationIssue(f"duplicate_dimension:{item}", f"duplicate dimension {item!r}"))
        seen_dims.add(item)

    # filters
    filters = ir.get("filters", [])
    if not isinstance(filters, list):
        issues.append(ValidationIssue("invalid_filters", "filters must be a list"))
        filters = []
    for idx, flt in enumerate(filters):
        if not isinstance(flt, Mapping):
            issues.append(ValidationIssue(f"invalid_filter:{idx}", "filter must be an object"))
            continue
        issues.extend(_unknown_keys(flt, ("field", "op", "value"), "filter"))
        field_name = flt.get("field")
        op = flt.get("op")
        value = flt.get("value")
        if not isinstance(field_name, str) or field_name not in layer.dimensions:
            issues.append(
                ValidationIssue(
                    f"unknown_dimension:{field_name}",
                    f"filter field {field_name!r} is not a declared dimension",
                )
            )
            continue
        dim = layer.dimensions[field_name]
        if op not in FILTER_OPS:
            issues.append(ValidationIssue(f"invalid_op:{field_name}:{op}", f"unsupported filter op {op!r}"))
            continue
        if value is None:
            issues.append(ValidationIssue(f"missing_filter_value:{field_name}", "filter value is required"))
            continue
        if op == "LIKE":
            if dim.type != "str":
                issues.append(
                    ValidationIssue(
                        f"type_mismatch:{field_name} LIKE",
                        f"LIKE requires a str dimension, {field_name!r} is {dim.type}",
                    )
                )
                continue
            if not isinstance(value, str) or not value:
                issues.append(ValidationIssue(f"invalid_filter_value:{field_name}", "LIKE needs non-empty string"))
                continue
        elif op == "IN":
            if not isinstance(value, list) or not value:
                issues.append(ValidationIssue(f"empty_in_list:{field_name}", "IN requires a non-empty list"))
                continue
            if any(isinstance(v, (list, dict)) or not _value_matches_type(v, dim.type) for v in value):
                issues.append(
                    ValidationIssue(
                        f"type_mismatch:{field_name} IN",
                        f"IN values must match dimension type {dim.type}",
                    )
                )
                continue
        elif op == "BETWEEN":
            if not isinstance(value, list) or len(value) != 2:
                issues.append(
                    ValidationIssue(f"invalid_between:{field_name}", "BETWEEN requires a 2-item list")
                )
                continue
            if dim.type not in ("int", "float", "date"):
                issues.append(
                    ValidationIssue(
                        f"type_mismatch:{field_name} BETWEEN",
                        f"BETWEEN requires int/float/date, got {dim.type}",
                    )
                )
                continue
            if any(not _value_matches_type(v, dim.type) for v in value):
                issues.append(
                    ValidationIssue(
                        f"type_mismatch:{field_name} BETWEEN",
                        f"BETWEEN values must match dimension type {dim.type}",
                    )
                )
                continue
        elif op in COMPARISON_OPS:
            if dim.type not in ("int", "float", "date"):
                issues.append(
                    ValidationIssue(
                        f"type_mismatch:{field_name} {op}",
                        f"{op} requires int/float/date, got {dim.type}",
                    )
                )
                continue
            if not _value_matches_type(value, dim.type):
                issues.append(
                    ValidationIssue(
                        f"type_mismatch:{field_name} {op}",
                        f"value must match dimension type {dim.type}",
                    )
                )
                continue
        else:  # = / !=
            if not _value_matches_type(value, dim.type):
                issues.append(
                    ValidationIssue(
                        f"type_mismatch:{field_name} {op}",
                        f"value must match dimension type {dim.type}",
                    )
                )
                continue

    # having
    having = ir.get("having", [])
    if not isinstance(having, list):
        issues.append(ValidationIssue("invalid_having", "having must be a list"))
        having = []
    for idx, hav in enumerate(having):
        if not isinstance(hav, Mapping):
            issues.append(ValidationIssue(f"invalid_having:{idx}", "having entry must be an object"))
            continue
        issues.extend(_unknown_keys(hav, ("metric", "op", "value"), "having"))
        mname = hav.get("metric")
        op = hav.get("op")
        value = hav.get("value")
        if not isinstance(mname, str) or mname not in layer.metrics:
            issues.append(
                ValidationIssue(
                    f"illegal_having_metric:{mname}",
                    f"HAVING field {mname!r} is not a declared metric",
                )
            )
            continue
        if op not in HAVING_OPS:
            issues.append(ValidationIssue(f"invalid_having_op:{op}", f"unsupported HAVING op {op!r}"))
            continue
        if op == "BETWEEN":
            if (
                not isinstance(value, list)
                or len(value) != 2
                or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v))
                    for v in value
                )
            ):
                issues.append(
                    ValidationIssue(f"invalid_having_value:{mname}", "HAVING BETWEEN needs 2 numeric values")
                )
                continue
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            issues.append(
                ValidationIssue(f"invalid_having_value:{mname}", "HAVING value must be numeric")
            )
            continue

    # order_by
    order_by = ir.get("order_by", [])
    if not isinstance(order_by, list):
        issues.append(ValidationIssue("invalid_order_by", "order_by must be a list"))
        order_by = []
    for idx, ob in enumerate(order_by):
        if not isinstance(ob, Mapping):
            issues.append(ValidationIssue(f"invalid_order_by:{idx}", "order_by entry must be an object"))
            continue
        issues.extend(_unknown_keys(ob, ("field", "dir"), "order_by"))
        field_name = ob.get("field")
        direction = ob.get("dir")
        if not isinstance(field_name, str) or (
            field_name not in layer.metrics and field_name not in layer.dimensions
        ):
            issues.append(
                ValidationIssue(
                    f"illegal_order_by_field:{field_name}",
                    f"order_by field {field_name!r} is neither a metric nor a dimension",
                )
            )
        if direction not in ("ASC", "DESC"):
            issues.append(
                ValidationIssue(f"invalid_sort_dir:{direction}", "sort dir must be ASC or DESC")
            )

    # limit
    limit = ir.get("limit")
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            issues.append(ValidationIssue("invalid_limit", "limit must be null or a positive integer"))

    # cross-family union constraints
    if not issues:
        union_metrics = [m for m in metrics if layer.metrics[m].family == "union_all"]
        if union_metrics:
            if len(union_metrics) != 1 or len(metrics) != 1:
                issues.append(
                    ValidationIssue(
                        "union_mixed_metrics",
                        "union_all metric queries must request exactly one union_all metric",
                    )
                )
            else:
                metric = layer.metrics[union_metrics[0]]
                used_dims = list(dims)
                used_dims += [f.get("field") for f in filters if isinstance(f, Mapping)]
                used_dims += [
                    o.get("field")
                    for o in order_by
                    if isinstance(o, Mapping) and o.get("field") in layer.dimensions
                ]
                mapped = set()
                if metric.union_branches:
                    mapped = set(metric.union_branches[0].dim_map())
                for dname in used_dims:
                    if dname not in layer.dimensions:
                        continue  # already reported elsewhere
                    if dname not in mapped:
                        issues.append(
                            ValidationIssue(
                                f"union_unmapped_dimension:{dname}",
                                f"dimension {dname!r} is not mapped by union metric {metric.name!r}",
                            )
                        )
                for f in filters:
                    if isinstance(f, Mapping) and f.get("field") in layer.dimensions:
                        dim = layer.dimensions[f["field"]]
                        if f.get("op") == "LIKE" and dim.type != "str":
                            pass  # already checked above
    return issues


def validate_ir(ir: Any, layer: SemanticLayer) -> Dict[str, Any]:
    issues = validate_ir_detailed(ir, layer)
    if issues:
        raise IRValidationError(issues)
    return dict(ir)


# ---------------------------------------------------------------------------
# Deterministic SQL compiler
# ---------------------------------------------------------------------------


@dataclass
class _JoinEdge:
    left_table: str
    left_column: str
    right_table: str
    right_column: str


def _adjacency(layer: SemanticLayer) -> Dict[str, List[Tuple[str, ForeignKey]]]:
    adj: Dict[str, List[Tuple[str, ForeignKey]]] = {t: [] for t in layer.tables}
    for fk in layer.foreign_keys:
        adj[fk.left_table].append((fk.right_table, fk))
        adj[fk.right_table].append((fk.left_table, fk))
    for k in adj:
        adj[k].sort(key=lambda pair: (pair[0], pair[1].left_table, pair[1].left_column))
    return adj


def _shortest_path_from_set(
    adj: Mapping[str, List[Tuple[str, ForeignKey]]],
    sources: Iterable[str],
    target: str,
) -> Optional[List[Tuple[str, str, ForeignKey]]]:
    """Return unique shortest path edges from any source in ``sources`` to target.

    Each edge tuple is ``(from_table, to_table, fk)`` oriented along the path.
    If no path exists returns None; if two distinct shortest paths exist raises
    CompileError (fail closed on join ambiguity).
    """
    src_set = set(sources)
    if target in src_set:
        return []
    # BFS tracking all shortest paths (deterministically).
    from collections import deque

    dist: Dict[str, int] = {s: 0 for s in src_set}
    preds: Dict[str, List[Tuple[str, ForeignKey]]] = {s: [] for s in src_set}
    q: deque[str] = deque(sorted(src_set))
    while q:
        cur = q.popleft()
        for nxt, fk in adj[cur]:
            if nxt not in dist:
                dist[nxt] = dist[cur] + 1
                preds[nxt] = [(cur, fk)]
                q.append(nxt)
            elif dist[nxt] == dist[cur] + 1:
                preds[nxt].append((cur, fk))
    if target not in dist:
        return None
    # Reconstruct unique path by walking back; detect ambiguity at any step on
    # paths that are reachable from source.
    # Count paths from sources to target via DP backwards.
    memo: Dict[str, int] = {}

    def count_paths(node: str) -> int:
        if node in memo:
            return memo[node]
        if dist[node] == 0:
            memo[node] = 1
            return 1
        total = 0
        for prev, _fk in preds.get(node, []):
            if dist[prev] == dist[node] - 1:
                total += count_paths(prev)
        memo[node] = total
        return total

    if count_paths(target) > 1:
        raise CompileError(
            [
                ValidationIssue(
                    f"ambiguous_join_path:{target}",
                    f"multiple shortest FK join paths connect {sorted(src_set)} to {target!r}",
                )
            ]
        )
    # Unique path reconstruct.
    path: List[Tuple[str, str, ForeignKey]] = []
    cur = target
    while dist[cur] > 0:
        prev, fk = preds[cur][0]
        # orientation from prev -> cur
        path.append((prev, cur, fk))
        cur = prev
    path.reverse()
    return path


def _resolve_join_tree(
    layer: SemanticLayer, required_tables: Sequence[str]
) -> List[Tuple[str, str, ForeignKey]]:
    """Resolve a deterministic FK join spanning tree over required tables."""
    ordered: List[str] = []
    for t in required_tables:
        if t not in layer.tables:
            raise CompileError([ValidationIssue(f"unknown_table:{t}", "unknown table")])
        if t not in ordered:
            ordered.append(t)
    if not ordered:
        raise CompileError([ValidationIssue("no_tables", "no tables required")])
    root = ordered[0]
    joined = {root}
    edges: List[Tuple[str, str, ForeignKey]] = []
    adj = _adjacency(layer)
    for target in ordered[1:]:
        if target in joined:
            continue
        path = _shortest_path_from_set(adj, joined, target)
        if path is None:
            raise CompileError(
                [
                    ValidationIssue(
                        f"unreachable_join:{root}->{target}",
                        f"no declared FK path connects {root!r} and {target!r}",
                    )
                ]
            )
        for prev, nxt, fk in path:
            if nxt not in joined:
                edges.append((prev, nxt, fk))
                joined.add(nxt)
    return edges


def _join_sql(layer: SemanticLayer, root: str, edges: Sequence[Tuple[str, str, ForeignKey]]) -> str:
    parts = ["FROM " + quote_ident(root)]
    for prev, nxt, fk in edges:
        # Determine condition based on FK orientation.
        if fk.left_table == prev and fk.right_table == nxt:
            cond = (
                f"{quote_ident(prev)}.{quote_ident(fk.left_column)} = "
                f"{quote_ident(nxt)}.{quote_ident(fk.right_column)}"
            )
        elif fk.right_table == prev and fk.left_table == nxt:
            cond = (
                f"{quote_ident(prev)}.{quote_ident(fk.right_column)} = "
                f"{quote_ident(nxt)}.{quote_ident(fk.left_column)}"
            )
        else:
            raise CompileError(
                [ValidationIssue("internal_join_error", f"FK {fk} does not connect {prev}->{nxt}")]
            )
        parts.append(f"JOIN {quote_ident(nxt)} ON {cond}")
    return " ".join(parts)


def _compile_filter_condition(
    field_sql: str,
    field_name: str,
    field_type: str,
    op: str,
    value: Any,
) -> str:
    try:
        if op == "IN":
            lits = ", ".join(sql_literal(v, field_type) for v in value)
            return f"{field_sql} IN ({lits})"
        if op == "BETWEEN":
            a = sql_literal(value[0], field_type)
            b = sql_literal(value[1], field_type)
            return f"{field_sql} BETWEEN {a} AND {b}"
        if op == "LIKE":
            return f"{field_sql} LIKE {sql_literal(value, field_type)}"
        return f"{field_sql} {op} {sql_literal(value, field_type)}"
    except (TypeError, ValueError) as exc:
        raise IRValidationError(
            [ValidationIssue(f"invalid_literal:{field_name}", str(exc))]
        ) from exc


def _metric_expr(layer: SemanticLayer, metric: Metric) -> str:
    agg_map: Dict[str, str] = {}
    for comp in metric.components:
        expr = comp.expr.format(t=quote_ident(comp.table))
        if comp.agg == "COUNT_DISTINCT":
            sql = f"COUNT(DISTINCT {expr})"
        else:
            sql = f"{comp.agg}({expr})"
        agg_map[comp.key] = sql

    def repl(match: re.Match[str]) -> str:
        key = match.group(1)
        return agg_map[key]

    return re.sub(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", repl, metric.formula)


def _compile_having_predicate(expr_sql: str, op: str, value: Any, metric_name: str) -> str:
    try:
        if op == "BETWEEN":
            return (
                f"{expr_sql} BETWEEN "
                f"{sql_literal(value[0], 'float')} AND {sql_literal(value[1], 'float')}"
            )
        return f"{expr_sql} {op} {sql_literal(value, 'float')}"
    except (TypeError, ValueError) as exc:
        raise IRValidationError(
            [ValidationIssue(f"invalid_having_value:{metric_name}", str(exc))]
        ) from exc


def _compile_union_ir(ir: Mapping[str, Any], layer: SemanticLayer) -> str:
    metric_name = ir["metrics"][0]
    metric = layer.metrics[metric_name]
    used_dims: List[str] = []
    for d in ir.get("dimensions", []):
        if d not in used_dims:
            used_dims.append(d)
    filters = ir.get("filters", [])
    for flt in filters:
        if flt["field"] not in used_dims:
            used_dims.append(flt["field"])
    order_by = ir.get("order_by", [])
    for ob in order_by:
        if ob["field"] in layer.dimensions and ob["field"] not in used_dims:
            used_dims.append(ob["field"])

    branch_sqls: List[str] = []
    for branch in metric.union_branches:
        dmap = branch.dim_map()
        select_items: List[str] = []
        for dname in used_dims:
            col = dmap[dname]
            select_items.append(f"{quote_ident(col)} AS {quote_ident(dname)}")
        val_expr = branch.value_expr.format(t=quote_ident(branch.table))
        select_items.append(f"({val_expr}) AS \"__metric_value\"")
        where_parts: List[str] = []
        for flt in filters:
            dname = flt["field"]
            dim = layer.dimensions[dname]
            col = dmap[dname]
            cond = _compile_filter_condition(
                quote_ident(col), dname, dim.type, flt["op"], flt["value"]
            )
            where_parts.append(cond)
        branch_sql = "SELECT " + ", ".join(select_items) + " FROM " + quote_ident(branch.table)
        if where_parts:
            branch_sql += " WHERE " + " AND ".join(where_parts)
        branch_sqls.append(branch_sql)

    union_sql = " UNION ALL ".join(branch_sqls)
    outer_select: List[str] = []
    for dname in used_dims:
        outer_select.append(quote_ident(dname))
    agg_sql = f'{metric.union_agg}("__metric_value")'
    outer_select.append(f'{agg_sql} AS {quote_ident(metric.name)}')
    sql = (
        "SELECT "
        + ", ".join(outer_select)
        + f" FROM ({union_sql}) AS \"__union_metric\""
    )
    if used_dims:
        sql += " GROUP BY " + ", ".join(quote_ident(d) for d in used_dims)
    if ir.get("having"):
        having_parts = []
        for hav in ir["having"]:
            # For union metric only its own metric aggregate can be used.
            if hav["metric"] != metric.name:
                raise IRValidationError(
                    [
                        ValidationIssue(
                            f"illegal_having_metric:{hav['metric']}",
                            "union metric queries may only HAVING on the selected union metric",
                        )
                    ]
                )
            having_parts.append(_compile_having_predicate(agg_sql, hav["op"], hav["value"], hav["metric"]))
        sql += " HAVING " + " AND ".join(having_parts)
    if order_by:
        order_parts = []
        for ob in order_by:
            order_parts.append(f"{quote_ident(ob['field'])} {ob['dir']}")
        sql += " ORDER BY " + ", ".join(order_parts)
    if ir.get("limit") is not None:
        sql += f" LIMIT {int(ir['limit'])}"
    return sql


def compile_ir_to_sql(ir: Mapping[str, Any], layer: SemanticLayer) -> str:
    """Validate and deterministically compile a QueryIR object to SQLite SQL."""
    validated = validate_ir(ir, layer)
    assert isinstance(validated, dict)
    metrics: List[Metric] = [layer.metrics[m] for m in validated["metrics"]]
    if any(m.family == "union_all" for m in metrics):
        return _compile_union_ir(validated, layer)

    dims: List[Dimension] = [layer.dimensions[d] for d in validated.get("dimensions", [])]
    filters = validated.get("filters", [])
    order_by = validated.get("order_by", [])
    having = validated.get("having", [])

    required_tables: List[str] = []
    for metric in metrics:
        for comp in metric.components:
            if comp.table not in required_tables:
                required_tables.append(comp.table)
    for dim in dims:
        if dim.table not in required_tables:
            required_tables.append(dim.table)
    for flt in filters:
        dim = layer.dimensions[flt["field"]]
        if dim.table not in required_tables:
            required_tables.append(dim.table)
    for ob in order_by:
        if ob["field"] in layer.dimensions:
            t = layer.dimensions[ob["field"]].table
            if t not in required_tables:
                required_tables.append(t)
    if not required_tables:
        raise CompileError([ValidationIssue("no_tables", "no tables required for IR")])

    edges = _resolve_join_tree(layer, required_tables)
    root = required_tables[0]
    from_sql = _join_sql(layer, root, edges)

    select_parts: List[str] = []
    group_parts: List[str] = []
    for dim in dims:
        expr = f"{quote_ident(dim.table)}.{quote_ident(dim.column)}"
        select_parts.append(f"{expr} AS {quote_ident(dim.name)}")
        group_parts.append(expr)

    metric_exprs: Dict[str, str] = {}
    for metric in metrics:
        expr = _metric_expr(layer, metric)
        metric_exprs[metric.name] = expr
        select_parts.append(f"{expr} AS {quote_ident(metric.name)}")

    sql = "SELECT " + ", ".join(select_parts) + " " + from_sql
    if filters:
        where_parts = []
        for flt in filters:
            dim = layer.dimensions[flt["field"]]
            field_sql = f"{quote_ident(dim.table)}.{quote_ident(dim.column)}"
            where_parts.append(
                _compile_filter_condition(
                    field_sql, dim.name, dim.type, flt["op"], flt["value"]
                )
            )
        sql += " WHERE " + " AND ".join(where_parts)
    if group_parts:
        sql += " GROUP BY " + ", ".join(group_parts)
    if having:
        having_parts = []
        for hav in having:
            if hav["metric"] not in metric_exprs:
                raise IRValidationError(
                    [
                        ValidationIssue(
                            f"illegal_having_metric:{hav['metric']}",
                            "HAVING metric must be one of the selected metrics",
                        )
                    ]
                )
            having_parts.append(
                _compile_having_predicate(
                    metric_exprs[hav["metric"]], hav["op"], hav["value"], hav["metric"]
                )
            )
        sql += " HAVING " + " AND ".join(having_parts)
    if order_by:
        order_parts = []
        for ob in order_by:
            order_parts.append(f"{quote_ident(ob['field'])} {ob['dir']}")
        sql += " ORDER BY " + ", ".join(order_parts)
    if validated.get("limit") is not None:
        sql += f" LIMIT {int(validated['limit'])}"
    return sql


# ---------------------------------------------------------------------------
# Grounding / intent lints
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LintFinding:
    blame_id: str
    message: str


_WORD_NUMBERS: Dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_SCALE_WORDS: Dict[str, float] = {
    "k": 1000.0,
    "thousand": 1000.0,
    "m": 1_000_000.0,
    "million": 1_000_000.0,
    "bn": 1_000_000_000.0,
    "billion": 1_000_000_000.0,
}


def _parse_word_number(token: str) -> Optional[int]:
    value = token.strip().lower().replace("-", " ")
    if value in _WORD_NUMBERS:
        return _WORD_NUMBERS[value]
    parts = value.split()
    if len(parts) == 2 and parts[0] in _WORD_NUMBERS and parts[1] in _WORD_NUMBERS:
        a, b = _WORD_NUMBERS[parts[0]], _WORD_NUMBERS[parts[1]]
        if a >= 20 and a % 10 == 0 and 0 <= b < 10:
            return a + b
    if value == "a dozen" or value == "dozen":
        return 12
    if value == "half a dozen":
        return 6
    return None


def _collect_ir_values(ir: Mapping[str, Any]) -> Tuple[List[Any], List[Any]]:
    """Return (all scalar values, numeric values) from filter/having clauses."""
    scalars: List[Any] = []
    numbers: List[Any] = []
    for flt in ir.get("filters", []) or []:
        if not isinstance(flt, Mapping):
            continue
        val = flt.get("value")
        vals = val if isinstance(val, list) else [val]
        for v in vals:
            scalars.append(v)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                numbers.append(v)
    for hav in ir.get("having", []) or []:
        if not isinstance(hav, Mapping):
            continue
        val = hav.get("value")
        vals = val if isinstance(val, list) else [val]
        for v in vals:
            scalars.append(v)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                numbers.append(v)
    return scalars, numbers


def extract_numeric_mentions(question: str) -> List[Tuple[float, str, Tuple[int, int]]]:
    """Extract numeric values mentioned in a question with spans.

    Handles plain digits/decimals, comma grouping, word numbers, ``500k``,
    ``1.2 million``, ``half a million`` and ``dozen``. Years and top-k counts
    are excluded (they are handled by dedicated lints).
    """
    text = str(question)
    lower = text.lower()
    mentions: List[Tuple[float, str, Tuple[int, int]]] = []
    occupied: List[Tuple[int, int]] = []

    def add(value: float, token: str, start: int, end: int) -> None:
        span = (start, end)
        for a, b in occupied:
            if not (end <= a or start >= b):
                return
        mentions.append((value, token, span))
        occupied.append(span)

    # Top/bottom N spans are limit-governing, not value grounding.
    top_spans: List[Tuple[int, int]] = []
    number_word_alt = "|".join(sorted(_WORD_NUMBERS, key=len, reverse=True))
    top_re = re.compile(
        rf"\b(?:top|bottom)\s+(\d+|{number_word_alt})\b", re.IGNORECASE
    )
    for m in top_re.finditer(text):
        top_spans.append(m.span())
    # Q1..Q4 quarter labels are not standalone numeric thresholds.
    for m in re.finditer(r"\bQ[1-4]\b", text, re.IGNORECASE):
        top_spans.append(m.span())

    def overlaps_special(start: int, end: int) -> bool:
        for a, b in top_spans:
            if not (end <= a or start >= b):
                return True
        return False

    # Multi-word/half-million phrases first.
    for m in re.finditer(r"\bhalf\s+(?:a\s+)?million\b", lower):
        if not overlaps_special(*m.span()):
            add(500_000.0, m.group(0), *m.span())
    for m in re.finditer(r"\b(?:a\s+)?dozen\b", lower):
        if not overlaps_special(*m.span()):
            add(12.0, m.group(0), *m.span())
    # Number + scale suffix.
    for m in re.finditer(
        r"(?<![\w.])(\d+(?:\.\d+)?)\s*(k|thousand|million|bn|billion|m)\b", lower
    ):
        if overlaps_special(*m.span()):
            continue
        val = float(m.group(1)) * _SCALE_WORDS[m.group(2)]
        add(val, m.group(0), *m.span())
    # Plain comma-grouped or decimal numbers.
    for m in re.finditer(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\b", text):
        if overlaps_special(*m.span()):
            continue
        token = m.group(1).replace(",", "")
        val = float(token)
        # Four-digit years are handled by the year lint.
        if re.fullmatch(r"\d{4}", token) and 1900 <= int(token) <= 2099:
            continue
        add(val, m.group(0), *m.span())
    # Number words (including two-word compounds such as thirty five).
    small_word_alt = "|".join(
        sorted((k for k in _WORD_NUMBERS if _WORD_NUMBERS[k] < 10), key=len, reverse=True)
    )
    word_pattern = rf"(?<!\w)(?:{number_word_alt})(?:[-\s](?:{small_word_alt}))?(?!\w)"
    for m in re.finditer(word_pattern, lower):
        if overlaps_special(*m.span()):
            continue
        # Avoid treating 'one' in 'one of' as a threshold? High precision:
        # only count word numbers that are not part of common idioms.
        val = _parse_word_number(m.group(0))
        if val is None:
            continue
        add(float(val), m.group(0), *m.span())
    return sorted(mentions, key=lambda item: item[2][0])


def _extract_question_years(question: str) -> List[int]:
    years = []
    for m in re.finditer(r"(?<!\d)((?:19|20)\d{2})(?!\d)", question):
        years.append(int(m.group(1)))
    return years


def _extract_quoted_values(question: str) -> List[str]:
    out = []
    for m in re.finditer(r"['\"]([^'\"]{1,80})['\"]", question):
        text = m.group(1).strip()
        if text and any(ch.isalnum() for ch in text):
            out.append(text)
    return out


def _value_to_text(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def _numeric_present(value: float, numbers: Sequence[Any]) -> bool:
    for n in numbers:
        try:
            nf = float(n)
        except (TypeError, ValueError):
            continue
        if math.isclose(value, nf, rel_tol=1e-9, abs_tol=1e-9):
            return True
    return False


def run_lints(question: str, ir: Mapping[str, Any], layer: SemanticLayer) -> List[LintFinding]:
    """Deterministic grounding and intent/shape lints (high precision)."""
    findings: List[LintFinding] = []
    scalars, numbers = _collect_ir_values(ir)
    scalar_texts = [_value_to_text(v).casefold() for v in scalars]

    # 1) explicit 4-digit year grounding
    for year in _extract_question_years(question):
        needle = str(year)
        if not any(needle in text for text in scalar_texts):
            findings.append(
                LintFinding(
                    f"missing_question_year:{year}",
                    f"question mentions year {year} but no filter/having value grounds it",
                )
            )

    # 2) quoted value grounding
    for quoted in _extract_quoted_values(question):
        norm_q = _normalize_text(quoted)
        grounded = any(
            norm_q == _normalize_text(text) or norm_q in _normalize_text(text)
            for text in scalar_texts
        )
        if not grounded:
            findings.append(
                LintFinding(
                    f"missing_quoted_value:{quoted}",
                    f"quoted value {quoted!r} is not grounded in filter/having values",
                )
            )

    # 3) normalized numeric value grounding
    for value, token, _span in extract_numeric_mentions(question):
        if not _numeric_present(value, numbers):
            display = int(value) if float(value).is_integer() else value
            findings.append(
                LintFinding(
                    f"missing_numeric_value:{display}",
                    f"numeric mention {token!r} -> {display} is not grounded in filter/having values",
                )
            )

    # 4) top N / bottom N shape checks
    order_by = ir.get("order_by", []) or []
    limit = ir.get("limit")
    word_alt = "|".join(sorted(_WORD_NUMBERS, key=len, reverse=True))
    top_re = re.compile(
        rf"\b(top|bottom)\s+(\d+|{word_alt})\b", re.IGNORECASE
    )
    for m in top_re.finditer(str(question)):
        word = m.group(1).lower()
        raw_n = m.group(2).lower()
        if raw_n.isdigit():
            n = int(raw_n)
        else:
            parsed = _parse_word_number(raw_n)
            if parsed is None:
                continue
            n = parsed
        expected_dir = "DESC" if word == "top" else "ASC"
        if not order_by:
            findings.append(
                LintFinding(
                    f"missing_order_by_for_top_k:{n}",
                    f"question asks for {word} {n} but order_by is empty",
                )
            )
        if limit is None:
            findings.append(
                LintFinding(
                    f"missing_limit_for_top_k:{n}",
                    f"question asks for {word} {n} but limit is null",
                )
            )
        elif int(limit) != n:
            findings.append(
                LintFinding(
                    f"limit_mismatch_for_top_k:{n}!={limit}",
                    f"question asks for {word} {n} but limit is {limit}",
                )
            )
        if order_by:
            dirs = [ob.get("dir") for ob in order_by if isinstance(ob, Mapping)]
            if expected_dir not in dirs:
                findings.append(
                    LintFinding(
                        f"wrong_sort_direction_for_top_k:{expected_dir}",
                        f"question asks for {word} {n}, expected order_by {expected_dir}",
                    )
                )

    # 5) superlative shape checks (high precision; exclude 'at most').
    sup_re = re.compile(
        r"(?<!at )\b(highest|lowest|most|least|fewest|largest|smallest)\b",
        re.IGNORECASE,
    )
    direction_words = {
        "highest": "DESC",
        "largest": "DESC",
        "most": "DESC",
        "lowest": "ASC",
        "smallest": "ASC",
        "least": "ASC",
        "fewest": "ASC",
    }
    for m in sup_re.finditer(str(question)):
        token = m.group(1).lower()
        expected_dir = direction_words[token]
        if not order_by:
            findings.append(
                LintFinding(
                    f"missing_order_by_for_superlative:{token}",
                    f"superlative {token!r} requires an order_by clause",
                )
            )
        else:
            dirs = [ob.get("dir") for ob in order_by if isinstance(ob, Mapping)]
            if expected_dir not in dirs:
                findings.append(
                    LintFinding(
                        f"wrong_sort_direction_for_superlative:{token}",
                        f"superlative {token!r} expects order_by {expected_dir}",
                    )
                )

    # 6) redundant grouping dimension when a question filters that dimension to
    # a single value and never asks for a breakdown.  High precision: requires
    # the equality-filter + grouping-dimension overlap.  0/192 gold rows have a
    # dimension in both dimensions and an '=' filter.
    dims = ir.get("dimensions", []) or []
    if dims:
        eq_fields = {
            flt.get("field")
            for flt in (ir.get("filters", []) or [])
            if isinstance(flt, Mapping) and flt.get("op") == "="
        }
        q_padded = " " + str(question).lower() + " "
        grouping_cues = (
            " by ",
            " per ",
            " for each",
            " breakdown ",
            " breakdown by",
            " grouped by",
        )
        has_grouping_cue = any(cue in q_padded for cue in grouping_cues)
        if not has_grouping_cue:
            for dim_name in dims:
                if isinstance(dim_name, str) and dim_name in eq_fields:
                    findings.append(
                        LintFinding(
                            f"redundant_dimension_with_equality_filter:{dim_name}",
                            f"Question filters {dim_name} to a single value without asking "
                            f"for a breakdown. Remove {dim_name} from 'dimensions'.",
                        )
                    )
    return findings


def repair_hint_for_blame(blame_id: str, layer: Optional[SemanticLayer] = None) -> str:
    code = blame_id.split(":", 1)[0]
    arg = blame_id.split(":", 1)[1] if ":" in blame_id else ""
    if code == "unknown_metric":
        hint = "Use a declared metric name."
        if layer is not None:
            hint += " Legal metrics: " + ", ".join(layer.metrics)
        return hint
    if code == "unknown_dimension":
        hint = "Use a declared dimension name."
        if layer is not None:
            hint += " Legal dimensions: " + ", ".join(layer.dimensions)
        return hint
    if code == "missing_question_year":
        return f"Add or correct a filter/having value that contains year {arg}."
    if code == "missing_quoted_value":
        return f"Ground the quoted value {arg!r} in a filter value."
    if code == "missing_numeric_value":
        return f"Add a filter/having value equal to {arg}."
    if code.startswith("missing_order_by_for_top_k"):
        return "Add an order_by on the requested metric/dimension (DESC for top, ASC for bottom)."
    if code.startswith("missing_limit_for_top_k"):
        return f"Set limit to {arg.split(':', 1)[1]}."
    if code.startswith("limit_mismatch_for_top_k"):
        return "Set limit to the number requested in the question."
    if code.startswith("wrong_sort_direction_for_top_k") or code.startswith(
        "wrong_sort_direction_for_superlative"
    ):
        return f"Use sort direction {arg}."
    if code.startswith("missing_order_by_for_superlative"):
        return f"Add order_by (DESC for highest/most, ASC for lowest/least/fewest) for {arg}."
    if code.startswith("type_mismatch"):
        return f"Fix the operator/type mismatch ({arg or 'field op'}); LIKE is str-only, </> are numeric/date-only."
    if code.startswith("unreachable_join") or code.startswith("ambiguous_join_path"):
        return "Use dimensions/metrics whose tables are connected by declared FK edges."
    if code.startswith("union_unmapped_dimension"):
        return "For a UNION ALL metric use only dimensions mapped by every union branch."
    if code.startswith("union_mixed_metrics"):
        return "Request exactly one union_all metric without mixing other metrics."
    if code.startswith("empty_in_list"):
        return "IN requires a non-empty list of typed values."
    if code.startswith("invalid_sort_dir"):
        return "Sort direction must be ASC or DESC."
    if code.startswith("invalid_limit"):
        return "Limit must be null or a positive integer."
    if code.startswith("illegal_order_by_field"):
        return "order_by field must be a declared metric or dimension."
    if code.startswith("illegal_having_metric"):
        return "HAVING metric must be a declared and selected metric."
    if code.startswith("invalid_op") or code.startswith("invalid_having_op"):
        return "Use a supported operator from the IR grammar."
    if code.startswith("missing_metrics"):
        return "Provide a non-empty metrics list."
    if code.startswith("invalid_ir_type"):
        return "Return one JSON object matching the QueryIR keys."
    if code in ("ir_unknown_key", "filter_unknown_key", "having_unknown_key", "order_by_unknown_key"):
        return "Remove unknown keys; QueryIR is closed-world."
    if code.startswith("ir_unknown_key:"):
        return "Remove unknown top-level keys; allowed keys are metrics, dimensions, filters, order_by, limit, having."
    if code.startswith("missing_quoted_value"):
        return "Ground quoted literals in filters."
    if code == "redundant_dimension_with_equality_filter":
        return (
            f"Question filters {arg} to a single value without asking for a breakdown. "
            f"Remove {arg} from 'dimensions'."
        )
    return f"Fix {blame_id}."


# ---------------------------------------------------------------------------
# Deterministic SemanticGuardOracle
# ---------------------------------------------------------------------------


@dataclass
class SemanticGuardResult:
    rank: float
    status: str
    blame_ids: List[str] = field(default_factory=list)
    repair_hints: List[str] = field(default_factory=list)
    ir: Optional[Dict[str, Any]] = None
    sql: Optional[str] = None
    exec_ok: bool = False
    rows: List[Tuple[Any, ...]] = field(default_factory=list)
    row_count: int = 0
    error: Optional[str] = None
    wall_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "status": self.status,
            "blame_ids": list(self.blame_ids),
            "repair_hints": list(self.repair_hints),
            "ir": self.ir,
            "sql": self.sql,
            "exec_ok": self.exec_ok,
            "row_count": self.row_count,
            "error": self.error,
            "wall_s": self.wall_s,
        }


def open_readonly(db_path: str | Path) -> sqlite3.Connection:
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _has_unquoted_semicolon(sql: str) -> bool:
    in_single = False
    in_double = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if in_single:
            if ch == "'":
                if nxt == "'":
                    i += 2
                    continue
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == '"':
                if nxt == '"':
                    i += 2
                    continue
                in_double = False
            i += 1
            continue
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            i += 1
            continue
        if ch == "-" and nxt == "-":
            nl = sql.find("\n", i + 2)
            if nl == -1:
                return False
            i = nl + 1
            continue
        if ch == "/" and nxt == "*":
            end = sql.find("*/", i + 2)
            if end == -1:
                return True
            i = end + 2
            continue
        if ch == ";":
            return True
        i += 1
    return False


def execute_select(
    db: sqlite3.Connection | str | Path,
    sql: str,
    *,
    timeout_s: float = 2.0,
) -> Tuple[Optional[List[Tuple[Any, ...]]], Optional[str]]:
    """Execute a single read-only SELECT with a wall-clock guard."""
    text = str(sql or "").strip()
    if not text:
        return None, "empty_sql"
    if not re.match(r"^(SELECT|WITH)\b", text, re.IGNORECASE):
        return None, "not_select"
    # Reject multiple statements (semicolons inside string literals are fine;
    # strip one trailing semicolon first).
    check = text.rstrip(";").strip()
    if _has_unquoted_semicolon(check):
        return None, "multiple_statements"
    conn = db if isinstance(db, sqlite3.Connection) else open_readonly(db)
    close = conn if not isinstance(db, sqlite3.Connection) else None
    deadline = time.perf_counter() + timeout_s
    if close is not None:
        close.set_progress_handler(lambda: 1 if time.perf_counter() > deadline else 0, 1000)
    try:
        cur = conn.execute(check)
        rows = cur.fetchall()
        return [tuple(r) for r in rows], None
    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc).lower():
            return None, "query_timeout"
        return None, f"sqlite_error: {exc}"
    except sqlite3.Error as exc:
        return None, f"sqlite_error: {exc}"
    finally:
        if close is not None:
            close.set_progress_handler(None, 0)
            close.close()
        else:
            conn.set_progress_handler(None, 0)


class SemanticGuardOracle:
    """Monotonic QueryIR oracle: 0.00 / 0.25 / 0.60 / 1.00."""

    def __init__(self, layer: SemanticLayer, *, timeout_s: float = 2.0) -> None:
        self.layer = layer
        self.timeout_s = float(timeout_s)

    def score(
        self,
        question: str,
        raw_ir: Any,
        db: sqlite3.Connection | str | Path,
        *,
        execute: bool = True,
    ) -> SemanticGuardResult:
        t0 = time.perf_counter()
        # 0.00 -- invalid JSON / empty output
        if raw_ir is None:
            return self._result(
                0.0,
                "invalid_output",
                ["empty_output"],
                t0,
                error="empty QueryIR output",
            )
        if isinstance(raw_ir, (bytes, bytearray)):
            raw_ir = raw_ir.decode("utf-8", errors="replace")
        if isinstance(raw_ir, str):
            text = raw_ir.strip()
            if not text:
                return self._result(
                    0.0, "invalid_output", ["empty_output"], t0, error="empty QueryIR output"
                )
            try:
                ir = json.loads(text)
            except Exception as exc:
                return self._result(
                    0.0,
                    "invalid_json",
                    ["invalid_json"],
                    t0,
                    error=f"invalid JSON: {exc}",
                )
        else:
            ir = raw_ir
        if not isinstance(ir, Mapping):
            return self._result(
                0.0,
                "invalid_output",
                ["invalid_ir_type"],
                t0,
                error="QueryIR must be a JSON object",
            )
        ir_dict = dict(ir)

        # 0.25 -- semantic validation errors
        issues = validate_ir_detailed(ir_dict, self.layer)
        if issues:
            blames = [i.blame_id for i in issues]
            return self._result(
                0.25,
                "semantic_error",
                blames,
                t0,
                ir=ir_dict,
                error="; ".join(i.message for i in issues),
            )

        # Compile (catches join reachability/ambiguity).
        try:
            sql = compile_ir_to_sql(ir_dict, self.layer)
        except SemanticSQLError as exc:
            return self._result(
                0.25,
                "compile_error",
                list(exc.blame_ids) or ["compile_error"],
                t0,
                ir=ir_dict,
                error=str(exc),
            )

        # 0.60 -- grounding/intent lint failures
        findings = run_lints(question, ir_dict, self.layer)
        if findings:
            blames = [f.blame_id for f in findings]
            return self._result(
                0.60,
                "lint_error",
                blames,
                t0,
                ir=ir_dict,
                sql=sql,
                error="; ".join(f.message for f in findings),
            )

        if not execute:
            return self._result(1.00, "ok", [], t0, ir=ir_dict, sql=sql, exec_ok=False)

        # 0.60 -- SQLite runtime or empty result
        rows, err = execute_select(db, sql, timeout_s=self.timeout_s)
        if err is not None or rows is None:
            code = "empty_result" if err in ("empty_result",) else "sqlite_runtime_error"
            return self._result(
                0.60,
                "runtime_error",
                [code],
                t0,
                ir=ir_dict,
                sql=sql,
                exec_ok=False,
                error=err or "execution failed",
            )
        if len(rows) == 0:
            return self._result(
                0.60,
                "empty_result",
                ["empty_result"],
                t0,
                ir=ir_dict,
                sql=sql,
                exec_ok=True,
                rows=rows,
                error="query returned zero rows",
            )
        return self._result(
            1.00,
            "ok",
            [],
            t0,
            ir=ir_dict,
            sql=sql,
            exec_ok=True,
            rows=rows,
        )

    def _result(
        self,
        rank: float,
        status: str,
        blame_ids: Sequence[str],
        t0: float,
        *,
        ir: Optional[Dict[str, Any]] = None,
        sql: Optional[str] = None,
        exec_ok: bool = False,
        rows: Optional[List[Tuple[Any, ...]]] = None,
        error: Optional[str] = None,
    ) -> SemanticGuardResult:
        blames = list(blame_ids)
        hints = [repair_hint_for_blame(b, self.layer) for b in blames]
        return SemanticGuardResult(
            rank=round(float(rank), 2),
            status=status,
            blame_ids=blames,
            repair_hints=hints,
            ir=ir,
            sql=sql,
            exec_ok=exec_ok,
            rows=list(rows or []),
            row_count=len(rows or []),
            error=error,
            wall_s=time.perf_counter() - t0,
        )


@dataclass
class RawSQLResult:
    rank: float
    status: str
    sql: Optional[str] = None
    exec_ok: bool = False
    rows: List[Tuple[Any, ...]] = field(default_factory=list)
    row_count: int = 0
    error: Optional[str] = None
    blame_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "status": self.status,
            "sql": self.sql,
            "exec_ok": self.exec_ok,
            "row_count": self.row_count,
            "error": self.error,
            "blame_ids": list(self.blame_ids),
        }


def extract_sql(raw_text: str) -> str:
    text = str(raw_text or "").strip()
    fence = re.search(r"```(?:sql)?\s*\n(.*?)```", text, re.S | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    else:
        # Strip a possible leading prose line and take from first SELECT/WITH.
        m = re.search(r"\b(SELECT|WITH)\b", text, re.IGNORECASE)
        if m:
            text = text[m.start() :]
    text = text.strip()
    # Keep only first statement terminated by semicolon.
    if ";" in text:
        text = text.split(";", 1)[0].strip() + ";"
    return text.rstrip(";").strip()


def score_raw_sql(
    question: str, raw_sql: str, db: sqlite3.Connection | str | Path, *, timeout_s: float = 2.0
) -> RawSQLResult:
    sql = extract_sql(raw_sql)
    if not sql:
        return RawSQLResult(0.0, "invalid_output", blame_ids=["empty_sql"], error="no SQL")
    rows, err = execute_select(db, sql, timeout_s=timeout_s)
    if err is not None or rows is None:
        code = "sqlite_runtime_error"
        if err == "not_select":
            code = "not_select"
        return RawSQLResult(
            0.60,
            "runtime_error",
            sql=sql,
            blame_ids=[code],
            error=err or "execution failed",
        )
    if len(rows) == 0:
        return RawSQLResult(
            0.60,
            "empty_result",
            sql=sql,
            exec_ok=True,
            rows=rows,
            blame_ids=["empty_result"],
            error="query returned zero rows",
        )
    return RawSQLResult(1.00, "ok", sql=sql, exec_ok=True, rows=rows, row_count=len(rows))


# ---------------------------------------------------------------------------
# Rollback state (rollback_on_regress)
# ---------------------------------------------------------------------------


class RankRollback:
    """Keep the highest-rank candidate; ties preserve the incumbent."""

    def __init__(self) -> None:
        self.best_rank: float = -1.0
        self.best_payload: Any = None
        self.rollbacks_fired: int = 0

    def consider(self, rank: float, payload: Any) -> bool:
        rank = round(float(rank), 2)
        if self.best_rank < 0.0 or rank > self.best_rank:
            self.best_rank = rank
            self.best_payload = payload
            return True
        self.rollbacks_fired += 1
        return False


# ---------------------------------------------------------------------------
# Prompt / GBNF generation
# ---------------------------------------------------------------------------


def format_schema_ddl(layer: SemanticLayer) -> str:
    lines: List[str] = []
    for table in layer.tables.values():
        col_parts = []
        for col in table.columns:
            part = f"{col.name} {col.type}"
            if col.primary_key:
                part += " PRIMARY KEY"
            if col.enum_values:
                part += " ENUM(" + ", ".join(col.enum_values) + ")"
            col_parts.append(part)
        lines.append(f"TABLE {table.name}(" + ", ".join(col_parts) + ")")
    for fk in layer.foreign_keys:
        lines.append(
            f"FK {fk.left_table}.{fk.left_column} -> {fk.right_table}.{fk.right_column}"
        )
    return "\n".join(lines)


def format_semantic_layer_prompt(layer: SemanticLayer) -> str:
    """Compact neutral schema/metric-layer text for the model.

    QueryIR only references declared metric/dimension names, so tables and FK
    edges are omitted (the compiler resolves joins deterministically).  Names,
    types, neutral descriptions and enum values are kept in full -- never
    truncated.  No per-question aliases or benchmark-specific hints are added.
    """
    lines: List[str] = []
    lines.append(f"SCHEMA: {layer.name}")
    lines.append("METRICS (exact name: neutral description):")
    for metric in layer.metrics.values():
        lines.append(f"- {metric.name}: {metric.description}")
    lines.append("DIMENSIONS (exact name type; neutral description; enum values if any):")
    for dim in layer.dimensions.values():
        enum_txt = (
            f"; enum={{{', '.join(dim.enum_values)}}}" if dim.enum_values else ""
        )
        lines.append(f"- {dim.name} {dim.type}; {dim.description}{enum_txt}")
    return "\n".join(lines)


# One-shot format illustration on a completely unrelated toy schema.  None of
# these identifiers occurs in any benchmark schema/table/column/metric/dimension;
# it teaches structural mapping only (subject -> metrics, grouping -> dimensions,
# predicate -> typed filter), never a benchmark answer or alias.
QUERYIR_FEWSHOT_TOY = (
    "TOY FORMAT EXAMPLE (unrelated schema; format only):\n"
    "metrics: loans_total (sum of loans), patron_count (distinct patrons)\n"
    "dimensions: shelf_code str, active_patron_flag bool, loan_date date\n"
    "Q: What is patron_count by shelf_code for active_patron_flag true?\n"
    'J: {"metrics":["patron_count"],"dimensions":["shelf_code"],'
    '"filters":[{"field":"active_patron_flag","op":"=","value":true}],'
    '"order_by":[],"limit":null,"having":[]}\n'
    "Q: What is patron_count for shelf_code A1 and active_patron_flag true?\n"
    'J: {"metrics":["patron_count"],"dimensions":[],'
    '"filters":[{"field":"shelf_code","op":"=","value":"A1"},'
    '{"field":"active_patron_flag","op":"=","value":true}],'
    '"order_by":[],"limit":null,"having":[]}\n'
    "Q: Return the top 3 shelf_code rows by patron_count.\n"
    'J: {"metrics":["patron_count"],"dimensions":["shelf_code"],'
    '"filters":[],"order_by":[{"field":"patron_count","dir":"DESC"}],'
    '"limit":3,"having":[]}\n'
    "Q: Return the bottom 3 shelf_code rows by patron_count.\n"
    'J: {"metrics":["patron_count"],"dimensions":["shelf_code"],'
    '"filters":[],"order_by":[{"field":"patron_count","dir":"ASC"}],'
    '"limit":3,"having":[]}'
)


def build_queryir_prompt(layer: SemanticLayer, question: str, *, gbnf: Optional[str] = None) -> str:
    header = (
        "Translate the business question into one compact closed-world QueryIR JSON object "
        "for the Semantic-BI metric layer below. Use only declared metric and dimension names; "
        "never invent names or SQL/prose/markdown. Key order: "
        '{"metrics":[...],"dimensions":[...],"filters":[...],"order_by":[...],"limit":...,"having":[...]}.\n'
        "Rules:\n"
        "- metrics: exact listed metric answering the question (if a listed name appears literally, "
        "copy it verbatim); one metric.\n"
        "- dimensions: Leave 'dimensions': [] empty unless the question explicitly asks for a "
        "breakdown using grouping words like 'by', 'per', 'for each', 'each', or "
        "'top/bottom N by <dim>'. If the question asks for a metric for a specific filter "
        "(e.g. 'for Germany'), put it in 'filters' and leave 'dimensions': [].\n"
        "- filters: predicates only (equals/excluding/before/after/at least/at most/threshold); "
        "a field used in a predicate lives in 'filters' only.\n"
        "- typed filter values: int/float JSON number; bool true/false; date quoted YYYY-MM-DD; "
        "str quoted string. ops: =, !=, <, <=, >, >=, IN, LIKE, BETWEEN; sort dir ASC/DESC.\n"
        "- top N/highest/most/bottom N/lowest/least: MUST set order_by "
        '[{"field":<metric or dimension>,"dir":"ASC" or "DESC"}] (DESC top/highest/most; '
        "ASC bottom/lowest/least) and limit when N is given.\n"
        "- ground years/quoted values/numeric thresholds in filters/having.\n\n"
    )
    return (
        header
        + QUERYIR_FEWSHOT_TOY
        + "\n\n"
        + format_semantic_layer_prompt(layer)
        + "\n\nQUESTION: "
        + question
        + "\nJSON:"
    )


def build_queryir_repair_prompt(
    layer: SemanticLayer,
    question: str,
    blame_ids: Sequence[str],
    hints: Sequence[str],
) -> str:
    """Build a diagnostic retry prompt without echoing the prior failing JSON.

    The previous attempt's output is intentionally omitted: placing it right
    before the completion marker primes small models to copy it verbatim.
    """
    base = build_queryir_prompt(layer, question)
    lines = ["The previous query attempt had a validation error:"]
    if blame_ids:
        for blame, hint in zip(blame_ids, hints):
            lines.append(f"Error: {blame}")
            lines.append(f"Correction guidance: {hint}")
    else:
        lines.append("Error: validation_error")
        lines.append("Correction guidance: satisfy every QueryIR rule above.")
    diagnostic = (
        "\n".join(lines)
        + "\n\nGenerate the corrected QueryIR JSON adhering to the guidance above:\nJSON:"
    )
    if base.endswith("JSON:"):
        return base[: -len("JSON:")] + diagnostic
    return base + "\n" + diagnostic


def build_raw_sql_prompt(layer: SemanticLayer, question: str) -> str:
    return (
        "You write one SQLite SELECT query for the business question from the schema below. "
        "Use only the listed tables/columns and declared foreign-key join paths. "
        "Select grouped dimension columns first, then aggregate metric columns. "
        "For questions asking top N/highest/most/lowest/least, use ORDER BY (DESC for top/highest/most, "
        "ASC for bottom/lowest/least) and LIMIT when N is explicit. "
        "Return only one SQLite SELECT statement in a ```sql code block, no prose.\n\n"
        + format_schema_ddl(layer)
        + "\n\nQUESTION: "
        + question
        + "\nSQL:"
    )


def _gbnf_rule(name: str, alternatives: Sequence[str]) -> str:
    if not alternatives:
        raise ValueError(f"GBNF rule {name!r} has no alternatives")
    return f"{name} ::= " + " | ".join(alternatives)


def _json_lit_expr_parts() -> Tuple[str, str, str, str]:
    # GBNF character classes for compact JSON values.
    num = r"-?(0|[1-9][0-9]*)(\.[0-9]+)?"
    return num, "null", "true", "false"


def build_queryir_gbnf(layer: SemanticLayer) -> str:
    """Dynamic per-schema, field-type-conditioned GBNF for QueryIR JSON.

    * Enumerates legal metric/dimension names, operators and sort dirs.
    * Fixes the top-level and entry key order for deterministic decoding.
    * Dispatches filter entries by the selected dimension's declared type:
      str -> quoted JSON string, int -> JSON integer, float -> JSON number,
      date -> quoted ISO YYYY-MM-DD, bool -> true/false.  Operators are
      restricted to the same legal families as ``validate_ir_detailed``.
    * Allows a sole union_all metric (or 1-2 non-union metrics), forbidding
      invalid union_all + non-union metric mixes in the grammar itself.
    """
    from onb_swarm.gbnf import gbnf_json_string_literal, gbnf_literal

    def qlit(value: str) -> str:
        return gbnf_json_string_literal(value)

    dims_by_type: Dict[str, List[str]] = {
        "str": [],
        "int": [],
        "float": [],
        "date": [],
        "bool": [],
    }
    for dim in layer.dimensions.values():
        dims_by_type[dim.type].append(dim.name)

    all_metrics = list(layer.metrics.values())
    union_metrics = [m.name for m in all_metrics if m.family == "union_all"]
    nonunion_metrics = [m.name for m in all_metrics if m.family != "union_all"]
    metric_lits = [qlit(m) for m in layer.metrics]
    dim_lits = [qlit(d) for d in layer.dimensions]
    having_op_lits = [qlit(op) for op in HAVING_OPS]
    dir_lits = [qlit(d) for d in ("ASC", "DESC")]

    lines: List[str] = []
    lines.append(_gbnf_rule("metric-name", metric_lits))
    if union_metrics:
        lines.append(_gbnf_rule("nonunion-metric-name", [qlit(m) for m in nonunion_metrics]))
        lines.append(_gbnf_rule("union-metric-name", [qlit(m) for m in union_metrics]))
    lines.append(_gbnf_rule("dim-name", dim_lits))
    lines.append(_gbnf_rule("order-field", metric_lits + dim_lits))
    lines.append(_gbnf_rule("having-op", having_op_lits))
    lines.append(_gbnf_rule("sort-dir", dir_lits))

    # Operators grouped by legal value family.
    lines.append(_gbnf_rule("op-eq", [qlit("="), qlit("!=")]))
    lines.append(_gbnf_rule("op-cmp", [qlit("<"), qlit("<="), qlit(">"), qlit(">=")]))
    lines.append(_gbnf_rule("op-in", [qlit("IN")]))
    lines.append(_gbnf_rule("op-like", [qlit("LIKE")]))
    lines.append(_gbnf_rule("op-between", [qlit("BETWEEN")]))

    # Typed scalar literal rules.
    lines.append('int-val ::= "-"? [0-9]+')
    lines.append('num-val ::= "-"? [0-9]+ ("." [0-9]+)?')
    lines.append(
        'date-val ::= "\\"" [0-9] [0-9] [0-9] [0-9] "-" [0-9] [0-9] "-" [0-9] [0-9] "\\""'
    )
    lines.append('bool-val ::= "true" | "false"')
    lines.append('str-val ::= "\\"" ([^"\\\\] | "\\\\" ["\\\\/bfnrt])* "\\""')

    # Per-type non-empty arrays (for IN / BETWEEN).
    for tname, elem in (
        ("str", "str-val"),
        ("int", "int-val"),
        ("float", "num-val"),
        ("date", "date-val"),
        ("bool", "bool-val"),
    ):
        lines.append(
            f'val-{tname}-list ::= "[" {elem} "]" | "[" {elem} "," {elem} "]" '
            f'| "[" {elem} "," {elem} "," {elem} "]"'
        )
    for tname, elem in (("int", "int-val"), ("float", "num-val"), ("date", "date-val")):
        lines.append(f'val-{tname}-between ::= "[" {elem} "," {elem} "]"')

    # Filter entries typed by dimension field; each entry embeds the field
    # literal group, matching op group and matching typed value rule.
    def entry_rule(name: str, field_rule: str, op_rule: str, value_rule: str) -> str:
        pieces: List[str] = [
            gbnf_literal('{"field":'),
            field_rule,
            gbnf_literal(',"op":'),
            op_rule,
            gbnf_literal(',"value":'),
            value_rule,
            gbnf_literal("}"),
        ]
        return name + " ::= " + " ".join(pieces)

    filter_entry_rules: List[str] = []
    for tname in ("str", "int", "float", "date", "bool"):
        names = dims_by_type[tname]
        if not names:
            continue
        field_rule = f"dim-{tname}"
        lines.append(_gbnf_rule(field_rule, [qlit(n) for n in names]))
        val_rule = "num-val" if tname == "float" else f"{tname}-val"
        suffix = "val-" + tname
        # equality / inequality
        rname = f"filter-entry-{tname}-eq"
        lines.append(entry_rule(rname, field_rule, "op-eq", val_rule))
        filter_entry_rules.append(rname)
        # IN
        rname = f"filter-entry-{tname}-in"
        lines.append(entry_rule(rname, field_rule, "op-in", f"{suffix}-list"))
        filter_entry_rules.append(rname)
        if tname == "str":
            rname = "filter-entry-str-like"
            lines.append(entry_rule(rname, field_rule, "op-like", val_rule))
            filter_entry_rules.append(rname)
        if tname in ("int", "float", "date"):
            rname = f"filter-entry-{tname}-cmp"
            lines.append(entry_rule(rname, field_rule, "op-cmp", val_rule))
            filter_entry_rules.append(rname)
            rname = f"filter-entry-{tname}-between"
            lines.append(entry_rule(rname, field_rule, "op-between", f"{suffix}-between"))
            filter_entry_rules.append(rname)
    lines.append(_gbnf_rule("filter-entry", filter_entry_rules))

    # Metric lists: a sole union_all metric is legal; multi-metric lists may
    # contain only non-union metrics (forbids union + non-union mixes).
    if union_metrics:
        lines.append(
            'metric-list ::= "[" metric-name "]" | "[" nonunion-metric-name "," '
            'nonunion-metric-name "]"'
        )
    else:
        lines.append(
            'metric-list ::= "[" metric-name "]" | "[" metric-name "," metric-name "]"'
        )
    lines.append('dim-list ::= "[]" | "[" dim-name "]" | "[" dim-name "," dim-name "]"')
    lines.append('order-list ::= "[]" | "[" order-by-entry "]"')
    lines.append('having-list ::= "[]" | "[" having-entry "]"')

    # Other entries with ordered keys.
    def keyed_entry(name: str, parts: Sequence[Tuple[str, str]]) -> str:
        pieces: List[str] = [gbnf_literal("{")]
        for i, (key, rule) in enumerate(parts):
            if i:
                pieces.append(gbnf_literal(","))
            pieces.append(gbnf_literal(json.dumps(key) + ":"))
            pieces.append(rule)
        pieces.append(gbnf_literal("}"))
        return name + " ::= " + " ".join(pieces)

    lines.append(keyed_entry("order-by-entry", [("field", "order-field"), ("dir", "sort-dir")]))
    lines.append('having-num ::= num-val')
    lines.append('having-arr2 ::= "[" num-val "," num-val "]"')
    lines.append("having-value ::= having-num | having-arr2")
    lines.append(
        keyed_entry(
            "having-entry",
            [("metric", "metric-name"), ("op", "having-op"), ("value", "having-value")],
        )
    )
    lines.append(
        'filter-list ::= "[]" | "[" filter-entry "]" | "[" filter-entry "," filter-entry "]" '
        '| "[" filter-entry "," filter-entry "," filter-entry "]"'
    )
    lines.append('limit-val ::= "null" | [1-9] [0-9]?')

    root_parts = [
        gbnf_literal('{"metrics":'),
        "metric-list",
        gbnf_literal(',"dimensions":'),
        "dim-list",
        gbnf_literal(',"filters":'),
        "filter-list",
        gbnf_literal(',"order_by":'),
        "order-list",
        gbnf_literal(',"limit":'),
        "limit-val",
        gbnf_literal(',"having":'),
        "having-list",
        gbnf_literal("}"),
    ]
    lines.insert(0, "root ::= " + " ".join(root_parts))
    return "\n".join(lines) + "\n"


__all__ = [
    "VALID_COLUMN_TYPES",
    "VALID_AGGS",
    "TOP_LEVEL_IR_KEYS",
    "FILTER_OPS",
    "HAVING_OPS",
    "RANK_VALUES",
    "EXPRESSIVITY_LIMITS",
    "Column",
    "Table",
    "ForeignKey",
    "Dimension",
    "MetricComponent",
    "UnionBranch",
    "Metric",
    "SemanticLayer",
    "ValidationIssue",
    "LintFinding",
    "SemanticSQLError",
    "IRValidationError",
    "CompileError",
    "SemanticGuardResult",
    "SemanticGuardOracle",
    "RawSQLResult",
    "RankRollback",
    "validate_ir",
    "validate_ir_detailed",
    "compile_ir_to_sql",
    "run_lints",
    "extract_numeric_mentions",
    "repair_hint_for_blame",
    "quote_ident",
    "sql_literal",
    "canonical_rows",
    "rows_equal",
    "open_readonly",
    "execute_select",
    "extract_sql",
    "score_raw_sql",
    "format_schema_ddl",
    "format_semantic_layer_prompt",
    "QUERYIR_FEWSHOT_TOY",
    "build_queryir_prompt",
    "build_queryir_repair_prompt",
    "build_raw_sql_prompt",
    "build_queryir_gbnf",
    "extract_ir_regex",
]


def extract_ir_regex(question: str, layer: SemanticLayer) -> Optional[Dict[str, Any]]:
    """Fair rule-based keyword/regex baseline (Arm R).

    Uses only the question text and the schema-level :class:`SemanticLayer`
    (never gold metadata).  It performs surface token/substring matching
    against declared metric/dimension names, enum values and standard SQL
    keyword patterns (top N, average/total/count, by X, where/year/=/>/<).
    """
    q = str(question or "")
    ql = q.lower()
    q_tokens = re.findall(r"[a-z0-9_]+", ql)

    def norm_name(name: str) -> str:
        return name.replace("_", " ").lower()

    # Best metric by longest exact substring match of a name (space or underscore).
    metric_scores: List[Tuple[int, str]] = []
    for mname in layer.metrics:
        for cand in (mname.lower(), norm_name(mname)):
            if re.search(r"(?<![a-z0-9_])" + re.escape(cand) + r"(?![a-z0-9_])", ql):
                metric_scores.append((len(cand) + 100, mname))
                break
    # Keyword fallbacks only if no name matched or stronger ranking.
    metric_keyword_map = {
        "average": ["avg_"],
        "avg": ["avg_"],
        "mean": ["avg_"],
        "total": ["total_", "gross_", "sum_"],
        "sum": ["total_", "sum_", "gross_"],
        "count": ["count", "_count"],
        "number of": ["_count", "count"],
        "revenue": ["revenue", "sales"],
        "refund": ["refund"],
        "rate": ["rate"],
        "most": ["_count", "total_", "revenue"],
        "highest": ["revenue", "total_", "value"],
        "lowest": ["revenue", "total_", "value"],
    }
    if not metric_scores:
        for kw, prefixes in metric_keyword_map.items():
            if kw in ql:
                for mname in layer.metrics:
                    if any(p in mname.lower() for p in prefixes):
                        metric_scores.append((len(kw), mname))
                if metric_scores:
                    break
    metric_scores.sort(key=lambda x: (-x[0], x[1]))
    metrics = [metric_scores[0][1]] if metric_scores else []

    # Dimensions: exact name matches; else enum-value matches; else "by X" noun.
    dim_scores: List[Tuple[int, str]] = []
    for dname in layer.dimensions:
        for cand in (dname.lower(), norm_name(dname)):
            if re.search(r"(?<![a-z0-9_])" + re.escape(cand) + r"(?![a-z0-9_])", ql):
                dim_scores.append((len(cand) + 100, dname))
                break
    dim_scores.sort(key=lambda x: (-x[0], x[1]))
    dimensions: List[str] = []
    for _s, d in dim_scores[:2]:
        if d not in dimensions:
            dimensions.append(d)

    # "by X" / "per X" introduces a grouping dimension if a name matches nearby.
    for m in re.finditer(r"\b(?:by|per)\s+([a-z][a-z0-9_ ]{1,40})", ql):
        tail = m.group(1)
        for dname in layer.dimensions:
            for cand in (dname.lower(), norm_name(dname)):
                if tail.startswith(cand) and dname not in dimensions:
                    dimensions.append(dname)
                    break

    # Enum value matching for filters.
    enum_dim_matches: List[Tuple[str, str]] = []
    for dname, dim in layer.dimensions.items():
        for value in dim.enum_values:
            if re.search(r"(?<![a-z0-9_])" + re.escape(value.lower()) + r"(?![a-z0-9_])", ql):
                enum_dim_matches.append((dname, value))
    # Prefer a dimension already selected or mentioned in question, dedupe.
    filters: List[Dict[str, Any]] = []
    for dname, value in enum_dim_matches:
        if any(f["field"] == dname for f in filters):
            continue
        # Determine operator context around the enum value.
        pos = ql.lower().find(value.lower())
        before = ql[max(0, pos - 30) : pos]
        op = "="
        if re.search(r"\b(excluding|except|other than|not|non-)\s*$", before.strip()):
            op = "!="
        elif re.search(r"\b(not|except|excluding)\b", before):
            op = "!="
        filters.append({"field": dname, "op": op, "value": value})
        if len(filters) >= 2:
            break

    # Numeric / year filters.
    year_match = re.search(r"\b(19\d{2}|20\d{2})\b", q)
    if year_match and not any("year" in f["field"] or "date" in f["field"] for f in filters):
        year = int(year_match.group(1))
        before = ql[max(0, year_match.start() - 30) : year_match.start()]
        after = ql[year_match.end() : year_match.end() + 20]
        # find a date/year-like dimension
        dim = None
        for dname in layer.dimensions:
            dl = dname.lower()
            if ("date" in dl or "year" in dl or "term" in dl) and dname not in [d for d in dimensions if False]:
                # Prefer a dimension whose name tokens appear near the year;
                # otherwise skip to avoid guessing wrong date distractor.
                dim = None
                if re.search(r"(19|20)\d{2}", q):
                    # fallback: choose a date/year dim only if mentioned in q
                    if dname.lower() in ql or norm_name(dname) in ql:
                        dim = dname
                        break
        if dim is None:
            for dname, d in layer.dimensions.items():
                if ("date" in dname.lower() or "year" in dname.lower()) and d.type in ("date", "int"):
                    if dname.lower() in ql or norm_name(dname) in ql:
                        dim = dname
                        break
        if dim is not None and not any(f["field"] == dim for f in filters):
            dim_obj = layer.dimensions[dim]
            if "before" in before:
                op = "<"
            elif "after" in before:
                op = ">"
            elif "since" in before:
                op = ">="
            elif "until" in before:
                op = "<="
            else:
                op = "="
            if dim_obj.type == "date":
                val = f"{year:04d}-01-01" if op != "=" else f"{year:04d}-01-01"
            else:
                val = year
            filters.append({"field": dim, "op": op, "value": val})

    # Ordering / limit patterns.
    order_by: List[Dict[str, str]] = []
    limit: Optional[int] = None
    top_m = re.search(r"\b(top|bottom)\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", ql)
    if top_m:
        word = top_m.group(1)
        raw_n = top_m.group(2)
        word_nums = {
            "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
            "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        }
        limit = int(raw_n) if raw_n.isdigit() else word_nums.get(raw_n, 5)
        direction = "DESC" if word == "top" else "ASC"
        field = metrics[0] if metrics else (dimensions[0] if dimensions else None)
        if field and field not in [o["field"] for o in order_by]:
            order_by.append({"field": field, "dir": direction})
    if not order_by:
        if re.search(r"\b(highest|largest|most)\b", ql) and not re.search(r"\bat most\b", ql):
            field = metrics[0] if metrics else (dimensions[0] if dimensions else None)
            if field:
                order_by.append({"field": field, "dir": "DESC"})
        elif re.search(r"\b(lowest|smallest|least|fewest)\b", ql):
            field = metrics[0] if metrics else (dimensions[0] if dimensions else None)
            if field:
                order_by.append({"field": field, "dir": "ASC"})
        elif re.search(r"\bbottom\b", ql):
            field = metrics[0] if metrics else (dimensions[0] if dimensions else None)
            if field:
                order_by.append({"field": field, "dir": "ASC"})

    # "at least/more than/at most/under" numeric threshold on a numeric dimension
    # mentioned in the question.
    if metrics or dimensions:
        for dname, dim in layer.dimensions.items():
            if dim.type not in ("int", "float"):
                continue
            if not (re.search(r"(?<![a-z0-9_])" + re.escape(dname.lower()) + r"(?![a-z0-9_])", ql) or norm_name(dname) in ql):
                continue
            m = re.search(r"\b(at least|more than|at most|under|over|greater than|less than)\s+(\d[\d,]*(?:\.\d+)?)", ql)
            if not m:
                continue
            phrase, raw_num = m.group(1), m.group(2).replace(",", "")
            op = {
                "at least": ">=",
                "more than": ">",
                "at most": "<=",
                "under": "<",
                "over": ">",
                "greater than": ">",
                "less than": "<",
            }[phrase]
            val = float(raw_num) if "." in raw_num else int(raw_num)
            filters.append({"field": dname, "op": op, "value": val})
            break

    ir: Dict[str, Any] = {
        "metrics": metrics,
        "dimensions": dimensions,
        "filters": filters,
        "order_by": order_by,
        "limit": limit,
        "having": [],
    }
    return ir
