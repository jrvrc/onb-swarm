"""Dataset audit, schema-disjoint splitting, and programmatic SQL mutations.

Source dataset: ``gretelai/synthetic_text_to_sql`` (Apache-2.0).  Nothing in
this module bundles dataset rows or model weights.  Splits are constructed
strictly by normalized table/schema signature so train, dev and held-out test
have zero shared schemas (and zero shared table-name signatures).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from onb_swarm.pipeline import mix_within_lengths, pure_label_microbatch_rate
from onb_swarm.sql_oracle import (
    SqlOracle,
    check_identifier_grounding,
    has_top_level_order_by,
    ordered_schema_tokens,
    sanity_gate,
    tokenize_sql,
)

DATASET_NAME = "gretelai/synthetic_text_to_sql"
DEFAULT_SEED = 20261227
DEFAULT_TARGETS: Dict[str, int] = {
    "train_proposer": 3500,
    "train_verifier_pairs": 3500,  # 1750 YES + 1750 NO
    "train_repairer": 1750,
    "dev_gate": 250,
    "test_eval": 200,
}
PRIMARY_SPLITS = (
    "train_proposer",
    "train_verifier",
    "train_repairer",
    "dev_gate",
    "test_eval",
)

AGGREGATE_MUTATIONS = {
    "COUNT": "SUM",
    "SUM": "AVG",
    "AVG": "MIN",
    "MIN": "MAX",
    "MAX": "COUNT",
}
COMPARISON_MUTATIONS = {
    "=": "!=",
    "!=": "=",
    "<>": "=",
    ">": "<=",
    "<": ">=",
    ">=": ">",
    "<=": "<",
}
CLAUSE_BOUNDARIES = frozenset(
    {"GROUP", "HAVING", "ORDER", "LIMIT", "OFFSET", "UNION", "INTERSECT", "EXCEPT", "WINDOW"}
)


# ---------------------------------------------------------------------------
# Raw loading
# ---------------------------------------------------------------------------


def download_parquet_paths(*, cache_dir: Optional[str] = None) -> Dict[str, str]:
    from huggingface_hub import hf_hub_download

    files = {
        "train": "synthetic_text_to_sql_train.snappy.parquet",
        "test": "synthetic_text_to_sql_test.snappy.parquet",
    }
    out: Dict[str, str] = {}
    for split, filename in files.items():
        out[split] = hf_hub_download(
            DATASET_NAME,
            filename,
            repo_type="dataset",
            cache_dir=cache_dir,
        )
    return out


def load_raw_rows(
    *,
    source: str = "both",
    cache_dir: Optional[str] = None,
    parquet_path: Optional[str] = None,
    max_rows: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load raw rows from the HF dataset (or a local parquet path)."""
    import pandas as pd  # type: ignore

    frames = []
    if parquet_path:
        df = pd.read_parquet(parquet_path)
        df = df.copy()
        df["source_split"] = "local"
        frames.append(df)
    else:
        paths = download_parquet_paths(cache_dir=cache_dir)
        if source == "both":
            wanted = ["train", "test"]
        elif source in ("train", "test"):
            wanted = [source]
        else:
            raise ValueError("source must be train, test, or both")
        for split in wanted:
            df = pd.read_parquet(paths[split]).copy()
            df["source_split"] = split
            frames.append(df)
    frame = pd.concat(frames, ignore_index=True)
    if max_rows is not None:
        frame = frame.head(int(max_rows))
    records: List[Dict[str, Any]] = []
    for row in frame.to_dict("records"):
        clean = {}
        for key, value in row.items():
            if value is None:
                clean[key] = None
            elif isinstance(value, float) and not math.isfinite(value):
                clean[key] = None
            else:
                clean[key] = value
        # Ensure string fields are plain Python strings for sqlite/subprocess.
        if clean.get("sql_context") is not None:
            clean["sql_context"] = str(clean["sql_context"])
        if clean.get("sql") is not None:
            clean["sql"] = str(clean["sql"])
        if clean.get("sql_prompt") is not None:
            clean["sql_prompt"] = str(clean["sql_prompt"])
        records.append(clean)
    return records


# ---------------------------------------------------------------------------
# Schema normalization + filtering
# ---------------------------------------------------------------------------


def schema_fingerprint(sql_context: str) -> Dict[str, Any]:
    """Normalized table/column fingerprint (ignores seed-row literals)."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(str(sql_context or ""))
        master = conn.execute(
            """
            SELECT type, name
              FROM sqlite_master
             WHERE type IN ('table', 'view')
               AND name NOT LIKE 'sqlite_%'
             ORDER BY lower(name)
            """
        ).fetchall()
        tables: List[Dict[str, Any]] = []
        table_names: List[str] = []
        columns_by_table: Dict[str, List[str]] = {}
        for kind, name in master:
            tname = str(name)
            tname_low = tname.casefold()
            quoted = '"' + tname.replace('"', '""') + '"'
            cols = conn.execute(f"PRAGMA table_info({quoted})").fetchall()
            col_payload = []
            col_names: List[str] = []
            for col in cols:
                cname = str(col[1])
                ctype = str(col[2] or "").strip().upper()
                col_names.append(cname)
                col_payload.append(
                    {
                        "name": cname.casefold(),
                        "type": ctype,
                        "notnull": int(col[3] or 0),
                        "pk": int(col[5] or 0),
                    }
                )
            tables.append(
                {
                    "type": str(kind),
                    "name": tname_low,
                    "columns": sorted(col_payload, key=lambda c: c["name"]),
                }
            )
            table_names.append(tname_low)
            columns_by_table[tname] = col_names
    finally:
        try:
            conn.close()
        except Exception:
            pass
    canonical_schema = json.dumps(
        sorted(tables, key=lambda t: (t["type"], t["name"])),
        sort_keys=True,
        separators=(",", ":"),
    )
    canonical_tables = json.dumps(sorted(set(table_names)), separators=(",", ":"))
    return {
        "schema_signature": hashlib.sha256(canonical_schema.encode("utf-8")).hexdigest(),
        "table_signature": hashlib.sha256(canonical_tables.encode("utf-8")).hexdigest(),
        "canonical_schema": canonical_schema,
        "canonical_tables": canonical_tables,
        "tables": table_names,
        "columns_by_table": columns_by_table,
        "ordered_schema_tokens": ordered_schema_tokens(sql_context),
    }


def _attach_schema_fields(row: Mapping[str, Any]) -> Dict[str, Any]:
    payload = dict(row)
    if payload.get("schema_signature") and payload.get("table_signature"):
        if "ordered_schema_tokens" not in payload:
            try:
                payload["ordered_schema_tokens"] = ordered_schema_tokens(
                    str(payload.get("sql_context", ""))
                )
            except Exception:
                payload["ordered_schema_tokens"] = []
        return payload
    fp = schema_fingerprint(str(payload.get("sql_context", "")))
    payload.update(fp)
    return payload


def audit_and_filter_rows(
    raw_rows: Sequence[Mapping[str, Any]],
    *,
    oracle: Optional[SqlOracle] = None,
    progress_every: int = 0,
    progress_prefix: str = "",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Filter raw rows to single-statement SELECT/WITH gold SQL that executes
    cleanly in ``:memory:`` and returns non-empty rows."""
    ora = oracle or SqlOracle()
    clean: List[Dict[str, Any]] = []
    gate_reasons: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    total = 0
    for row in raw_rows:
        total += 1
        if progress_every and total % int(progress_every) == 0:
            print(
                f"{progress_prefix}audited {total}/{len(raw_rows)} rows; "
                f"clean={len(clean)}",
                flush=True,
            )
        source_counts[str(row.get("source_split", "unknown"))] += 1
        sql = row.get("sql")
        context = row.get("sql_context")
        if not isinstance(sql, str) or not isinstance(context, str):
            gate_reasons["missing_sql_or_context"] += 1
            continue
        gate = sanity_gate(sql)
        if not gate.get("ok"):
            reason = str(gate.get("reason", "unsafe"))
            code = str(gate.get("code", "unknown"))
            gate_reasons[f"{reason}:{code.split(':')[0]}"] += 1
            continue
        verdict = ora.check({"sql": sql, "sql_context": context})
        status_counts[str(verdict.status)] += 1
        if verdict.status != "exec_ok":
            continue
        try:
            enriched = _attach_schema_fields(row)
        except Exception:
            gate_reasons["schema_fingerprint_error"] += 1
            continue
        enriched["oracle_status"] = verdict.status
        clean.append(enriched)
    stats = {
        "total_rows": int(total),
        "clean_executable_rows": int(len(clean)),
        "executable_yield_percent": round(
            100.0 * len(clean) / total, 4
        ) if total else 0.0,
        "gate_rejected_total": int(sum(gate_reasons.values())),
        "gate_reject_reasons": dict(sorted(gate_reasons.items())),
        "oracle_status_counts": dict(sorted(status_counts.items())),
        "source_split_counts": dict(sorted(source_counts.items())),
        "clean_unique_schema_signatures": len(
            {r["schema_signature"] for r in clean}
        ),
        "clean_unique_table_signatures": len(
            {r["table_signature"] for r in clean}
        ),
        "max_steps": int(ora.max_steps),
    }
    return clean, stats


# ---------------------------------------------------------------------------
# Schema-disjoint partitioning
# ---------------------------------------------------------------------------


def _group_by_table_signature(
    rows: Sequence[Mapping[str, Any]],
) -> List[List[Dict[str, Any]]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        enriched = _attach_schema_fields(row)
        key = str(enriched["table_signature"])
        groups.setdefault(key, []).append(enriched)
    # Deterministic group order before caller shuffles.
    out: List[List[Dict[str, Any]]] = []
    for key in sorted(groups):
        bucket = groups[key]
        bucket.sort(key=lambda r: (str(r.get("id", "")), str(r.get("sql", ""))))
        out.append(bucket)
    return out


def partition_schema_disjoint(
    rows: Sequence[Mapping[str, Any]],
    targets: Mapping[str, int],
    *,
    seed: int = DEFAULT_SEED,
) -> Dict[str, List[Dict[str, Any]]]:
    """Partition base rows into schema/table-signature disjoint splits.

    Each split takes at most one row per normalized table-signature group
    while unused groups remain, so all primary splits are pairwise disjoint in
    both ``table_signature`` and ``schema_signature``.  If fewer groups than
    target rows exist, leftover rows from a split's already-owned groups are
    used only within that same split (never across splits).
    """
    groups = _group_by_table_signature(rows)
    rng = random.Random(int(seed))
    rng.shuffle(groups)
    split_names = list(targets.keys())
    assigned: Dict[str, List[Dict[str, Any]]] = {name: [] for name in split_names}
    owned_groups: Dict[str, List[List[Dict[str, Any]]]] = {
        name: [] for name in split_names
    }
    # Reserve one row from fresh groups first (maximises schema coverage and
    # keeps all groups strictly disjoint).
    remaining_needed = {name: int(targets[name]) for name in split_names}
    for group in groups:
        if not any(v > 0 for v in remaining_needed.values()):
            break
        for name in split_names:
            if remaining_needed[name] <= 0:
                continue
            row = group[0]
            assigned[name].append(row)
            owned_groups[name].append(group)
            remaining_needed[name] -= 1
            # group is consumed by this split only; do not share its other rows
            break
    # Fallback: use extra rows from groups already owned by the split.
    for name in split_names:
        if remaining_needed[name] <= 0:
            continue
        for group in owned_groups[name]:
            for row in group[1:]:
                if remaining_needed[name] <= 0:
                    break
                assigned[name].append(row)
                remaining_needed[name] -= 1
            if remaining_needed[name] <= 0:
                break
        if remaining_needed[name] > 0:
            raise ValueError(
                f"not enough schema groups to reach split {name!r} target "
                f"{targets[name]} (short by {remaining_needed[name]})"
            )
    return assigned


def split_overlap_report(splits: Mapping[str, Sequence[Mapping[str, Any]]]) -> Dict[str, Any]:
    """Compute pairwise schema/table signature overlap counts across splits."""
    names = [n for n in PRIMARY_SPLITS if n in splits]
    sig_sets = {
        n: {str(r.get("schema_signature", "")) for r in splits[n]}
        for n in names
    }
    tbl_sets = {
        n: {str(r.get("table_signature", "")) for r in splits[n]}
        for n in names
    }
    pairwise: List[Dict[str, Any]] = []
    total_schema_overlap = 0
    total_table_overlap = 0
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            so = sorted(s for s in (sig_sets[a] & sig_sets[b]) if s)
            to = sorted(t for t in (tbl_sets[a] & tbl_sets[b]) if t)
            total_schema_overlap += len(so)
            total_table_overlap += len(to)
            pairwise.append(
                {
                    "split_a": a,
                    "split_b": b,
                    "shared_schema_signatures": len(so),
                    "shared_table_signatures": len(to),
                }
            )
    return {
        "splits_checked": names,
        "pairwise": pairwise,
        "total_shared_schema_signatures": int(total_schema_overlap),
        "total_shared_table_signatures": int(total_table_overlap),
        "zero_overlap": bool(total_schema_overlap == 0 and total_table_overlap == 0),
    }


# ---------------------------------------------------------------------------
# Programmatic SQL mutation generators
# ---------------------------------------------------------------------------


def _token_depths(tokens: Sequence[Any]) -> List[int]:
    depths: List[int] = []
    depth = 0
    for tok in tokens:
        if tok.kind == "punct" and tok.value == ")":
            depth = max(0, depth - 1)
        depths.append(depth)
        if tok.kind == "punct" and tok.value == "(":
            depth += 1
    return depths


def _replace_span(sql: str, start: int, end: int, replacement: str) -> str:
    return sql[:start] + replacement + sql[end:]


def _next_significant(tokens: Sequence[Any], idx: int) -> int:
    return idx + 1


def mutate_aggregate(sql: str, *, variant: int = 0) -> Optional[str]:
    tokens = tokenize_sql(sql)
    candidates: List[Tuple[int, Any, str]] = []
    for i, tok in enumerate(tokens[:-1]):
        if tok.kind == "word" and tok.upper in AGGREGATE_MUTATIONS:
            nxt = tokens[i + 1]
            if nxt.kind == "punct" and nxt.value == "(":
                candidates.append((i, tok, AGGREGATE_MUTATIONS[tok.upper]))
    if not candidates:
        return None
    _, tok, repl = candidates[variant % len(candidates)]
    return _replace_span(sql, tok.start, tok.end, repl)


def mutate_comparison(sql: str, *, variant: int = 0) -> Optional[str]:
    tokens = tokenize_sql(sql)
    candidates = [
        tok
        for tok in tokens
        if tok.kind == "op" and tok.value in COMPARISON_MUTATIONS
    ]
    if not candidates:
        return None
    tok = candidates[variant % len(candidates)]
    return _replace_span(sql, tok.start, tok.end, COMPARISON_MUTATIONS[tok.value])


def mutate_and_or(sql: str, *, variant: int = 0) -> Optional[str]:
    tokens = tokenize_sql(sql)
    candidates = [
        tok for tok in tokens if tok.kind == "word" and tok.upper in ("AND", "OR")
    ]
    if not candidates:
        return None
    tok = candidates[variant % len(candidates)]
    repl = "OR" if tok.upper == "AND" else "AND"
    return _replace_span(sql, tok.start, tok.end, repl)


def _find_clause_end(
    tokens: Sequence[Any],
    depths: Sequence[int],
    start_idx: int,
    *,
    stop_at_clause: bool = True,
) -> int:
    """Return token index of next top-level clause boundary or end."""
    base_depth = depths[start_idx] if start_idx < len(depths) else 0
    for j in range(start_idx + 1, len(tokens)):
        tok = tokens[j]
        if depths[j] != base_depth:
            continue
        if tok.kind == "semicolon":
            return j
        if stop_at_clause and tok.kind == "word" and tok.upper in CLAUSE_BOUNDARIES:
            return j
    return len(tokens)


def mutate_drop_where(sql: str, *, variant: int = 0) -> Optional[str]:
    tokens = tokenize_sql(sql)
    depths = _token_depths(tokens)
    wheres = [
        i
        for i, tok in enumerate(tokens)
        if depths[i] == 0 and tok.kind == "word" and tok.upper == "WHERE"
    ]
    if not wheres:
        return None
    idx = wheres[variant % len(wheres)]
    end_idx = _find_clause_end(tokens, depths, idx)
    end_pos = (
        tokens[end_idx].start if end_idx < len(tokens) else len(sql)
    )
    return (sql[: tokens[idx].start] + " " + sql[end_pos:]).strip()


def _identifier_after(tokens: Sequence[Any], idx: int) -> Optional[Any]:
    """Return identifier token after idx, handling ``table.col`` qualifiers."""
    j = idx + 1
    if j >= len(tokens):
        return None
    tok = tokens[j]
    if tok.kind not in ("word", "quoted"):
        return None
    if (
        j + 2 < len(tokens)
        and tokens[j + 1].kind == "op"
        and tokens[j + 1].value == "."
        and tokens[j + 2].kind in ("word", "quoted")
    ):
        return tokens[j + 2]
    return tok


def mutate_group_by(
    sql: str,
    schema_info: Mapping[str, Any] | None = None,
    *,
    variant: int = 0,
) -> Optional[str]:
    tokens = tokenize_sql(sql)
    depths = _token_depths(tokens)
    found: List[int] = []
    for i, tok in enumerate(tokens):
        if (
            depths[i] == 0
            and tok.kind == "word"
            and tok.upper == "GROUP"
            and i + 1 < len(tokens)
            and tokens[i + 1].kind == "word"
            and tokens[i + 1].upper == "BY"
        ):
            found.append(i)
    if not found:
        return None
    idx = found[variant % len(found)]
    cols = _schema_columns(schema_info)
    first_ident = _identifier_after(tokens, idx + 1)
    if first_ident is not None and cols:
        current = first_ident.value.casefold().strip('"`[]')
        for offset in range(1, len(cols) + 1):
            repl = cols[(variant + offset) % len(cols)]
            if repl.casefold() != current:
                return _replace_span(sql, first_ident.start, first_ident.end, repl)
    # Fallback: drop the whole GROUP BY clause.
    end_idx = _find_clause_end(tokens, depths, idx)
    end_pos = tokens[end_idx].start if end_idx < len(tokens) else len(sql)
    return (sql[: tokens[idx].start] + " " + sql[end_pos:]).strip()


def mutate_order_by(sql: str, *, variant: int = 0) -> Optional[str]:
    tokens = tokenize_sql(sql)
    depths = _token_depths(tokens)
    found: List[int] = []
    for i, tok in enumerate(tokens):
        if (
            depths[i] == 0
            and tok.kind == "word"
            and tok.upper == "ORDER"
            and i + 1 < len(tokens)
            and tokens[i + 1].kind == "word"
            and tokens[i + 1].upper == "BY"
        ):
            found.append(i)
    if not found:
        return None
    idx = found[variant % len(found)]
    end_idx = _find_clause_end(tokens, depths, idx)
    dir_idx = None
    for j in range(idx + 2, end_idx):
        if tokens[j].kind == "word" and tokens[j].upper in ("ASC", "DESC"):
            dir_idx = j
            break
    if dir_idx is not None:
        tok = tokens[dir_idx]
        repl = "DESC" if tok.upper == "ASC" else "ASC"
        return _replace_span(sql, tok.start, tok.end, repl)
    insert_at = tokens[end_idx].start if end_idx < len(tokens) else len(sql)
    # Insert before semicolon/end while preserving trailing whitespace.
    return (sql[:insert_at].rstrip() + " DESC " + sql[insert_at:]).strip()


def _schema_columns(schema_info: Mapping[str, Any] | None) -> List[str]:
    if not schema_info:
        return []
    cols: List[str] = []
    cols_by_table = schema_info.get("columns_by_table") or {}
    for table in sorted(cols_by_table, key=lambda x: str(x).casefold()):
        for col in cols_by_table[table] or []:
            if str(col) not in cols:
                cols.append(str(col))
    if not cols:
        for col in schema_info.get("columns") or []:
            if str(col) not in cols:
                cols.append(str(col))
    return cols


def mutate_swap_column(
    sql: str,
    schema_info: Mapping[str, Any] | None,
    *,
    occurrence: int = 0,
    replacement_offset: int = 1,
) -> Optional[str]:
    cols = _schema_columns(schema_info)
    if len(cols) < 2:
        return None
    col_lookup = {c.casefold() for c in cols}
    tokens = tokenize_sql(sql)
    candidates = [
        tok
        for tok in tokens
        if tok.kind in ("word", "quoted")
        and tok.value.casefold().strip('"`[]') in col_lookup
    ]
    if not candidates:
        return None
    tok = candidates[occurrence % len(candidates)]
    current = tok.value.casefold().strip('"`[]')
    # Find current index case-insensitively; choose a different schema column.
    ordered = sorted(cols, key=lambda c: c.casefold())
    cur_idx = next(
        (i for i, c in enumerate(ordered) if c.casefold() == current), 0
    )
    for step in range(1, len(ordered) + 1):
        repl = ordered[(cur_idx + replacement_offset + step - 1) % len(ordered)]
        if repl.casefold() != current:
            return _replace_span(sql, tok.start, tok.end, repl)
    return None


def mutate_wrong_table(
    sql: str,
    schema_info: Mapping[str, Any] | None = None,
    *,
    variant: int = 0,
    other_table: bool = False,
) -> Optional[str]:
    tokens = tokenize_sql(sql)
    candidates: List[Any] = []
    for i, tok in enumerate(tokens[:-1]):
        if tok.kind == "word" and tok.upper in ("FROM", "JOIN"):
            nxt = tokens[i + 1]
            if nxt.kind in ("word", "quoted"):
                candidates.append(nxt)
    if not candidates:
        return None
    tok = candidates[variant % len(candidates)]
    current = tok.value.casefold().strip('"`[]')
    existing_tables = list((schema_info or {}).get("tables") or [])
    repl = None
    if other_table and existing_tables:
        for table in sorted(existing_tables, key=lambda x: str(x).casefold()):
            if str(table).casefold() != current:
                repl = str(table)
                break
    if not repl:
        repl = f"missing_table_{variant + 1}"
    return _replace_span(sql, tok.start, tok.end, repl)


def mutate_syntax_break(sql: str, *, variant: int = 0) -> Optional[str]:
    tokens = tokenize_sql(sql)
    if variant % 2 == 0:
        for tok in tokens:
            if tok.kind == "word" and tok.upper == "FROM":
                return _replace_span(sql, tok.start, tok.end, "FORM")
    # Remove last closing parenthesis if present, otherwise corrupt SELECT.
    closing = [tok for tok in tokens if tok.kind == "punct" and tok.value == ")"]
    if closing:
        tok = closing[-1]
        return sql[: tok.start] + sql[tok.end :]
    for tok in tokens:
        if tok.kind == "word" and tok.upper == "SELECT":
            return _replace_span(sql, tok.start, tok.end, "SELEC")
    return None


def iter_verifier_mutations(
    sql: str,
    schema_info: Mapping[str, Any] | None,
) -> Iterator[Tuple[str, str]]:
    """Yield deterministic realistic hard-negative SQL mutations."""
    seen = {sql.strip()}
    for variant in range(3):
        for family, fn in (
            ("wrong_aggregate", lambda: mutate_aggregate(sql, variant=variant)),
            ("flipped_comparison", lambda: mutate_comparison(sql, variant=variant)),
            ("swapped_and_or", lambda: mutate_and_or(sql, variant=variant)),
            ("dropped_where", lambda: mutate_drop_where(sql, variant=variant)),
            (
                "wrong_group_by",
                lambda: mutate_group_by(sql, schema_info, variant=variant),
            ),
            ("wrong_order_direction", lambda: mutate_order_by(sql, variant=variant)),
        ):
            cand = fn()
            if cand and cand.strip() and cand.strip() not in seen:
                seen.add(cand.strip())
                yield family, cand.strip()
    cols = _schema_columns(schema_info)
    for occurrence in range(4):
        for offset in range(1, min(len(cols), 5)):
            cand = mutate_swap_column(
                sql,
                schema_info,
                occurrence=occurrence,
                replacement_offset=offset,
            )
            if cand and cand.strip() and cand.strip() not in seen:
                seen.add(cand.strip())
                yield "swapped_column", cand.strip()


def iter_repair_mutations(
    sql: str,
    schema_info: Mapping[str, Any] | None,
) -> Iterator[Tuple[str, str]]:
    """Yield broken SQL candidates that fail execution/blame in ``SqlOracle``."""
    seen = {sql.strip()}
    for variant in range(3):
        for family, fn in (
            (
                "wrong_column",
                lambda: mutate_swap_column(
                    sql, schema_info, occurrence=variant, replacement_offset=1
                ),
            ),
            (
                "wrong_table",
                lambda: mutate_wrong_table(
                    sql, schema_info, variant=variant, other_table=False
                ),
            ),
            (
                "flipped_comparison",
                lambda: mutate_comparison(sql, variant=variant),
            ),
            (
                "wrong_aggregate",
                lambda: mutate_aggregate(sql, variant=variant),
            ),
            ("dropped_where", lambda: mutate_drop_where(sql, variant=variant)),
            (
                "wrong_group_by",
                lambda: mutate_group_by(sql, schema_info, variant=variant),
            ),
            ("wrong_order_direction", lambda: mutate_order_by(sql, variant=variant)),
        ):
            cand = fn()
            if cand and cand.strip() and cand.strip() not in seen:
                seen.add(cand.strip())
                yield family, cand.strip()
    for variant in range(2):
        cand = mutate_syntax_break(sql, variant=variant)
        if cand and cand.strip() and cand.strip() not in seen:
            seen.add(cand.strip())
            yield "syntax_break", cand.strip()


# ---------------------------------------------------------------------------
# Prompt / role example builders
# ---------------------------------------------------------------------------


def _question(row: Mapping[str, Any]) -> str:
    return str(row.get("sql_prompt", row.get("question", ""))).strip()


def _context(row: Mapping[str, Any]) -> str:
    return str(row.get("sql_context", "")).strip()


def _gold_sql(row: Mapping[str, Any]) -> str:
    return str(row.get("sql", row.get("gold_sql", ""))).strip()


def _ordered_tokens_text(row: Mapping[str, Any]) -> str:
    tokens = row.get("ordered_schema_tokens")
    if not tokens:
        try:
            tokens = ordered_schema_tokens(_context(row))
        except Exception:
            tokens = []
    return ", ".join(str(t) for t in (tokens or []))


def build_proposer_prompt(
    row: Mapping[str, Any], *, include_ordered_schema_tokens: bool = True
) -> str:
    guidance = ""
    if include_ordered_schema_tokens:
        tokens = _ordered_tokens_text(row)
        if tokens:
            guidance = (
                "\nOrdered schema identifiers (use only these table/column names): "
                + tokens
                + "\n"
            )
    return (
        "You are a SQLite expert. Write one read-only SELECT or WITH query "
        "that answers the question using the provided schema and seed data.\n\n"
        f"Database (DDL + seed rows):\n{_context(row)}\n"
        f"{guidance}\n"
        f"Question: {_question(row)}\n\n"
        "Return only the SQL query, with no markdown fences or explanation."
    )


def build_verifier_prompt(row: Mapping[str, Any], candidate_sql: str) -> str:
    return (
        "You verify whether a SQLite query is correct for the question and schema. "
        "Answer only YES if it correctly answers the question, or NO otherwise.\n\n"
        f"Database (DDL + seed rows):\n{_context(row)}\n\n"
        f"Question: {_question(row)}\n\n"
        f"SQL query to verify:\n{str(candidate_sql).strip()}\n\n"
        "Answer YES or NO only."
    )


def build_repairer_prompt(
    row: Mapping[str, Any],
    broken_sql: str,
    error_or_blame: str,
) -> str:
    return (
        "You repair broken SQLite queries. Use the schema, question, and the "
        "exact SQLite error / Oracle blame feedback to return a corrected "
        "read-only SELECT or WITH query.\n\n"
        f"Database (DDL + seed rows):\n{_context(row)}\n\n"
        f"Question: {_question(row)}\n\n"
        f"Broken SQL:\n{str(broken_sql).strip()}\n\n"
        f"SQLite error / Oracle blame:\n{str(error_or_blame).strip()}\n\n"
        "Return only the corrected SQL query, with no markdown fences or explanation."
    )


def _base_prompt_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    gold = _gold_sql(row)
    return {
        "id": row.get("id"),
        "source_split": row.get("source_split"),
        "domain": row.get("domain"),
        "sql_complexity": row.get("sql_complexity"),
        "sql_task_type": row.get("sql_task_type"),
        "sql_context": _context(row),
        "question": _question(row),
        "gold_sql": gold,
        "prompt": build_proposer_prompt(row),
        "completion": gold,
        "schema_signature": row["schema_signature"],
        "table_signature": row["table_signature"],
        "schema_tables": list(row.get("tables") or []),
        "ordered_schema_tokens": list(row.get("ordered_schema_tokens") or []),
    }


def _negative_pair(
    row: Mapping[str, Any],
    *,
    oracle: SqlOracle,
    rng: random.Random,
) -> Optional[Dict[str, Any]]:
    gold = _gold_sql(row)
    context = _context(row)
    schema_info = {
        "columns_by_table": row.get("columns_by_table") or {},
        "columns": row.get("columns") or [],
        "tables": row.get("tables") or [],
    }
    candidates = list(iter_verifier_mutations(gold, schema_info))
    rng.shuffle(candidates)
    fallback: Optional[Tuple[str, str, Dict[str, Any]]] = None
    for family, cand_sql in candidates:
        gate = sanity_gate(cand_sql)
        if not gate.get("ok"):
            continue
        verdict = oracle.check({"sql": cand_sql, "sql_context": context})
        # Prefer realistic executable-but-wrong hard negatives.
        if verdict.status == "exec_ok":
            ex = oracle.offline_evaluate(cand_sql, gold, context)["ex"]
            if not ex:
                return {
                    "id": row.get("id"),
                    "source_split": row.get("source_split"),
                    "domain": row.get("domain"),
                    "sql_context": context,
                    "question": _question(row),
                    "candidate_sql": cand_sql,
                    "label": "NO",
                    "mutation": family,
                    "prompt": build_verifier_prompt(row, cand_sql),
                    "completion": "NO",
                    "oracle_status": verdict.status,
                    "schema_signature": row["schema_signature"],
                    "table_signature": row["table_signature"],
                }
        elif fallback is None and verdict.status in (
            "empty_result",
            "runtime_error",
        ):
            ex = oracle.offline_evaluate(cand_sql, gold, context)["ex"]
            if not ex:
                fallback = (family, cand_sql, {
                    "oracle_status": verdict.status,
                    "blame_ids": list(verdict.blame_ids),
                })
    if fallback is not None:
        family, cand_sql, extra = fallback
        return {
            "id": row.get("id"),
            "source_split": row.get("source_split"),
            "domain": row.get("domain"),
            "sql_context": context,
            "question": _question(row),
            "candidate_sql": cand_sql,
            "label": "NO",
            "mutation": family,
            "prompt": build_verifier_prompt(row, cand_sql),
            "completion": "NO",
            "schema_signature": row["schema_signature"],
            "table_signature": row["table_signature"],
            **extra,
        }
    return None


def build_verifier_pairs(
    rows: Sequence[Mapping[str, Any]],
    *,
    oracle: Optional[SqlOracle] = None,
    seed: int = DEFAULT_SEED,
    target_pairs: int = 3500,
    stop_when_target: bool = True,
) -> List[Dict[str, Any]]:
    """Create balanced YES/NO verifier pairs (50/50) and shuffle across lengths."""
    ora = oracle or SqlOracle()
    rng = random.Random(int(seed))
    pairs: List[Dict[str, Any]] = []
    for row in rows:
        if len(pairs) >= target_pairs and stop_when_target:
            break
        gold = _gold_sql(row)
        yes_row = {
            "id": row.get("id"),
            "source_split": row.get("source_split"),
            "domain": row.get("domain"),
            "sql_context": _context(row),
            "question": _question(row),
            "candidate_sql": gold,
            "label": "YES",
            "mutation": "gold",
            "prompt": build_verifier_prompt(row, gold),
            "completion": "YES",
            "oracle_status": "exec_ok",
            "schema_signature": row["schema_signature"],
            "table_signature": row["table_signature"],
        }
        neg = _negative_pair(row, oracle=ora, rng=rng)
        if neg is None:
            continue
        if len(pairs) + 2 > target_pairs and stop_when_target:
            break
        pairs.extend([yes_row, neg])
    rng.shuffle(pairs)
    return pairs


def build_repair_pairs(
    rows: Sequence[Mapping[str, Any]],
    *,
    oracle: Optional[SqlOracle] = None,
    seed: int = DEFAULT_SEED,
    target_pairs: int = 1750,
) -> List[Dict[str, Any]]:
    """Create ``(DDL + question + broken_SQL + error/blame) -> fixed SQL`` pairs."""
    ora = oracle or SqlOracle()
    rng = random.Random(int(seed))
    out: List[Dict[str, Any]] = []
    for row in rows:
        if len(out) >= target_pairs:
            break
        gold = _gold_sql(row)
        context = _context(row)
        schema_info = {
            "columns_by_table": row.get("columns_by_table") or {},
            "columns": row.get("columns") or [],
            "tables": row.get("tables") or [],
        }
        candidates = list(iter_repair_mutations(gold, schema_info))
        rng.shuffle(candidates)
        # Prefer runtime / empty-result / syntax feedback with actionable blame.
        chosen: Optional[Tuple[str, str, Any]] = None
        for family, cand_sql in candidates:
            verdict = ora.check({"sql": cand_sql, "sql_context": context})
            if verdict.status in ("runtime_error", "empty_result", "syntax_error"):
                chosen = (family, cand_sql, verdict)
                break
        if chosen is None:
            continue
        family, broken_sql, verdict = chosen
        error_text = str(
            verdict.feedback.get("error")
            or ", ".join(verdict.blame_ids)
            or verdict.status
        )
        out.append(
            {
                "id": row.get("id"),
                "source_split": row.get("source_split"),
                "domain": row.get("domain"),
                "sql_context": context,
                "question": _question(row),
                "broken_sql": broken_sql,
                "error_or_blame": error_text,
                "oracle_status": verdict.status,
                "blame_ids": list(verdict.blame_ids),
                "feedback": dict(verdict.feedback),
                "mutation": family,
                "fixed_sql": gold,
                "prompt": build_repairer_prompt(row, broken_sql, error_text),
                "completion": gold,
                "schema_signature": row["schema_signature"],
                "table_signature": row["table_signature"],
            }
        )
    rng.shuffle(out)
    return out


def build_role_splits(
    clean_rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    targets: Optional[Mapping[str, int]] = None,
    oracle: Optional[SqlOracle] = None,
    include_ordered_schema_tokens: bool = True,
) -> Dict[str, Any]:
    """Allocate schema-disjoint role datasets from clean executable rows."""
    cfg = dict(DEFAULT_TARGETS)
    if targets:
        cfg.update({str(k): int(v) for k, v in targets.items()})
    ora = oracle or SqlOracle()
    enriched_rows = [_attach_schema_fields(r) for r in clean_rows]
    groups = _group_by_table_signature(enriched_rows)
    rng = random.Random(int(seed))
    rng.shuffle(groups)

    used_group_ids: Set[int] = set()

    def next_fresh_row() -> Optional[Dict[str, Any]]:
        for gi, group in enumerate(groups):
            if gi in used_group_ids:
                continue
            used_group_ids.add(gi)
            return group[0]
        return None

    def take_rows(split_name: str, count: int) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        while len(out) < int(count):
            row = next_fresh_row()
            if row is None:
                break
            out.append(row)
        if len(out) < int(count):
            raise ValueError(
                f"not enough schema groups for split {split_name!r}: "
                f"wanted {count}, got {len(out)}"
            )
        return out

    # Held-out splits first so they are guaranteed unseen schemas.
    test_base = take_rows("test_eval", int(cfg["test_eval"]))
    dev_base = take_rows("dev_gate", int(cfg["dev_gate"]))
    proposer_base = take_rows("train_proposer", int(cfg["train_proposer"]))

    # Verifier: consume fresh groups until enough balanced pairs are produced.
    verifier_pairs_target = int(cfg["train_verifier_pairs"])
    if verifier_pairs_target % 2 != 0:
        raise ValueError("train_verifier_pairs must be even for 50/50 balance")
    verifier_rows: List[Dict[str, Any]] = []
    verifier_base_used = 0
    verifier_groups = 0
    while len(verifier_rows) < verifier_pairs_target:
        row = next_fresh_row()
        if row is None:
            raise ValueError(
                f"not enough schema groups for verifier pairs: got {len(verifier_rows)}/{verifier_pairs_target}"
            )
        verifier_groups += 1
        neg_rng = random.Random(int(seed) + 1009 + verifier_groups)
        neg = _negative_pair(row, oracle=ora, rng=neg_rng)
        if neg is None:
            continue
        gold = _gold_sql(row)
        yes_row = {
            "id": row.get("id"),
            "source_split": row.get("source_split"),
            "domain": row.get("domain"),
            "sql_context": _context(row),
            "question": _question(row),
            "candidate_sql": gold,
            "label": "YES",
            "mutation": "gold",
            "prompt": build_verifier_prompt(row, gold),
            "completion": "YES",
            "oracle_status": "exec_ok",
            "schema_signature": row["schema_signature"],
            "table_signature": row["table_signature"],
        }
        if len(verifier_rows) + 2 > verifier_pairs_target and verifier_rows:
            continue
        verifier_rows.extend([yes_row, neg])
        verifier_base_used += 1
    if len(verifier_rows) > verifier_pairs_target:
        verifier_rows = verifier_rows[:verifier_pairs_target]
    rng.shuffle(verifier_rows)

    # Repairer: consume fresh groups until enough broken->fixed pairs.
    repairer_target = int(cfg["train_repairer"])
    repairer_rows: List[Dict[str, Any]] = []
    repairer_groups = 0
    while len(repairer_rows) < repairer_target:
        row = next_fresh_row()
        if row is None:
            raise ValueError(
                f"not enough schema groups for repairer: got {len(repairer_rows)}/{repairer_target}"
            )
        repairer_groups += 1
        gold = _gold_sql(row)
        context = _context(row)
        schema_info = {
            "columns_by_table": row.get("columns_by_table") or {},
            "columns": row.get("columns") or [],
            "tables": row.get("tables") or [],
        }
        candidates = list(iter_repair_mutations(gold, schema_info))
        repair_rng = random.Random(int(seed) + 7919 + repairer_groups)
        repair_rng.shuffle(candidates)
        chosen = None
        for family, cand_sql in candidates:
            verdict = ora.check({"sql": cand_sql, "sql_context": context})
            if verdict.status in ("runtime_error", "empty_result", "syntax_error"):
                chosen = (family, cand_sql, verdict)
                break
        if chosen is None:
            continue
        family, broken_sql, verdict = chosen
        error_text = str(
            verdict.feedback.get("error")
            or ", ".join(verdict.blame_ids)
            or verdict.status
        )
        repairer_rows.append(
            {
                "id": row.get("id"),
                "source_split": row.get("source_split"),
                "domain": row.get("domain"),
                "sql_context": context,
                "question": _question(row),
                "broken_sql": broken_sql,
                "error_or_blame": error_text,
                "oracle_status": verdict.status,
                "blame_ids": list(verdict.blame_ids),
                "feedback": dict(verdict.feedback),
                "mutation": family,
                "fixed_sql": gold,
                "prompt": build_repairer_prompt(row, broken_sql, error_text),
                "completion": gold,
                "schema_signature": row["schema_signature"],
                "table_signature": row["table_signature"],
            }
        )
    rng.shuffle(repairer_rows)

    # Dev gate rows + held-out dev verifier calibration pairs (same dev schemas).
    dev_gate_rows = [_base_prompt_row(r) for r in dev_base]
    dev_verifier_rows: List[Dict[str, Any]] = []
    dev_neg_failures = 0
    for idx, row in enumerate(dev_base):
        dev_rng = random.Random(int(seed) + 2003 + idx)
        neg = _negative_pair(row, oracle=ora, rng=dev_rng)
        if neg is None:
            dev_neg_failures += 1
            continue
        gold = _gold_sql(row)
        yes_row = {
            "id": row.get("id"),
            "source_split": row.get("source_split"),
            "domain": row.get("domain"),
            "sql_context": _context(row),
            "question": _question(row),
            "candidate_sql": gold,
            "label": "YES",
            "mutation": "gold",
            "prompt": build_verifier_prompt(row, gold),
            "completion": "YES",
            "oracle_status": "exec_ok",
            "schema_signature": row["schema_signature"],
            "table_signature": row["table_signature"],
        }
        dev_verifier_rows.extend([yes_row, neg])
    rng.shuffle(dev_verifier_rows)

    test_rows = [_base_prompt_row(r) for r in test_base]
    proposer_rows = [_base_prompt_row(r) for r in proposer_base]
    rng.shuffle(proposer_rows)

    splits = {
        "train_proposer": proposer_rows,
        "train_verifier": verifier_rows,
        "train_repairer": repairer_rows,
        "dev_gate": dev_gate_rows,
        "dev_verifier": dev_verifier_rows,
        "test_eval": test_rows,
        "metadata": {
            "seed": int(seed),
            "targets": cfg,
            "verifier_base_groups_consumed": verifier_groups,
            "verifier_base_rows_used": verifier_base_used,
            "repairer_groups_consumed": repairer_groups,
            "dev_negative_failures": dev_neg_failures,
            "verifier_label_counts": dict(Counter(r["label"] for r in verifier_rows)),
            "verifier_mutation_counts": dict(
                Counter(r["mutation"] for r in verifier_rows if r["label"] == "NO")
            ),
            "repairer_mutation_counts": dict(
                Counter(r["mutation"] for r in repairer_rows)
            ),
            "repairer_status_counts": dict(
                Counter(r["oracle_status"] for r in repairer_rows)
            ),
        },
    }
    return splits


def summarize_splits(splits: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name in list(PRIMARY_SPLITS) + ["dev_verifier"]:
        rows = list(splits.get(name) or [])
        out[name] = {
            "rows": len(rows),
            "unique_schema_signatures": len(
                {str(r.get("schema_signature", "")) for r in rows}
            ),
            "unique_table_signatures": len(
                {str(r.get("table_signature", "")) for r in rows}
            ),
        }
    verifier_rows = list(splits.get("train_verifier") or [])
    if verifier_rows:
        mixed = mix_within_lengths(
            verifier_rows,
            length_fn=lambda r: len(str(r.get("prompt", "")))
            + len(str(r.get("completion", ""))),
            seed=int((splits.get("metadata") or {}).get("seed", DEFAULT_SEED)),
        )
        out["train_verifier"]["label_counts"] = dict(
            Counter(str(r.get("label")) for r in verifier_rows)
        )
        out["train_verifier"]["shuffled"] = True
        out["train_verifier"]["pure_label_microbatch_rate_bs2_after_exact_length_mix"] = round(
            pure_label_microbatch_rate(
                mixed, batch_size=2, label_key="label"
            ),
            4,
        )
    repairer_rows = list(splits.get("train_repairer") or [])
    if repairer_rows:
        out["train_repairer"]["mutation_counts"] = dict(
            Counter(str(r.get("mutation")) for r in repairer_rows)
        )
        out["train_repairer"]["oracle_status_counts"] = dict(
            Counter(str(r.get("oracle_status")) for r in repairer_rows)
        )
    return out


def write_splits(splits: Mapping[str, Any], out_dir: str | Path) -> Dict[str, str]:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}
    for name in list(PRIMARY_SPLITS) + ["dev_verifier"]:
        rows = list(splits.get(name) or [])
        path = root / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, sort_keys=True, default=str) + "\n")
        written[name] = str(path)
    manifest_path = root / "split_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "dataset": DATASET_NAME,
                "summary": summarize_splits(splits),
                "metadata": dict(splits.get("metadata") or {}),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    written["split_manifest"] = str(manifest_path)
    return written


__all__ = [
    "DATASET_NAME",
    "DEFAULT_SEED",
    "DEFAULT_TARGETS",
    "PRIMARY_SPLITS",
    "download_parquet_paths",
    "load_raw_rows",
    "schema_fingerprint",
    "audit_and_filter_rows",
    "partition_schema_disjoint",
    "split_overlap_report",
    "mutate_aggregate",
    "mutate_comparison",
    "mutate_and_or",
    "mutate_drop_where",
    "mutate_group_by",
    "mutate_order_by",
    "mutate_swap_column",
    "mutate_wrong_table",
    "mutate_syntax_break",
    "iter_verifier_mutations",
    "iter_repair_mutations",
    "build_proposer_prompt",
    "build_verifier_prompt",
    "build_repairer_prompt",
    "build_verifier_pairs",
    "build_repair_pairs",
    "build_role_splits",
    "summarize_splits",
    "write_splits",
]
