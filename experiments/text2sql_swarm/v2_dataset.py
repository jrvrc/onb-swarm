"""EXP-009 v2 dataset helpers: unseen harvest pool + real on-policy labels.

All v2 training data is built from frozen v1 Proposer outputs evaluated with
the read-only ``SqlOracle`` against gold SQL.  The harvest pool is strictly
disjoint (normalized schema *and* table signatures) from every v1 split,
including ``dev_gate``, ``dev_verifier`` and ``test_eval``.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from onb_swarm.sql_oracle import SqlOracle, tokenize_sql

from .dataset import (
    DEFAULT_SEED,
    _base_prompt_row,
    _group_by_table_signature,
    build_repairer_prompt,
    build_verifier_prompt,
    iter_verifier_mutations,
    schema_fingerprint,
)

V1_SPLIT_FILES: Tuple[str, ...] = (
    "train_proposer.jsonl",
    "train_verifier.jsonl",
    "train_repairer.jsonl",
    "dev_gate.jsonl",
    "dev_verifier.jsonl",
    "test_eval.jsonl",
)
DEFAULT_HARVEST_TARGET = 5000
DEFAULT_VERIFIER_V2_PAIRS = 1750
DEFAULT_SYNTHETIC_NO_FRACTION = 0.20

# Deployed verbatim in Arm 3 v2 when the Verifier rejects an ``exec_ok``
# candidate.  The same constant is used to build Repairer v2 training rows,
# ensuring byte-for-byte prompt/feedback parity between train and inference.
EXEC_OK_VERIFIER_REJECTION_MESSAGE = (
    "Verifier rejected this query: it executed successfully (exec_ok) but does "
    "not correctly answer the question. Rewrite the SQL so the result exactly "
    "answers the question."
)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def normalize_sql_identity(sql: Any) -> str:
    """Token/case/whitespace-normalized SQL used for echo/identity filters."""
    text = str(sql or "").strip()
    if not text:
        return ""
    tokens = tokenize_sql(text)
    return " ".join(
        tok.value.casefold()
        for tok in tokens
        if tok.kind != "semicolon"
    )


def format_repairer_feedback(
    *,
    status: str,
    rank: float,
    feedback: Optional[Mapping[str, Any]] = None,
    blame_ids: Optional[Sequence[Any]] = None,
    verifier_label: Optional[str] = None,
    verifier_confidence: Optional[float] = None,
) -> str:
    """Exact feedback string passed to the Repairer in both channels.

    * ``rank < 1.00``: the real SQLite/Oracle error string (or blame ids /
      status when the oracle reports no error text, e.g. ``empty_result``).
    * ``rank == 1.00 & exec_ok`` (Verifier rejected silent error): the exact
      constant Arm 3 v2 sends for that channel.
    """
    try:
        rank_f = float(rank)
    except (TypeError, ValueError):
        rank_f = -1.0
    if str(status or "") == "exec_ok" and abs(rank_f - 1.0) <= 1e-9:
        return EXEC_OK_VERIFIER_REJECTION_MESSAGE
    fb = dict(feedback or {})
    err = fb.get("error")
    if err:
        return str(err)
    if blame_ids:
        return ", ".join(str(x) for x in blame_ids)
    if status:
        return str(status)
    return "unknown SQL execution error"


def collect_v1_signatures(
    splits_dir: str | Path,
    *,
    files: Sequence[str] = V1_SPLIT_FILES,
) -> Dict[str, Any]:
    """Collect schema + table signatures used by every v1 split file."""
    root = Path(splits_dir)
    schemas: Set[str] = set()
    tables: Set[str] = set()
    per_file: Dict[str, Any] = {}
    for filename in files:
        path = root / filename
        if not path.is_file():
            raise FileNotFoundError(f"missing v1 split file: {path}")
        rows = _read_jsonl(path)
        f_schemas: Set[str] = set()
        f_tables: Set[str] = set()
        for row in rows:
            schema_sig = str(row.get("schema_signature") or "")
            table_sig = str(row.get("table_signature") or "")
            if not schema_sig or not table_sig:
                fp = schema_fingerprint(str(row.get("sql_context", "")))
                schema_sig = schema_sig or fp["schema_signature"]
                table_sig = table_sig or fp["table_signature"]
            f_schemas.add(schema_sig)
            f_tables.add(table_sig)
        schemas |= f_schemas
        tables |= f_tables
        per_file[filename] = {
            "rows": len(rows),
            "unique_schema_signatures": len(f_schemas),
            "unique_table_signatures": len(f_tables),
        }
    return {
        "files": per_file,
        "schema_signatures": schemas,
        "table_signatures": tables,
        "excluded_unique_schema_signatures": len(schemas),
        "excluded_unique_table_signatures": len(tables),
    }


def select_harvest_pool(
    clean_rows: Sequence[Mapping[str, Any]],
    *,
    excluded_schema_signatures: Iterable[str],
    excluded_table_signatures: Iterable[str],
    target: int = DEFAULT_HARVEST_TARGET,
    seed: int = DEFAULT_SEED,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Reserve a deterministic schema/table-disjoint unseen harvest pool.

    One row is taken from each unseen normalized table-signature group (which
    also guarantees a distinct schema signature), matching the v1 splitter's
    anti-leakage definition.
    """
    ex_s = {str(x) for x in excluded_schema_signatures if x}
    ex_t = {str(x) for x in excluded_table_signatures if x}
    unseen: List[Dict[str, Any]] = []
    for row in clean_rows:
        schema_sig = str(row.get("schema_signature") or "")
        table_sig = str(row.get("table_signature") or "")
        if not schema_sig or not table_sig:
            fp = schema_fingerprint(str(row.get("sql_context", "")))
            schema_sig = schema_sig or fp["schema_signature"]
            table_sig = table_sig or fp["table_signature"]
        if schema_sig in ex_s or table_sig in ex_t:
            continue
        unseen.append(dict(row))
    groups = _group_by_table_signature(unseen)
    rng = random.Random(int(seed))
    rng.shuffle(groups)
    if len(groups) < int(target):
        raise ValueError(
            f"not enough unseen schema groups: wanted {target}, got {len(groups)}"
        )
    selected_raw = [group[0] for group in groups[: int(target)]]
    selected_raw.sort(
        key=lambda r: (str(r.get("source_split", "")), str(r.get("id", "")), str(r.get("sql", "")))
    )
    rows: List[Dict[str, Any]] = []
    for idx, raw_row in enumerate(selected_raw):
        row = _base_prompt_row(raw_row)
        row["harvest_id"] = f"harvest-{idx:05d}"
        row["source_id"] = raw_row.get("id")
        rows.append(row)
    report = {
        "seed": int(seed),
        "target": int(target),
        "unseen_rows_before_dedup": len(unseen),
        "unseen_unique_table_signatures": len(groups),
        "unseen_unique_schema_signatures": len(
            {str(r.get("schema_signature", "")) for r in unseen}
        ),
        "selected_rows": len(rows),
        "selected_unique_schema_signatures": len(
            {str(r.get("schema_signature", "")) for r in rows}
        ),
        "selected_unique_table_signatures": len(
            {str(r.get("table_signature", "")) for r in rows}
        ),
        "selected_source_split_counts": dict(
            Counter(str(r.get("source_split", "")) for r in rows)
        ),
    }
    return rows, report


def harvest_overlap_report(
    harvest_rows: Sequence[Mapping[str, Any]],
    splits_dir: str | Path,
) -> Dict[str, Any]:
    """Pairwise overlap audit: harvest pool vs every v1 split file (must be 0)."""
    harvest_s = {str(r.get("schema_signature", "")) for r in harvest_rows if r.get("schema_signature")}
    harvest_t = {str(r.get("table_signature", "")) for r in harvest_rows if r.get("table_signature")}
    root = Path(splits_dir)
    pairwise: List[Dict[str, Any]] = []
    total_s = 0
    total_t = 0
    for filename in V1_SPLIT_FILES:
        rows = _read_jsonl(root / filename)
        v1_s = set()
        v1_t = set()
        for row in rows:
            s = str(row.get("schema_signature") or "")
            t = str(row.get("table_signature") or "")
            if not s or not t:
                fp = schema_fingerprint(str(row.get("sql_context", "")))
                s = s or fp["schema_signature"]
                t = t or fp["table_signature"]
            v1_s.add(s)
            v1_t.add(t)
        shared_s = len(harvest_s & v1_s)
        shared_t = len(harvest_t & v1_t)
        total_s += shared_s
        total_t += shared_t
        pairwise.append(
            {
                "v1_split": filename,
                "shared_schema_signatures": shared_s,
                "shared_table_signatures": shared_t,
            }
        )
    return {
        "harvest_unique_schema_signatures": len(harvest_s),
        "harvest_unique_table_signatures": len(harvest_t),
        "pairwise": pairwise,
        "total_shared_schema_signatures": int(total_s),
        "total_shared_table_signatures": int(total_t),
        "zero_overlap": bool(total_s == 0 and total_t == 0),
    }


def _record_prompt_row(record: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "id": record.get("id"),
        "source_split": record.get("source_split"),
        "domain": record.get("domain"),
        "sql_context": str(record.get("sql_context", "")),
        "sql_prompt": str(record.get("question", record.get("sql_prompt", ""))),
        "schema_signature": record.get("schema_signature"),
        "table_signature": record.get("table_signature"),
    }


def _synthetic_negative(
    record: Mapping[str, Any],
    *,
    oracle: SqlOracle,
    rng: random.Random,
) -> Optional[Tuple[str, str, Any]]:
    prompt_row = _record_prompt_row(record)
    gold = str(record.get("gold_sql", "")).strip()
    context = str(record.get("sql_context", "")).strip()
    fp = schema_fingerprint(context)
    candidates = list(
        iter_verifier_mutations(
            gold,
            {
                "columns_by_table": fp.get("columns_by_table") or {},
                "tables": fp.get("tables") or [],
            },
        )
    )
    rng.shuffle(candidates)
    fallback: Optional[Tuple[str, str, Any]] = None
    for family, cand in candidates:
        if not cand.strip() or normalize_sql_identity(cand) == normalize_sql_identity(gold):
            continue
        verdict = oracle.check({"sql": cand, "sql_context": context})
        if verdict.status == "exec_ok":
            ex = bool(
                oracle.offline_evaluate(cand, gold, context)["ex"]
            )
            if not ex:
                return family, cand, verdict
        elif fallback is None and verdict.status in (
            "empty_result",
            "runtime_error",
            "syntax_error",
        ):
            ex = bool(oracle.offline_evaluate(cand, gold, context)["ex"])
            if not ex:
                fallback = (family, cand, verdict)
    return fallback


def build_verifier_v2_rows(
    harvest_records: Sequence[Mapping[str, Any]],
    *,
    oracle: Optional[SqlOracle] = None,
    target_yes: int = DEFAULT_VERIFIER_V2_PAIRS,
    target_no: int = DEFAULT_VERIFIER_V2_PAIRS,
    synthetic_fraction: float = DEFAULT_SYNTHETIC_NO_FRACTION,
    seed: int = DEFAULT_SEED,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build a balanced 50/50 on-policy verifier set with real-label dominance.

    YES rows are real Proposer ``EX=1`` outputs.  NO rows are dominated by real
    Proposer ``EX=0`` failures (silent ``exec_ok`` failures prioritized, then
    rank<1 failures), with a small optional synthetic hard-mutation slice for
    regularization.
    """
    ora = oracle or SqlOracle()
    rng = random.Random(int(seed))
    records = [
        dict(r) for r in harvest_records
        if str(r.get("proposer_sql", "")).strip()
    ]
    yes_pool = [r for r in records if bool(r.get("proposer_ex"))]
    no_pool = [r for r in records if not bool(r.get("proposer_ex"))]
    yes_pool.sort(key=lambda r: (str(r.get("source_split", "")), str(r.get("id", ""))))
    no_pool.sort(key=lambda r: (str(r.get("source_split", "")), str(r.get("id", ""))))
    rng.shuffle(yes_pool)
    if len(yes_pool) < int(target_yes):
        raise ValueError(
            f"not enough on-policy EX=1 rows: wanted {target_yes}, got {len(yes_pool)}"
        )
    yes_selected = yes_pool[: int(target_yes)]

    synthetic_fraction = max(0.0, min(0.25, float(synthetic_fraction)))
    synthetic_target = int(round(int(target_no) * synthetic_fraction))
    real_no_target = int(target_no) - synthetic_target
    silent = [
        r for r in no_pool
        if str(r.get("proposer_status", "")) == "exec_ok"
        and abs(float(r.get("proposer_rank", -1.0)) - 1.0) <= 1e-9
    ]
    silent_ids = {id(r) for r in silent}
    other_fail = [r for r in no_pool if id(r) not in silent_ids]
    rng.shuffle(silent)
    rng.shuffle(other_fail)
    real_silent_selected = silent[:real_no_target]
    remaining = real_no_target - len(real_silent_selected)
    real_other_selected = other_fail[: max(0, remaining)]
    if len(real_silent_selected) + len(real_other_selected) < real_no_target:
        extra = silent[len(real_silent_selected):]
        need = real_no_target - len(real_silent_selected) - len(real_other_selected)
        real_silent_selected.extend(extra[:need])
    real_no_selected = list(real_silent_selected) + list(real_other_selected)
    if len(real_no_selected) < real_no_target:
        raise ValueError(
            f"not enough on-policy EX=0 rows: wanted {real_no_target}, got {len(real_no_selected)}"
        )

    rows: List[Dict[str, Any]] = []
    for rec in yes_selected:
        prompt_row = _record_prompt_row(rec)
        cand = str(rec["proposer_sql"]).strip()
        rows.append(
            {
                "id": rec.get("id"),
                "row_uid": rec.get("harvest_id") or rec.get("task_id"),
                "source_split": rec.get("source_split"),
                "domain": rec.get("domain"),
                "sql_context": prompt_row["sql_context"],
                "question": prompt_row["sql_prompt"],
                "candidate_sql": cand,
                "label": "YES",
                "mutation": "onpolicy_proposer_exec_ok_ex1",
                "label_source": "onpolicy_proposer",
                "proposer_rank": float(rec.get("proposer_rank", 1.0)),
                "proposer_status": str(rec.get("proposer_status", "")),
                "proposer_ex": True,
                "prompt": build_verifier_prompt(prompt_row, cand),
                "completion": "YES",
                "oracle_status": str(rec.get("proposer_status", "exec_ok")),
                "schema_signature": rec.get("schema_signature"),
                "table_signature": rec.get("table_signature"),
            }
        )
    for rec in real_no_selected:
        prompt_row = _record_prompt_row(rec)
        cand = str(rec["proposer_sql"]).strip()
        is_silent = (
            str(rec.get("proposer_status", "")) == "exec_ok"
            and abs(float(rec.get("proposer_rank", -1.0)) - 1.0) <= 1e-9
        )
        rows.append(
            {
                "id": rec.get("id"),
                "row_uid": rec.get("harvest_id") or rec.get("task_id"),
                "source_split": rec.get("source_split"),
                "domain": rec.get("domain"),
                "sql_context": prompt_row["sql_context"],
                "question": prompt_row["sql_prompt"],
                "candidate_sql": cand,
                "label": "NO",
                "mutation": (
                    "onpolicy_silent_exec_ok_failure"
                    if is_silent
                    else "onpolicy_exec_failure"
                ),
                "label_source": "onpolicy_proposer",
                "proposer_rank": float(rec.get("proposer_rank", 0.0)),
                "proposer_status": str(rec.get("proposer_status", "")),
                "proposer_ex": False,
                "prompt": build_verifier_prompt(prompt_row, cand),
                "completion": "NO",
                "oracle_status": str(rec.get("proposer_status", "")),
                "schema_signature": rec.get("schema_signature"),
                "table_signature": rec.get("table_signature"),
            }
        )

    synthetic_rows: List[Dict[str, Any]] = []
    synthetic_pool = [r for r in records if bool(r.get("proposer_ex"))] or records
    synthetic_pool.sort(key=lambda r: (str(r.get("source_split", "")), str(r.get("id", ""))))
    rng.shuffle(synthetic_pool)
    # Cycle deterministically if a small synthetic target needs more rows.
    for attempt in range(len(synthetic_pool) * 3):
        if len(synthetic_rows) >= synthetic_target:
            break
        rec = synthetic_pool[attempt % len(synthetic_pool)]
        res = _synthetic_negative(
            rec, oracle=ora, rng=random.Random(int(seed) + 9001 + attempt)
        )
        if res is None:
            continue
        family, cand, verdict = res
        prompt_row = _record_prompt_row(rec)
        synthetic_rows.append(
            {
                "id": rec.get("id"),
                "row_uid": rec.get("harvest_id") or rec.get("task_id"),
                "source_split": rec.get("source_split"),
                "domain": rec.get("domain"),
                "sql_context": prompt_row["sql_context"],
                "question": prompt_row["sql_prompt"],
                "candidate_sql": cand,
                "label": "NO",
                "mutation": family,
                "label_source": "synthetic_hard_mutation",
                "proposer_rank": float(verdict.rank),
                "proposer_status": str(verdict.status),
                "proposer_ex": False,
                "prompt": build_verifier_prompt(prompt_row, cand),
                "completion": "NO",
                "oracle_status": str(verdict.status),
                "schema_signature": rec.get("schema_signature"),
                "table_signature": rec.get("table_signature"),
            }
        )
    rows.extend(synthetic_rows)
    rng.shuffle(rows)
    label_counts = Counter(str(r["label"]) for r in rows)
    source_counts = Counter(str(r.get("label_source")) for r in rows)
    no_rows = [r for r in rows if r["label"] == "NO"]
    no_mutation_counts = Counter(str(r.get("mutation")) for r in no_rows)
    real_no_count = sum(
        1 for r in no_rows if r.get("label_source") == "onpolicy_proposer"
    )
    synthetic_no_count = len(no_rows) - real_no_count
    stats = {
        "rows": len(rows),
        "label_counts": dict(label_counts),
        "balanced_50_50": bool(
            label_counts.get("YES", 0) == label_counts.get("NO", 0) and len(rows) > 0
        ),
        "label_source_counts": dict(source_counts),
        "no_mutation_counts": dict(no_mutation_counts),
        "no_real_proposer_rows": int(real_no_count),
        "no_real_proposer_percent": round(
            100.0 * real_no_count / len(no_rows), 2
        ) if no_rows else 0.0,
        "no_silent_exec_ok_rows": int(
            sum(
                1 for r in no_rows
                if r.get("mutation") == "onpolicy_silent_exec_ok_failure"
            )
        ),
        "no_silent_exec_ok_percent_of_no": round(
            100.0
            * sum(
                1
                for r in no_rows
                if r.get("mutation") == "onpolicy_silent_exec_ok_failure"
            )
            / len(no_rows),
            2,
        ) if no_rows else 0.0,
        "no_synthetic_mutation_rows": int(synthetic_no_count),
        "no_synthetic_mutation_percent": round(
            100.0 * synthetic_no_count / len(no_rows), 2
        ) if no_rows else 0.0,
        "target_yes": int(target_yes),
        "target_no": int(target_no),
        "synthetic_fraction_requested": float(synthetic_fraction),
        "seed": int(seed),
    }
    return rows, stats


def build_repairer_v2_rows(
    harvest_records: Sequence[Mapping[str, Any]],
    *,
    oracle: Optional[SqlOracle] = None,
    max_examples: Optional[int] = None,
    seed: int = DEFAULT_SEED,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build Repairer v2 rows strictly from real Proposer EX=0 failures.

    Zero verbatim identity pairs are allowed (normalized target != normalized
    broken SQL).  Both inference feedback channels use the same formatter as
    Arm 3 v2: real SQLite/Oracle error strings for rank<1.00 and the exact
    Verifier rejection message for silent exec_ok failures.
    """
    ora = oracle or SqlOracle()
    rng = random.Random(int(seed))
    records = [dict(r) for r in harvest_records if not bool(r.get("proposer_ex"))]
    records.sort(key=lambda r: (str(r.get("source_split", "")), str(r.get("id", ""))))
    built: List[Dict[str, Any]] = []
    identity_dropped = 0
    empty_dropped = 0
    channel_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    for rec in records:
        if max_examples is not None and len(built) >= int(max_examples):
            break
        broken = str(rec.get("proposer_sql", "")).strip()
        gold = str(rec.get("gold_sql", "")).strip()
        if not broken or not gold:
            empty_dropped += 1
            continue
        if normalize_sql_identity(broken) == normalize_sql_identity(gold):
            identity_dropped += 1
            continue
        context = str(rec.get("sql_context", ""))
        verdict = ora.check({"sql": broken, "sql_context": context})
        channel = (
            "silent_exec_ok_verifier_reject"
            if verdict.status == "exec_ok"
            and abs(float(verdict.rank) - 1.0) <= 1e-9
            else "oracle_exec_error"
        )
        feedback_text = format_repairer_feedback(
            status=verdict.status,
            rank=float(verdict.rank),
            feedback=verdict.feedback,
            blame_ids=verdict.blame_ids,
        )
        prompt_row = _record_prompt_row(rec)
        channel_counts[channel] += 1
        status_counts[str(verdict.status)] += 1
        built.append(
            {
                "id": rec.get("id"),
                "row_uid": rec.get("harvest_id") or rec.get("task_id"),
                "source_split": rec.get("source_split"),
                "domain": rec.get("domain"),
                "sql_context": context,
                "question": prompt_row["sql_prompt"],
                "broken_sql": broken,
                "error_or_blame": feedback_text,
                "feedback": dict(verdict.feedback),
                "oracle_status": str(verdict.status),
                "blame_ids": list(verdict.blame_ids),
                "mutation": "onpolicy_proposer_failure",
                "failure_channel": channel,
                "proposer_rank": float(verdict.rank),
                "proposer_status": str(verdict.status),
                "proposer_ex": False,
                "fixed_sql": gold,
                "prompt": build_repairer_prompt(prompt_row, broken, feedback_text),
                "completion": gold,
                "schema_signature": rec.get("schema_signature"),
                "table_signature": rec.get("table_signature"),
            }
        )
    rng.shuffle(built)
    echo_rows = [
        r for r in built
        if normalize_sql_identity(r["completion"]) == normalize_sql_identity(r["broken_sql"])
    ]
    if echo_rows:
        raise RuntimeError(
            f"repairer v2 echo filter violated: {len(echo_rows)} identity rows survived"
        )
    stats = {
        "rows": len(built),
        "source_ex0_records": len(records),
        "identity_dropped": int(identity_dropped),
        "empty_dropped": int(empty_dropped),
        "verbatim_echo_rows": 0,
        "verbatim_echo_percent": 0.0,
        "channel_counts": dict(channel_counts),
        "oracle_status_counts": dict(status_counts),
        "verifier_rejection_message": EXEC_OK_VERIFIER_REJECTION_MESSAGE,
        "seed": int(seed),
    }
    return built, stats


__all__ = [
    "V1_SPLIT_FILES",
    "DEFAULT_HARVEST_TARGET",
    "DEFAULT_VERIFIER_V2_PAIRS",
    "DEFAULT_SYNTHETIC_NO_FRACTION",
    "EXEC_OK_VERIFIER_REJECTION_MESSAGE",
    "normalize_sql_identity",
    "format_repairer_feedback",
    "collect_v1_signatures",
    "select_harvest_pool",
    "harvest_overlap_report",
    "build_verifier_v2_rows",
    "build_repairer_v2_rows",
]
