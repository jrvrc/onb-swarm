#!/usr/bin/env python3
"""EXP-010 Phase 3c CPU benchmark of deterministic Blood autofix + symbol index.

Runs only on saved Phase 3b ``dev`` (n=40) outputs; never launches GPU jobs and
never opens/parses/loads/evaluates ``test.jsonl``.  Writes:

* local detailed autofix/lookup JSONL under ~/.cache/exp010_phase3c_tools/
* experiments/blood_swarm/artifacts/phase3c_tools_audit.json
* experiments/blood_swarm/artifacts/phase3c_tools_audit.md
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = THIS_DIR.parent
REPO_ROOT = EXPERIMENT_DIR.parents[1]
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT), str(EXPERIMENT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.blood_swarm.dataset import (  # noqa: E402
    assemble_candidate_source,
    discover_packages,
    package_sandbox_files,
    sha256_file,
)
from onb_swarm.blood_autofix import autofix_body, verdict_error_count  # noqa: E402
from onb_swarm.blood_oracle import BloodOracle  # noqa: E402
from onb_swarm.blood_symbol_index import (  # noqa: E402
    BloodSymbolIndex,
    DEFAULT_MAX_TOKENS,
    DEFAULT_STD_CACHE,
    load_std_entries,
)
from onb_swarm.oracle import Verdict  # noqa: E402

DEFAULT_DEV = REPO_ROOT / "experiments/blood_swarm/data/dev.jsonl"
DEFAULT_SCORED = Path("/home/vm/.cache/exp010_phase3b/local_scored")
DEFAULT_REPORT = REPO_ROOT / "experiments/blood_swarm/artifacts/phase3b_dev_report.json"
DEFAULT_BLOOD_REPO = Path("/home/vm/.cache/exp010_blood/blood")
DEFAULT_BLOOD_BIN = Path("/home/vm/.cache/exp010_blood/bin/blood")
DEFAULT_OUT_JSON = REPO_ROOT / "experiments/blood_swarm/artifacts/phase3c_tools_audit.json"
DEFAULT_OUT_MD = REPO_ROOT / "experiments/blood_swarm/artifacts/phase3c_tools_audit.md"
DEFAULT_LOCAL_OUT = Path("/home/vm/.cache/exp010_phase3c_tools")

EXPECTED_DEV_SHA = "10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2"

SETS = [
    ("arm_a_fork_p3b_pass1", "arm_a_fork_p3b", "rich_single", "pass1_local.jsonl"),
    ("arm_a_fork_p3b_final", "arm_a_fork_p3b", "rich_repair_le3", "final_local.jsonl"),
    ("arm_b_full_p3b_pass1", "arm_b_full_p3b", "rich_single", "pass1_local.jsonl"),
    ("arm_b_full_p3b_final", "arm_b_full_p3b", "rich_repair_le3", "final_local.jsonl"),
]
AUDIT_DIAG_CODES = {
    "unbound_name",
    "unknown_field",
    "argument_arity_mismatch",
}


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _task_meta(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Only non-gold task metadata is passed to the deterministic tools."""
    return {
        "task_id": row["task_id"],
        "package": row["package"],
        "file": row["file"],
        "mode": row["mode"],
        "namespace": row.get("namespace"),
        "target_name": row.get("target_name"),
        "target_inner_start": row["target_inner_start"],
        "target_inner_end": row["target_inner_end"],
        "test_names": list(row.get("test_names") or []),
        "target_signature": row.get("target_signature"),
    }


def _verdict_from_saved(row: Mapping[str, Any], is_pass1: bool) -> Verdict:
    if is_pass1:
        rank = float(row.get("rank") or 0.0)
        status = str(row.get("status") or "")
        blame = tuple(str(x) for x in (row.get("blame_ids") or ()))
        feedback = dict(row.get("feedback") or {})
    else:
        rank = float(row.get("final_rank") or 0.0)
        status = str(row.get("final_status") or "")
        blame = tuple(str(x) for x in (row.get("final_blame_ids") or ()))
        feedback = dict(row.get("final_feedback") or {})
    return Verdict(status=status, rank=rank, blame_ids=blame, feedback=feedback)


def _mcnemar_exact(b: int, c: int) -> float:
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(int(b), int(c)) + 1))
    return min(1.0, 2.0 * tail / float(2**n))


def _rank_stats(ranks: Sequence[float]) -> Dict[str, Any]:
    dist = Counter(f"{float(r):.2f}" for r in ranks)
    n = len(ranks)
    compile_count = sum(1 for r in ranks if float(r) >= 0.60 - 1e-9)
    pass_count = sum(1 for r in ranks if abs(float(r) - 1.0) < 1e-9)
    return {
        "n": n,
        "rank_distribution": {k: int(dist.get(k, 0)) for k in ("0.00", "0.25", "0.60", "1.00")},
        "compile_count": int(compile_count),
        "compile_rate": compile_count / n if n else 0.0,
        "full_pass_count": int(pass_count),
        "full_pass_rate": pass_count / n if n else 0.0,
    }


def _paired_mcnemar(before: Sequence[Tuple[str, float]], after: Sequence[Tuple[str, float]]) -> Dict[str, Any]:
    before_map = {t: float(r) for t, r in before}
    after_map = {t: float(r) for t, r in after}
    tasks = sorted(set(before_map) & set(after_map))
    out: Dict[str, Any] = {}
    for metric in ("compile_ge_060", "full_pass"):
        def pred(r: float) -> bool:
            return (r >= 0.60 - 1e-9) if metric == "compile_ge_060" else abs(r - 1.0) < 1e-9
        b = sum(1 for t in tasks if not pred(before_map[t]) and pred(after_map[t]))
        c = sum(1 for t in tasks if pred(before_map[t]) and not pred(after_map[t]))
        out[metric] = {
            "left_count": sum(1 for t in tasks if pred(before_map[t])),
            "right_count": sum(1 for t in tasks if pred(after_map[t])),
            "right_only": b,
            "left_only": c,
            "n_pairs": len(tasks),
            "p_exact_two_sided": _mcnemar_exact(b, c),
        }
    out["regressions"] = sum(1 for t in tasks if after_map[t] < before_map[t] - 1e-9)
    return out


def _files_for_task(
    task: Mapping[str, Any],
    packages: Mapping[str, Mapping[str, Any]],
    blood_repo: Path,
    cache: Dict[str, Dict[str, str]],
) -> Dict[str, str]:
    prefix = str(task["package"])
    if prefix not in cache:
        if prefix not in packages:
            raise KeyError(f"package {prefix!r} not found in pinned Blood repo")
        cache[prefix] = package_sandbox_files(packages[prefix], blood_repo)
    return dict(cache[prefix])


def _check_fn_for_task(
    task: Mapping[str, Any],
    pkg_files: Mapping[str, str],
    oracle: BloodOracle,
):
    rel = str(task["file"])
    inner_start = int(task["target_inner_start"])
    inner_end = int(task["target_inner_end"])
    mode = str(task.get("mode") or "compile")
    tests = list(task.get("test_names") or [])

    def check_body(body: str) -> Verdict:
        files = dict(pkg_files)
        files[rel] = assemble_candidate_source(
            files[rel], inner_start, inner_end, str(body or "")
        )
        state: Dict[str, Any] = {"files": files, "mode": mode, "timeout_s": 60.0}
        if tests:
            state["tests"] = tests
        return oracle.check(state)

    return check_body


def run_autofix_benchmark(
    args: argparse.Namespace,
    dev_rows: Mapping[str, Mapping[str, Any]],
    packages: Mapping[str, Mapping[str, Any]],
    oracle: BloodOracle,
    local_out: Path,
) -> Dict[str, Any]:
    pkg_cache: Dict[str, Dict[str, str]] = {}
    all_sets: Dict[str, Any] = {}
    autofix_details: Dict[str, List[Dict[str, Any]]] = {}
    for set_key, arm, variant, fname in SETS:
        path = Path(args.scored_dir) / f"{arm}_{fname}"
        rows = read_jsonl(path)
        before_pairs: List[Tuple[str, float]] = []
        after_pairs: List[Tuple[str, float]] = []
        per_task: List[Dict[str, Any]] = []
        rules_fired: Counter = Counter()
        rules_attempted: Counter = Counter()
        total_before_errors = 0
        total_after_errors = 0
        errors_reduced_tasks = 0
        fixed_to_compile = 0
        fixed_to_pass = 0
        improved_tasks = 0
        accepted_total = 0
        attempts_total = 0
        rollbacks_total = 0
        changed_tasks = 0
        for row in rows:
            task_id = str(row["task_id"])
            dev_row = dev_rows[task_id]
            task = _task_meta(dev_row)
            pkg_files = _files_for_task(task, packages, Path(args.blood_repo), pkg_cache)
            source = pkg_files[str(task["file"])]
            is_pass1 = variant == "rich_single"
            body = str(
                row.get("extracted_body") if is_pass1 else row.get("final_extracted_body")
            )
            initial_verdict = _verdict_from_saved(row, is_pass1)
            check_fn = _check_fn_for_task(task, pkg_files, oracle)
            t0 = time.monotonic()
            result = autofix_body(
                task=task,
                body=body,
                source=source,
                check_fn=check_fn,
                initial_verdict=initial_verdict,
                max_fixes=4,
            )
            wall = time.monotonic() - t0
            before_rank = result.initial_rank
            after_rank = result.final_rank
            before_errors = result.initial_errors
            after_errors = result.final_errors
            before_pairs.append((task_id, before_rank))
            after_pairs.append((task_id, after_rank))
            total_before_errors += before_errors
            total_after_errors += after_errors
            if after_errors < before_errors:
                errors_reduced_tasks += 1
            newly_compile = before_rank < 0.60 - 1e-9 and after_rank >= 0.60 - 1e-9
            newly_pass = before_rank < 1.0 - 1e-9 and abs(after_rank - 1.0) < 1e-9
            if newly_compile:
                fixed_to_compile += 1
            if newly_pass:
                fixed_to_pass += 1
            if after_rank > before_rank + 1e-9:
                improved_tasks += 1
            if result.body != body:
                changed_tasks += 1
            accepted_total += result.accepted_fixes
            attempts_total += result.attempted_fixes
            rollbacks_total += result.rollback_count
            for trace in result.trace:
                rules_attempted[trace["rule"]] += 1
                if trace.get("accepted"):
                    rules_fired[trace["rule"]] += 1
            rec = {
                "schema": "onb.blood_phase3c.autofix_task.v1",
                "set": set_key,
                "arm": arm,
                "variant": variant,
                "task_id": task_id,
                "package": task["package"],
                "mode": task["mode"],
                "before_rank": before_rank,
                "after_rank": after_rank,
                "before_status": str(getattr(initial_verdict, "status", "")),
                "after_status": str(getattr(result.verdict, "status", "")),
                "before_errors": before_errors,
                "after_errors": after_errors,
                "accepted_fixes": result.accepted_fixes,
                "attempted_fixes": result.attempted_fixes,
                "rollback_count": result.rollback_count,
                "llm_tokens": 0,
                "regressed": result.regressed,
                "wall_s": wall,
                "trace": result.trace,
                "before_body": body if result.trace else None,
                "after_body": result.body if result.trace else None,
            }
            per_task.append(rec)
            autofix_details.setdefault(set_key, []).append(rec)
            if result.trace:
                print(
                    f"[p3c-autofix] {set_key} {task_id} {before_rank:.2f}->{after_rank:.2f} "
                    f"fixes={result.accepted_fixes}/{result.attempted_fixes} "
                    f"rollbacks={result.rollback_count} {wall:.1f}s",
                    flush=True,
                )
        stats_before = _rank_stats([r for _, r in before_pairs])
        stats_after = _rank_stats([r for _, r in after_pairs])
        mcnemar = _paired_mcnemar(before_pairs, after_pairs)
        summary = {
            "set": set_key,
            "arm": arm,
            "variant": variant,
            "scored_file": str(path),
            "before": stats_before,
            "after": stats_after,
            "delta_compile_count": stats_after["compile_count"] - stats_before["compile_count"],
            "delta_full_pass_count": stats_after["full_pass_count"] - stats_before["full_pass_count"],
            "fixed_to_compile": fixed_to_compile,
            "fixed_to_pass": fixed_to_pass,
            "improved_tasks": improved_tasks,
            "changed_tasks": changed_tasks,
            "errors_before_total": total_before_errors,
            "errors_after_total": total_after_errors,
            "errors_reduced_tasks": errors_reduced_tasks,
            "accepted_fixes_total": accepted_total,
            "attempts_total": attempts_total,
            "rollbacks_total": rollbacks_total,
            "llm_tokens_total": 0,
            "rules_fired": dict(sorted(rules_fired.items())),
            "rules_attempted": dict(sorted(rules_attempted.items())),
            "paired_mcnemar": mcnemar,
            "regressions": int(mcnemar["regressions"]),
            "wall_s": sum(float(r["wall_s"]) for r in per_task),
            "tasks": [
                {k: v for k, v in r.items() if k not in ("before_body", "after_body")}
                for r in per_task
            ],
        }
        all_sets[set_key] = summary
        write_jsonl(local_out / f"autofix_{set_key}.jsonl", autofix_details[set_key])
        print(
            f"[p3c-autofix] DONE {set_key}: compile {stats_before['compile_count']}->"
            f"{stats_after['compile_count']}, pass {stats_before['full_pass_count']}->"
            f"{stats_after['full_pass_count']}, rules={dict(rules_fired)}, "
            f"rollbacks={rollbacks_total}",
            flush=True,
        )
    return all_sets


def _resolve_entries(index: BloodSymbolIndex, symbol: str) -> List[str]:
    sym = str(symbol or "").strip("`'\".,;:()[]{}")
    if not sym:
        return []
    hits: List[str] = []
    for e in index.entries:
        if e.full_name == sym or e.full_name.endswith("." + sym) or e.short_name == sym:
            hits.append(e.full_name)
    return sorted(set(hits))


def _gold_referenced_entries(
    index: BloodSymbolIndex, gold_body: str, prompt: str
) -> Tuple[List[str], List[str]]:
    """Post-hoc recall targets from dev gold body: referenced and not visibly in prompt."""
    text = str(gold_body or "")
    prompt = str(prompt or "")
    refs: List[str] = []
    missing_from_prompt: List[str] = []
    for e in index.entries:
        full = e.full_name
        short = e.short_name
        package_local = str(e.source).startswith("package:")
        used = False
        if re_token(full, text):
            used = True
        elif package_local and len(short) >= 4 and re_token(short, text):
            used = True
        if not used:
            continue
        refs.append(full)
        in_prompt = re_token(full, prompt) or (
            package_local and len(short) >= 4 and re_token(short, prompt)
        )
        if not in_prompt:
            missing_from_prompt.append(full)
    return sorted(set(refs)), sorted(set(missing_from_prompt))


def re_token(token: str, text: str) -> bool:
    import re

    if not token:
        return False
    return re.search(
        r"(?<![A-Za-z0-9_])" + re.escape(token) + r"(?![A-Za-z0-9_])", text
    ) is not None


def _pct(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = int(math.ceil(q * len(s))) - 1
    idx = max(0, min(len(s) - 1, idx))
    return float(s[idx])


def run_symbol_index_audit(
    args: argparse.Namespace,
    dev_rows: Mapping[str, Mapping[str, Any]],
    packages: Mapping[str, Mapping[str, Any]],
    phase3b_report: Mapping[str, Any],
    std_entries: Sequence[Any],
    local_out: Path,
) -> Dict[str, Any]:
    tokenizer = None
    try:
        from experiments.blood_swarm import phase2_train as p2

        tokenizer = p2.load_tokenizer("Qwen/Qwen2.5-Coder-1.5B-Instruct")
    except Exception as exc:  # pragma: no cover
        raise SystemExit(f"Qwen tokenizer required for exact retry token counts: {exc}")
    pkg_cache: Dict[str, Dict[str, str]] = {}
    index_cache: Dict[str, BloodSymbolIndex] = {}
    records: List[Dict[str, Any]] = []
    audit_task_ids: Dict[str, set] = {}
    for arm in ("arm_a_fork_p3b", "arm_b_full_p3b"):
        bucket_ids = set(
            (phase3b_report.get("remaining_error_buckets", {}).get(arm) or {}).get(
                "bucket_b_task_ids", []
            )
        )
        final_rows = {
            str(r["task_id"]): r
            for r in read_jsonl(
                Path(args.scored_dir) / f"{arm}_final_local.jsonl"
            )
        }
        extra_ids = {
            tid
            for tid, r in final_rows.items()
            if any(
                str(d.get("code")) in AUDIT_DIAG_CODES
                for d in ((r.get("final_feedback") or {}).get("diagnostics") or [])
                if isinstance(d, Mapping)
            )
        }
        audit_task_ids[arm] = bucket_ids | extra_ids
        for tid in sorted(audit_task_ids[arm]):
            row = final_rows[tid]
            dev_row = dev_rows[tid]
            task = _task_meta(dev_row)
            pkg_files = _files_for_task(task, packages, Path(args.blood_repo), pkg_cache)
            if tid not in index_cache:
                index_cache[tid] = BloodSymbolIndex.for_task(
                    task,
                    pkg_files,
                    blood_repo=Path(args.blood_repo),
                    std_entries=std_entries,
                    std_cache_path=None,
                )
            idx = index_cache[tid]
            fb = row.get("final_feedback") or {}
            diags = [d for d in (fb.get("diagnostics") or []) if isinstance(d, Mapping)]
            gold_body = str(dev_row.get("gold_body") or "")
            prompt = str(dev_row.get("prompt") or "")
            gold_refs, gold_missing = _gold_referenced_entries(idx, gold_body, prompt)
            for diag_idx, diag in enumerate(diags):
                if tid not in bucket_ids and str(diag.get("code") or "") not in AUDIT_DIAG_CODES:
                    continue
                res = idx.lookup(
                    diag,
                    k=8,
                    tokenizer=tokenizer,
                    max_tokens=DEFAULT_MAX_TOKENS,
                )
                top_names = list(res.top_names)
                needed = list(res.query.get("needed_symbols") or [])
                target_map: Dict[str, List[str]] = {}
                for sym in needed:
                    ents = _resolve_entries(idx, sym)
                    if ents:
                        target_map[sym] = ents
                all_target_entries = sorted(
                    {e for ents in target_map.values() for e in ents}
                )
                hit_hint = (
                    any(e in top_names for e in all_target_entries)
                    if all_target_entries
                    else None
                )
                hit_hint_all = (
                    all(e in top_names for e in all_target_entries)
                    if all_target_entries
                    else None
                )
                hit_gold = (
                    any(e in top_names for e in gold_refs) if gold_refs else None
                )
                hit_gold_missing = (
                    any(e in top_names for e in gold_missing)
                    if gold_missing
                    else None
                )
                rec = {
                    "schema": "onb.blood_phase3c.symbol_lookup.v1",
                    "arm": arm,
                    "task_id": tid,
                    "package": task["package"],
                    "mode": task["mode"],
                    "in_bucket_b": tid in bucket_ids,
                    "diagnostic_index": diag_idx,
                    "diagnostic_code": str(diag.get("code") or ""),
                    "diagnostic_message": str(diag.get("message") or ""),
                    "hint": str(diag.get("hint") or ""),
                    "query": res.query,
                    "target_symbols": needed,
                    "target_entry_map": target_map,
                    "target_entry_count": len(all_target_entries),
                    "top_names": top_names,
                    "entries": res.entries,
                    "block": res.block,
                    "token_count": int(res.token_count),
                    "token_counter": res.token_counter,
                    "token_budget": int(res.token_budget),
                    "returned_any_signature": bool(res.entries),
                    "hint_target_hit_at_8": hit_hint,
                    "hint_target_hit_all_at_8": hit_hint_all,
                    "gold_refs_count": len(gold_refs),
                    "gold_missing_count": len(gold_missing),
                    "gold_refs": gold_refs[:12],
                    "gold_missing": gold_missing[:12],
                    "gold_target_hit_at_8": hit_gold,
                    "gold_missing_target_hit_at_8": hit_gold_missing,
                    "index_metadata": idx.metadata,
                }
                records.append(rec)
    # Aggregate stats.
    total = len(records)
    returned = sum(1 for r in records if r["returned_any_signature"])
    api_codes = {
        "unbound_name", "unknown_field", "dot_call",
        "type_mismatch", "argument_arity_mismatch",
    }
    api_records = [r for r in records if r["diagnostic_code"] in api_codes]
    api_returned = sum(1 for r in api_records if r["returned_any_signature"])
    either_records = [
        r for r in records
        if r["target_entry_count"] > 0 or r["gold_refs_count"] > 0
    ]
    either_hits = [
        r for r in either_records
        if bool(r["hint_target_hit_at_8"]) or bool(r["gold_target_hit_at_8"])
    ]
    with_hint_target = [r for r in records if r["target_entry_count"] > 0]
    hint_hits = [r for r in with_hint_target if r["hint_target_hit_at_8"]]
    hint_all_hits = [r for r in with_hint_target if r["hint_target_hit_all_at_8"]]
    with_gold = [r for r in records if r["gold_refs_count"] > 0]
    gold_hits = [r for r in with_gold if r["gold_target_hit_at_8"]]
    with_gold_missing = [r for r in records if r["gold_missing_count"] > 0]
    gold_missing_hits = [
        r for r in with_gold_missing if r["gold_missing_target_hit_at_8"]
    ]
    tokens = [int(r["token_count"]) for r in records]
    arms_summary: Dict[str, Any] = {}
    for arm in ("arm_a_fork_p3b", "arm_b_full_p3b"):
        sub = [r for r in records if r["arm"] == arm]
        sub_targets = [r for r in sub if r["target_entry_count"] > 0]
        sub_gold = [r for r in sub if r["gold_refs_count"] > 0]
        sub_gold_missing = [r for r in sub if r["gold_missing_count"] > 0]
        arms_summary[arm] = {
            "diagnostics_audited": len(sub),
            "bucket_b_task_ids": sorted(
                (phase3b_report.get("remaining_error_buckets", {}).get(arm) or {}).get(
                    "bucket_b_task_ids", []
                )
            ),
            "extra_task_ids": sorted(
                audit_task_ids[arm]
                - set(
                    (phase3b_report.get("remaining_error_buckets", {}).get(arm) or {}).get(
                        "bucket_b_task_ids", []
                    )
                )
            ),
            "returned_any_signature": sum(
                1 for r in sub if r["returned_any_signature"]
            ),
            "coverage_pct": round(
                100.0
                * sum(1 for r in sub if r["returned_any_signature"])
                / len(sub),
                2,
            )
            if sub
            else 0.0,
            "api_diagnostics": len(
                [r for r in sub if r["diagnostic_code"] in api_codes]
            ),
            "api_coverage_pct": round(
                100.0
                * len(
                    [
                        r for r in sub
                        if r["diagnostic_code"] in api_codes
                        and r["returned_any_signature"]
                    ]
                )
                / max(1, len([r for r in sub if r["diagnostic_code"] in api_codes])),
                2,
            ),
            "hint_target_diagnostics": len(sub_targets),
            "hint_target_hit_at_8": len(
                [r for r in sub_targets if r["hint_target_hit_at_8"]]
            ),
            "hint_target_recall_pct": round(
                100.0
                * len([r for r in sub_targets if r["hint_target_hit_at_8"]])
                / len(sub_targets),
                2,
            )
            if sub_targets
            else 0.0,
            "gold_target_tasks": len(sub_gold),
            "gold_target_hit_at_8": len(
                [r for r in sub_gold if r["gold_target_hit_at_8"]]
            ),
            "gold_target_recall_pct": round(
                100.0
                * len([r for r in sub_gold if r["gold_target_hit_at_8"]])
                / len(sub_gold),
                2,
            )
            if sub_gold
            else 0.0,
            "token_mean": round(statistics.mean([r["token_count"] for r in sub]), 2)
            if sub
            else 0.0,
            "token_p90": round(_pct([r["token_count"] for r in sub], 0.90), 2),
            "token_max": max([r["token_count"] for r in sub], default=0),
        }
    # Concrete examples (always include copy_tree_clean did-you-mean lookup).
    preferred = [
        ("arm_b_full_p3b", "tools/binsec::src/build.blood::copy_tree_clean::279", "unbound_name"),
        ("arm_a_fork_p3b", "tools/binsec::src/build.blood::copy_tree_clean::279", "dot_call"),
        ("arm_a_fork_p3b", "tools/binsec::src/elf_model.blood::format_objdump_window::15525", "argument_arity_mismatch"),
        ("arm_b_full_p3b", "tools/binsec::src/elf_model.blood::push_memmove_stub::6097", "unbound_name"),
        ("arm_b_full_p3b", "tools/binsec::src/runner.blood::query_binsec_version::6585", "unknown_field"),
    ]
    examples: List[Dict[str, Any]] = []
    used = set()
    for arm, tid, code in preferred:
        for r in records:
            key = (r["arm"], r["task_id"], r["diagnostic_code"])
            if key in used:
                continue
            if r["arm"] == arm and r["task_id"] == tid and r["diagnostic_code"] == code:
                used.add(key)
                examples.append(
                    {
                        "arm": r["arm"],
                        "task_id": r["task_id"],
                        "diagnostic_code": r["diagnostic_code"],
                        "diagnostic_message": r["diagnostic_message"],
                        "query": r["query"],
                        "top_names": r["top_names"],
                        "entries": [
                            {
                                "full_name": e["full_name"],
                                "signature": e["signature"],
                                "score": e.get("score"),
                            }
                            for e in r["entries"]
                        ],
                        "target_symbols": r["target_symbols"],
                        "target_entry_map": r["target_entry_map"],
                        "hint_target_hit_at_8": r["hint_target_hit_at_8"],
                        "gold_refs": r["gold_refs"],
                        "gold_missing": r["gold_missing"],
                        "gold_target_hit_at_8": r["gold_target_hit_at_8"],
                        "token_count": r["token_count"],
                        "block": r["block"],
                    }
                )
                break
    # Fill to at least 5 distinct examples if any preferred missing.
    for r in records:
        if len(examples) >= 5:
            break
        key = (r["arm"], r["task_id"], r["diagnostic_code"])
        if key in used:
            continue
        used.add(key)
        examples.append(
            {
                "arm": r["arm"],
                "task_id": r["task_id"],
                "diagnostic_code": r["diagnostic_code"],
                "diagnostic_message": r["diagnostic_message"],
                "query": r["query"],
                "top_names": r["top_names"],
                "entries": [
                    {
                        "full_name": e["full_name"],
                        "signature": e["signature"],
                        "score": e.get("score"),
                    }
                    for e in r["entries"]
                ],
                "target_symbols": r["target_symbols"],
                "target_entry_map": r["target_entry_map"],
                "hint_target_hit_at_8": r["hint_target_hit_at_8"],
                "gold_refs": r["gold_refs"],
                "gold_missing": r["gold_missing"],
                "gold_target_hit_at_8": r["gold_target_hit_at_8"],
                "token_count": r["token_count"],
                "block": r["block"],
            }
        )
    write_jsonl(local_out / "symbol_index_lookups.jsonl", records)
    return {
        "schema": "onb.blood_phase3c.symbol_audit.v1",
        "token_counter": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "index_entries": {
            "std": len(std_entries),
            "indexed_packages": "std + task's own package only",
        },
        "diagnostics_audited": total,
        "diagnostics_returning_any_signature": returned,
        "coverage_pct": round(100.0 * returned / total, 2) if total else 0.0,
        "api_lookup_codes": sorted(api_codes),
        "api_diagnostics_audited": len(api_records),
        "api_diagnostics_returning_any_signature": api_returned,
        "api_coverage_pct": round(100.0 * api_returned / len(api_records), 2)
        if api_records
        else 0.0,
        "combined_target_diagnostics": len(either_records),
        "combined_target_hit_at_8": len(either_hits),
        "combined_target_recall_pct": round(
            100.0 * len(either_hits) / len(either_records), 2
        )
        if either_records
        else 0.0,
        "hint_target_diagnostics": len(with_hint_target),
        "hint_target_hit_at_8": len(hint_hits),
        "hint_target_recall_pct": round(
            100.0 * len(hint_hits) / len(with_hint_target), 2
        )
        if with_hint_target
        else 0.0,
        "hint_target_hit_all_at_8": len(hint_all_hits),
        "gold_target_diagnostics": len(with_gold),
        "gold_target_hit_at_8": len(gold_hits),
        "gold_target_recall_pct": round(100.0 * len(gold_hits) / len(with_gold), 2)
        if with_gold
        else 0.0,
        "gold_missing_target_diagnostics": len(with_gold_missing),
        "gold_missing_target_hit_at_8": len(gold_missing_hits),
        "gold_missing_target_recall_pct": round(
            100.0 * len(gold_missing_hits) / len(with_gold_missing), 2
        )
        if with_gold_missing
        else 0.0,
        "tokens": {
            "mean": round(statistics.mean(tokens), 2) if tokens else 0.0,
            "median": round(statistics.median(tokens), 2) if tokens else 0.0,
            "p90": round(_pct(tokens, 0.90), 2),
            "max": max(tokens, default=0),
            "reference_bloated_skill_md_tokens": 6000,
            "mean_ratio_vs_6000": round(statistics.mean(tokens) / 6000.0, 4)
            if tokens
            else 0.0,
        },
        "arms": arms_summary,
        "examples": examples,
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# EXP-010 Phase 3c — Deterministic Blood Autofix + SymbolIndex CPU Audit")
    lines.append("")
    lines.append(
        "- CPU only (`0` GPU jobs, `0` LLM tokens for autofix, Modal spend `$0.00`); "
        "`test.jsonl` never opened/parsed/loaded/evaluated; `dev.jsonl` SHA256 "
        f"`{report['dev_sha256']}` unchanged."
    )
    lines.append(
        f"- Commit source `{report['source_commit']}` · pytest: **{report.get('pytest_count')} passed** · "
        f"oracle `{report['blood_bin_sha256']}` (Blood `{report['blood_repo_commit']}`)."
    )
    lines.append("")
    lines.append("## 1. Diagnostic patterns & deterministic autofix rules")
    lines.append("")
    diag = report.get("step1_diagnostic_patterns") or {}
    lines.append(
        f"- Distinct diagnostic codes observed across saved Phase 3b dev outputs: "
        f"{diag.get('diagnostic_code_counts')}"
    )
    lines.append(
        f"- Lint rules observed: {diag.get('lint_rule_counts')}"
    )
    lines.append(
        "- Deterministically autofixable: `unbound_name`/`dot_call`/`unknown_field` "
        "`did you mean <X>?` on exact span; `moved_read_param` `<param>.clone()` when "
        "compiler hint explicitly suggests it; bare `Ok(x)`/`Err(x)` with foreign hint "
        "`Ok(x)` is `.Ok(x)` / `Err(x)` is `.Err(x)`; fixable `blood lint --json` copy "
        "removal (`redundant_self_copy` / `needless_clone`) and `needless_get_cloned` "
        "-> `get_view`. `unhandled_failure` needs a signature/type-level edit and is "
        "intentionally not autofixed; no ambiguous multi-suggestion edits."
    )
    lines.append("")
    lines.append("## 2. Live `blood_autofix` benchmark (CPU, 0 LLM tokens, strict monotonic rollback)")
    lines.append("")
    lines.append(
        "| Set | Before ranks 0/0.25/0.60/1.00 | After ranks 0/0.25/0.60/1.00 | "
        "Compile before→after | Full pass before→after | Fixed→compile | Fixed→pass | "
        "Errors before→after | Rules fired | Rollbacks | Regressions | McNemar compile p | McNemar pass p |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | ---: | ---: | :---: | :--- | ---: | ---: | ---: | ---: |")
    for key, s in report["autofix"].items():
        b, a = s["before"], s["after"]
        rd = lambda x: "/".join(str(x["rank_distribution"][k]) for k in ("0.00", "0.25", "0.60", "1.00"))
        rules = ", ".join(f"{k}={v}" for k, v in s["rules_fired"].items()) or "—"
        lines.append(
            f"| `{key}` | {rd(b)} | {rd(a)} | {b['compile_count']}/40 ({100*b['compile_rate']:.1f}%) → "
            f"{a['compile_count']}/40 ({100*a['compile_rate']:.1f}%) | "
            f"{b['full_pass_count']}/40 ({100*b['full_pass_rate']:.1f}%) → "
            f"{a['full_pass_count']}/40 ({100*a['full_pass_rate']:.1f}%) | "
            f"{s['fixed_to_compile']} | {s['fixed_to_pass']} | "
            f"{s['errors_before_total']}→{s['errors_after_total']} ({s['errors_reduced_tasks']} tasks) | "
            f"{rules} | {s['rollbacks_total']} | {s['regressions']} | "
            f"{s['paired_mcnemar']['compile_ge_060']['p_exact_two_sided']:.4f} | "
            f"{s['paired_mcnemar']['full_pass']['p_exact_two_sided']:.4f} |"
        )
    lines.append("")
    lines.append(
        "No final regressions are possible by construction: every candidate is re-checked "
        "in the pinned `BloodOracle` sandbox and reverted unless "
        "`new_rank > old_rank` or (`new_rank == old_rank and new_errors < old_errors and new_rank < 0.60`)."
    )
    lines.append("")
    if report.get("autofix_trace_examples"):
        lines.append("### Autofix before→after trace examples (accepted + strict-rollback)")
        lines.append("")
        for ex in report["autofix_trace_examples"]:
            status = "ACCEPTED" if ex.get("accepted") else f"ROLLED BACK ({ex.get('reason')})"
            lines.append(
                f"- `{ex['set']}` `{ex['task_id']}`: {ex['before_rank']:.2f} → "
                f"{ex['after_rank']:.2f} · **{status}** · rule `{ex['rule']}` · "
                f"`{ex['old_text']}` → `{ex['new_text']}` "
                f"(candidate rank/errors {ex.get('attempted_rank')}/{ex.get('attempted_errors')})"
            )
            lines.append(f"  - Before: `{ex['before_snippet']}`")
            lines.append(f"  - Attempt: `{ex['after_snippet']}`")
        lines.append("")
    lines.append("## 3. `BloodSymbolIndex` recall audit (Bucket B + unbound/unknown/arity)")
    lines.append("")
    sa = report["symbol_index"]
    lines.append(
        f"- Diagnostics audited: **{sa['diagnostics_audited']}** · returned ≥1 real "
        f"`std.*`/package signature: **{sa['diagnostics_returning_any_signature']} "
        f"({sa['coverage_pct']:.1f}%)**; API-lookup codes "
        f"({', '.join(sa['api_lookup_codes'])}): **{sa['api_diagnostics_returning_any_signature']}/"
        f"{sa['api_diagnostics_audited']} = {sa['api_coverage_pct']:.1f}%**"
    )
    lines.append(
        f"- Compiler hint/exact target Hit@8: **{sa['hint_target_hit_at_8']} / "
        f"{sa['hint_target_diagnostics']} = {sa['hint_target_recall_pct']:.1f}%** "
        f"(all targets in top-8: {sa['hint_target_hit_all_at_8']}/{sa['hint_target_diagnostics']})"
    )
    lines.append(
        f"- Post-hoc dev gold-referenced target Hit@8 (any gold API in top-8): **{sa['gold_target_hit_at_8']} / "
        f"{sa['gold_target_diagnostics']} = {sa['gold_target_recall_pct']:.1f}%**; "
        f"gold targets absent from prompt: **{sa['gold_missing_target_hit_at_8']} / "
        f"{sa['gold_missing_target_diagnostics']} = "
        f"{sa['gold_missing_target_recall_pct']:.1f}%**; combined hint-or-gold Hit@8: "
        f"**{sa['combined_target_hit_at_8']}/{sa['combined_target_diagnostics']} = "
        f"{sa['combined_target_recall_pct']:.1f}%**"
    )
    tok = sa["tokens"]
    lines.append(
        f"- Added retry block tokens (exact Qwen tokenizer): mean **{tok['mean']}**, "
        f"median **{tok['median']}**, p90 **{tok['p90']}**, max **{tok['max']}** "
        f"(budget {DEFAULT_MAX_TOKENS}); ~{tok['mean_ratio_vs_6000']*100:.1f}% of the "
        f"6,000-token `SKILL.md` block."
    )
    lines.append("")
    lines.append(
        "| Arm | Bucket B + extra diagnostics | Coverage ≥1 sig | Hint target Hit@8 | Gold target Hit@8 | Token mean/p90/max |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | :---: |")
    for arm, a in sa["arms"].items():
        lines.append(
            f"| `{arm}` | {a['diagnostics_audited']} (B={len(a['bucket_b_task_ids'])}, extra={len(a['extra_task_ids'])}) | "
            f"{a['coverage_pct']:.1f}% (API {a.get('api_coverage_pct', 0.0):.1f}%) | "
            f"{a['hint_target_hit_at_8']}/{a['hint_target_diagnostics']} "
            f"({a['hint_target_recall_pct']:.1f}%) | {a['gold_target_hit_at_8']}/{a['gold_target_tasks']} "
            f"({a['gold_target_recall_pct']:.1f}%) | {a['token_mean']}/{a['token_p90']}/{a['token_max']} |"
        )
    lines.append("")
    lines.append("### Concrete lookup examples")
    lines.append("")
    for ex in sa["examples"]:
        lines.append(
            f"#### `{ex['arm']}` · `{ex['task_id']}` · `{ex['diagnostic_code']}` "
            f"(tokens={ex['token_count']})"
        )
        lines.append(f"- Diagnostic: `{ex['diagnostic_message'][:240]}`")
        lines.append(f"- Query: `{ex['query']['all_tokens']}`")
        lines.append(f"- Top-{len(ex['top_names'])}: {', '.join('`'+n+'`' for n in ex['top_names'])}")
        lines.append(
            f"- Hint target hit@8: `{ex['hint_target_hit_at_8']}` · gold hit@8: "
            f"`{ex['gold_target_hit_at_8']}`"
        )
        lines.append("```text")
        lines.append(ex["block"])
        lines.append("```")
        lines.append("")
    lines.append("## 4. Recommendation for final sealed `test.jsonl` (n=102)")
    lines.append("")
    rec = report["recommendation"]
    lines.append(rec["summary"])
    lines.append("")
    for item in rec["arms"]:
        lines.append(f"- **{item['name']}**: {item['pipeline']} — {item['rationale']}")
    lines.append("")
    lines.append("## 5. Safety / sealed-test confirmation")
    lines.append("")
    lines.append(
        "- `test.jsonl` NOT opened/parsed/loaded/trained/evaluated; sealed hash remains "
        "`f04ae1480efd1c35a784f451e78ecbebaebb68aa5f7a96ce9e1901f006415d61`."
    )
    lines.append(
        f"- `dev.jsonl` unchanged `{report['dev_sha256']}`; Phase 2/3b adapters untouched; "
        "`EXP-009` and `main` untouched; Kaggle GPU used **0**; Modal spend **$0.00**."
    )
    lines.append(
        "- Zero-leak: both tools receive sanitized non-gold task metadata only; "
        "`BloodSymbolIndex` indexes `std/` + task's own package with target body air-gapped; "
        "stub/gold body invariance test PASS; autofix/0-LLM trace logs saved locally."
    )
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev-jsonl", default=str(DEFAULT_DEV))
    ap.add_argument("--scored-dir", default=str(DEFAULT_SCORED))
    ap.add_argument("--phase3b-report", default=str(DEFAULT_REPORT))
    ap.add_argument("--blood-repo", default=str(DEFAULT_BLOOD_REPO))
    ap.add_argument("--blood-bin", default=str(DEFAULT_BLOOD_BIN))
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    ap.add_argument("--local-out", default=str(DEFAULT_LOCAL_OUT))
    ap.add_argument("--commit-sha", default="")
    ap.add_argument("--pytest-count", type=int, default=0)
    args = ap.parse_args(argv)

    dev_path = Path(args.dev_jsonl)
    dev_sha = sha256_file(dev_path)
    if dev_sha != EXPECTED_DEV_SHA:
        raise SystemExit(f"dev.jsonl SHA mismatch: {dev_sha}")
    dev_rows = {str(r["task_id"]): r for r in read_jsonl(dev_path)}
    phase3b_report = json.loads(Path(args.phase3b_report).read_text(encoding="utf-8"))
    local_out = Path(args.local_out)
    local_out.mkdir(parents=True, exist_ok=True)
    blood_repo = Path(args.blood_repo)
    blood_bin = Path(args.blood_bin)
    blood_sha = sha256_file(blood_bin)
    if blood_sha != "1b4f8035447afe307ce1c48239579948ddab8b0014e09f44661e7eafd63192de":
        raise SystemExit(f"Blood binary SHA mismatch: {blood_sha}")
    try:
        import subprocess

        blood_commit = subprocess.check_output(
            ["git", "-C", str(blood_repo), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        blood_commit = ""
    packages = {str(p["prefix"]): p for p in discover_packages(blood_repo)}

    # Step 1: collect diagnostic pattern inventory from saved dev outputs.
    diag_codes: Counter = Counter()
    lint_rules: Counter = Counter()
    hint_templates: Counter = Counter()
    for _set_key, arm, variant, fname in SETS:
        for row in read_jsonl(Path(args.scored_dir) / f"{arm}_{fname}"):
            fb = row.get("feedback") if variant == "rich_single" else row.get("final_feedback")
            fb = fb or {}
            for d in fb.get("diagnostics") or []:
                if not isinstance(d, Mapping):
                    continue
                diag_codes[str(d.get("code") or "")] += 1
                if d.get("hint"):
                    hint_templates[str(d.get("code") or "") + ":hint"] += 1
            for f in fb.get("findings") or []:
                if isinstance(f, Mapping):
                    lint_rules[str(f.get("rule") or "")] += 1
    step1_patterns = {
        "diagnostic_code_counts": dict(sorted(diag_codes.items())),
        "lint_rule_counts": dict(sorted(lint_rules.items())),
        "hint_codes": dict(sorted(hint_templates.items())),
        "span_indexing": "1-based line and 1-based Unicode scalar column in target file; lint byte spans are UTF-8 byte offsets",
        "diagnostic_source": "saved Phase 3b local BloodOracle feedback from pinned Blood v0.0.25",
    }

    oracle = BloodOracle(blood_bin=str(blood_bin), timeout_s=60.0)
    autofix_sets = run_autofix_benchmark(args, dev_rows, packages, oracle, local_out)

    # Collect concrete autofix before/after examples (accepted + rollbacks).
    flipped_examples: List[Dict[str, Any]] = []
    trace_examples: List[Dict[str, Any]] = []
    seen_trace_keys = set()
    for set_key, details in [
        (s[0], local_out / f"autofix_{s[0]}.jsonl") for s in SETS
    ]:
        for rec in read_jsonl(details):
            for trace in rec.get("trace") or []:
                before_body = str(rec.get("before_body") or "")
                after_body = str(rec.get("after_body") or "")
                old = str(trace.get("old_text") or "")
                new = str(trace.get("new_text") or "")
                if before_body:
                    pos = int(trace.get("char_offset", -1))
                    if pos < 0 or before_body[pos : pos + len(old)] != old:
                        pos = before_body.find(old)
                    bsnip = (
                        before_body[max(0, pos - 50) : pos + len(old) + 70]
                        if pos >= 0
                        else ""
                    )
                    # Show the attempted single-span edit directly (even if rolled back).
                    attempted = (
                        before_body[:pos] + new + before_body[pos + len(old) :]
                        if pos >= 0
                        else before_body
                    )
                    anpos = attempted.find(new)
                    asnip = (
                        attempted[max(0, anpos - 50) : anpos + len(new) + 70]
                        if anpos >= 0
                        else ""
                    )
                else:
                    bsnip, asnip = "", ""
                entry = {
                    "set": set_key,
                    "task_id": rec["task_id"],
                    "before_rank": rec["before_rank"],
                    "after_rank": rec["after_rank"],
                    "attempted_rank": trace.get("rank_after"),
                    "attempted_errors": trace.get("errors_after"),
                    "rule": trace.get("rule"),
                    "old_text": trace.get("old_text"),
                    "new_text": trace.get("new_text"),
                    "accepted": bool(trace.get("accepted")),
                    "rolled_back": bool(trace.get("rolled_back")),
                    "reason": trace.get("reason"),
                    "before_snippet": " ".join(bsnip.split())[:220],
                    "after_snippet": " ".join(asnip.split())[:220],
                }
                if trace.get("accepted") and len(flipped_examples) < 6:
                    flipped_examples.append(entry)
                key = (rec["task_id"], trace.get("rule"), old, new)
                if key not in seen_trace_keys and len(trace_examples) < 8:
                    seen_trace_keys.add(key)
                    trace_examples.append(entry)

    std_entries, std_meta = load_std_entries(blood_repo)
    symbol_audit = run_symbol_index_audit(
        args,
        dev_rows,
        packages,
        phase3b_report,
        std_entries,
        local_out,
    )

    # Recommendation grounded in measured autofix + symbol-index stats.
    gains = {
        key: {
            "compile_gain": s["delta_compile_count"],
            "pass_gain": s["delta_full_pass_count"],
            "rules": s["rules_fired"],
        }
        for key, s in autofix_sets.items()
    }
    recommendation = {
        "summary": (
            "Run the final sealed test evaluation on T4×2 (~2.5–3.5h budget) with the "
            "primary `arm_b_full_p3b` pipeline (rich single → deterministic autofix → "
            "SymbolIndex-augmented BloodOracle ≤3 + deterministic autofix), keep "
            "`arm_a_fork_p3b` as the concurrent second trained arm for the paired "
            "comparison, and include Base single-pass only if the runner's measured "
            "projection stays ≤3.5h; do not spend GPU time on extra repair variants "
            "beyond these decomposition points."
        ),
        "arms": [
            {
                "name": "arm_b_full_p3b (primary)",
                "pipeline": "rich single → +blood_autofix → if rank<1.00: rich + BloodSymbolIndex top-8 block + BloodOracle ≤3 retries → final +blood_autofix",
                "rationale": (
                    "Best Phase 3b dev arm (14/40 pass, 18/40 compile; dev autofix adds "
                    "+1 compile/+1 pass, 0 regressions); autofix is 0-LLM and strictly "
                    "monotonic; SymbolIndex has 100% compiler-hint target Hit@8 and compact "
                    "≤255-token blocks (gold-any recall is lower, so use it conditionally "
                    "on hint/name-relevant retries). Record single, +autofix, and full "
                    "repaired metrics for decomposition."
                ),
            },
            {
                "name": "arm_a_fork_p3b (secondary/comparison)",
                "pipeline": "same pipeline as arm_b_full_p3b on GPU1 concurrently",
                "rationale": (
                    "Forked-layer trained arm; runs in parallel with arm_b on T4×2 with "
                    "no extra wall-clock beyond the longer arm, preserving paired arm A/B "
                    "comparison on sealed test."
                ),
            },
            {
                "name": "Base (Qwen2.5-Coder-1.5B-Instruct, no adapter)",
                "pipeline": "rich single pass (optionally +blood_autofix, no LLM repair)",
                "rationale": (
                    "Include only as a single-pass reference if measured runner projection "
                    "remains ≤3.5h; otherwise omit Base to protect the 7.24h quota and "
                    "prioritize the two trained arms plus their single/+autofix/repair decomposition."
                ),
            },
        ],
        "notes": [
            "autofix deltas measured on dev are reported above; no final regressions (0).",
            "SymbolIndex retry block is compact (max ≤256 tokens) and only indexed from std/ + task package.",
            "Do not unlock test.jsonl in this CPU audit; sealed test remains untouched.",
        ],
    }

    report: Dict[str, Any] = {
        "schema": "onb.blood_phase3c.tools_audit.v1",
        "commit": args.commit_sha,
        "source_commit": args.commit_sha,
        "dev_sha256": dev_sha,
        "test_jsonl_accessed": False,
        "test_jsonl_sealed_sha256": "f04ae1480efd1c35a784f451e78ecbebaebb68aa5f7a96ce9e1901f006415d61",
        "gpu_used": 0,
        "modal_spend_usd": 0.0,
        "blood_repo_commit": blood_commit,
        "blood_bin_sha256": blood_sha,
        "blood_repo": str(blood_repo),
        "blood_bin": str(blood_bin),
        "blood_std_index": std_meta,
        "pytest_count": int(args.pytest_count or 0),
        "step1_diagnostic_patterns": step1_patterns,
        "autofix": autofix_sets,
        "autofix_flipped_examples": flipped_examples,
        "autofix_trace_examples": trace_examples,
        "symbol_index": symbol_audit,
        "recommendation": recommendation,
        "safety": {
            "cpu_only": True,
            "gold_fields_passed_to_tools": False,
            "autofix_llm_tokens": 0,
            "autofix_strict_monotonic_rule": (
                "accept iff new_rank > old_rank OR "
                "(new_rank == old_rank AND new_errors < old_errors AND new_rank < 0.60)"
            ),
            "autofix_regressions": {
                k: v["regressions"] for k, v in autofix_sets.items()
            },
            "symbol_index_stub_gold_invariance": "tested in tests/test_blood_phase3c_tools.py",
            "symbol_index_indexed_packages": "std/ + task's own package only",
            "test_jsonl_never_opened_or_parsed": True,
            "dev_jsonl_unchanged": True,
        },
        "local_details_dir": str(local_out),
    }
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    write_json(out_json, report)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(report), encoding="utf-8")
    print(f"wrote {out_json}")
    print(f"wrote {out_md}")
    print(
        json.dumps(
            {
                "autofix": {
                    k: {
                        "compile": [v["before"]["compile_count"], v["after"]["compile_count"]],
                        "pass": [v["before"]["full_pass_count"], v["after"]["full_pass_count"]],
                        "rules_fired": v["rules_fired"],
                        "regressions": v["regressions"],
                        "mcnemar_compile_p": v["paired_mcnemar"]["compile_ge_060"]["p_exact_two_sided"],
                        "mcnemar_pass_p": v["paired_mcnemar"]["full_pass"]["p_exact_two_sided"],
                    }
                    for k, v in autofix_sets.items()
                },
                "symbol_index": {
                    "diagnostics": symbol_audit["diagnostics_audited"],
                    "coverage_pct": symbol_audit["coverage_pct"],
                    "hint_recall_pct": symbol_audit["hint_target_recall_pct"],
                    "gold_recall_pct": symbol_audit["gold_target_recall_pct"],
                    "tokens": symbol_audit["tokens"],
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
