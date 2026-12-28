#!/usr/bin/env python
"""EXP-009 v2: on-policy harvest, Verifier/Repairer v2 training, dev gates.

Stages:
  harvest  Frozen v1 Proposer on unseen harvest pool + dev_gate (batched,
           parity-checked) -> real SqlOracle rank/status + offline EX labels.
  train    Train ONLY Verifier v2 and Repairer v2 from real on-policy labels;
           Proposer stays frozen v1; saves to separate adapters_v2/.
  gate     Score v1 vs v2 Verifier and v1 vs v2 Repairer on dev_onpolicy with
           exact verifier logit-gap telemetry.

No test_eval path is invoked by this script.  Modal spend is always $0.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onb_swarm.pipeline import (  # noqa: E402
    RoleSpec,
    _encode_examples,
    cleanup_gpu_memory,
    frozen_prefill_continuation_logits,
    select_compute_dtype,
    train_lora_cartridge,
    verify_cartridge,
)
from onb_swarm.sql_oracle import SqlOracle  # noqa: E402
from experiments.text2sql_swarm.dataset import (  # noqa: E402
    DEFAULT_SEED,
    build_proposer_prompt,
    build_repairer_prompt,
    build_verifier_prompt,
)
from experiments.text2sql_swarm.v2_dataset import (  # noqa: E402
    DEFAULT_HARVEST_TARGET,
    DEFAULT_SYNTHETIC_NO_FRACTION,
    DEFAULT_VERIFIER_V2_PAIRS,
    EXEC_OK_VERIFIER_REJECTION_MESSAGE,
    build_repairer_v2_rows,
    build_verifier_v2_rows,
    format_repairer_feedback,
    normalize_sql_identity,
)
from experiments.text2sql_swarm.scripts.exp009_text2sql_kaggle import (  # noqa: E402
    MODEL,
    HostRoleBackend,
    _extract_sql,
)

EXPECTED_V1_PROPOSER_SHA256 = (
    "1868a869b22e1da04e984fe13c238109b984a536347635e00ef0706f266279ca"
)
EXPECTED_V1_VERIFIER_SHA256 = (
    "68af7f4c945396136929d241d002add55ffce8627a7849666d0c8a8dcd950e54"
)
EXPECTED_V1_REPAIRER_SHA256 = (
    "9f4a0b05c80ea3e314dc1de0f22a98e2fc1cee326410514575b66d01cf7ef10c"
)

V2_CHUNK = 100


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(x)))))


def _gpu_mem_mb(torch: Any) -> Dict[str, Optional[float]]:
    if not torch.cuda.is_available():
        return {"allocated_mb": None, "reserved_mb": None}
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    return {
        "allocated_mb": round(float(torch.cuda.memory_allocated() / (1024 * 1024)), 3),
        "reserved_mb": round(float(torch.cuda.memory_reserved() / (1024 * 1024)), 3),
    }


# ---------------------------------------------------------------------------
# Pure metric helpers (CPU-testable)
# ---------------------------------------------------------------------------


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    n = len(scores)
    n_pos = sum(1 for y in labels if y)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = sorted(range(n), key=lambda i: float(scores[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and float(scores[order[j + 1]]) == float(scores[order[i]]):
            j += 1
        avg_rank = ((i + 1) + (j + 1)) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    sum_pos = sum(ranks[i] for i, y in enumerate(labels) if y)
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def verifier_metrics_at_tau(
    rows: Sequence[Mapping[str, Any]],
    gaps: Sequence[float],
    tau: float,
) -> Dict[str, Any]:
    y_true = [1 if bool(r.get("proposer_ex")) else 0 for r in rows]
    y_pred = [1 if float(g) >= float(tau) else 0 for g in gaps]
    tp = sum(1 for y, p in zip(y_true, y_pred) if y and p)
    fp = sum(1 for y, p in zip(y_true, y_pred) if (not y) and p)
    fn = sum(1 for y, p in zip(y_true, y_pred) if y and (not p))
    tn = sum(1 for y, p in zip(y_true, y_pred) if (not y) and (not p))
    n = len(rows)
    yes_recall = tp / (tp + fn) if (tp + fn) else 0.0
    no_recall = tn / (tn + fp) if (tn + fp) else 0.0
    far_invalid = fp / (fp + tn) if (fp + tn) else 0.0
    precision_yes = tp / (tp + fp) if (tp + fp) else 0.0
    precision_no = tn / (tn + fn) if (tn + fn) else 0.0
    f1_yes = (
        2 * precision_yes * yes_recall / (precision_yes + yes_recall)
        if (precision_yes + yes_recall)
        else 0.0
    )
    f1_no = (
        2 * precision_no * no_recall / (precision_no + no_recall)
        if (precision_no + no_recall)
        else 0.0
    )
    silent_idx = [
        i for i, r in enumerate(rows)
        if (not bool(r.get("proposer_ex")))
        and abs(float(r.get("proposer_rank", -1.0)) - 1.0) <= 1e-9
        and str(r.get("proposer_status", "")) == "exec_ok"
    ]
    oracle_err_idx = [
        i for i, r in enumerate(rows)
        if (not bool(r.get("proposer_ex")))
        and i not in set(silent_idx)
    ]
    silent_recall = (
        sum(1 for i in silent_idx if y_pred[i] == 0) / len(silent_idx)
        if silent_idx else None
    )
    oracle_recall = (
        sum(1 for i in oracle_err_idx if y_pred[i] == 0) / len(oracle_err_idx)
        if oracle_err_idx else None
    )
    return {
        "tau": float(tau),
        "p_yes_threshold": _sigmoid(float(tau)),
        "n": n,
        "confusion_yes_positive": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        },
        "yes_recall_sensitivity": round(yes_recall, 6),
        "no_recall_specificity": round(no_recall, 6),
        "false_accept_rate_on_invalid": round(far_invalid, 6),
        "rejection_rate": round((fn + tn) / n, 6) if n else 0.0,
        "acceptance_rate": round((tp + fp) / n, 6) if n else 0.0,
        "precision_yes": round(precision_yes, 6),
        "precision_no_reject": round(precision_no, 6),
        "f1_yes": round(f1_yes, 6),
        "f1_no_reject": round(f1_no, 6),
        "balanced_accuracy": round((yes_recall + no_recall) / 2.0, 6),
        "youden_j": round(yes_recall + no_recall - 1.0, 6),
        "predicted_counts": {
            "YES": int(sum(y_pred)),
            "NO": int(n - sum(y_pred)),
        },
        "silent_exec_ok_n": len(silent_idx),
        "silent_exec_ok_reject_recall": (
            round(silent_recall, 6) if silent_recall is not None else None
        ),
        "oracle_error_n": len(oracle_err_idx),
        "oracle_error_reject_recall": (
            round(oracle_recall, 6) if oracle_recall is not None else None
        ),
    }


def select_best_tau(
    rows: Sequence[Mapping[str, Any]],
    gaps: Sequence[float],
) -> Dict[str, Any]:
    """Choose logit-gap threshold maximizing Youden J (balanced accuracy)."""
    values = sorted({float(g) for g in gaps})
    candidates = [float(v) for v in values]
    candidates.append((max(values) + 1.0) if values else 0.0)
    best: Optional[Tuple[Tuple[float, float, float, float], Dict[str, Any]]] = None
    for tau in candidates:
        m = verifier_metrics_at_tau(rows, gaps, tau)
        key = (
            float(m["youden_j"]),
            float(m["balanced_accuracy"]),
            float(m["f1_yes"]),
            -abs(float(tau)),
        )
        if best is None or key > best[0]:
            best = (key, m)
    if best is None:
        return verifier_metrics_at_tau(rows, gaps, 0.0)
    return best[1]


def summarize_verifier_gate(
    rows: Sequence[Mapping[str, Any]],
    gaps: Sequence[float],
) -> Dict[str, Any]:
    labels = [1 if bool(r.get("proposer_ex")) else 0 for r in rows]
    overall_auc = roc_auc(gaps, labels)
    silent_rows: List[Mapping[str, Any]] = []
    silent_gaps: List[float] = []
    silent_labels: List[int] = []
    for r, g in zip(rows, gaps):
        is_ex1 = bool(r.get("proposer_ex"))
        is_silent_no = (
            not is_ex1
            and abs(float(r.get("proposer_rank", -1.0)) - 1.0) <= 1e-9
            and str(r.get("proposer_status", "")) == "exec_ok"
        )
        if is_ex1 or is_silent_no:
            silent_rows.append(r)
            silent_gaps.append(float(g))
            silent_labels.append(1 if is_ex1 else 0)
    silent_auc = roc_auc(silent_gaps, silent_labels)
    tau0 = verifier_metrics_at_tau(rows, gaps, 0.0)
    tau_best = select_best_tau(rows, gaps)
    return {
        "n": len(rows),
        "label_counts": {
            "EX_1_YES": sum(labels),
            "EX_0_NO": len(labels) - sum(labels),
        },
        "overall_roc_auc": round(overall_auc, 6) if overall_auc is not None else None,
        "silent_subset_n": len(silent_rows),
        "silent_subset_pos_yes": sum(silent_labels),
        "silent_subset_neg_silent_no": len(silent_labels) - sum(silent_labels),
        "silent_error_roc_auc": (
            round(silent_auc, 6) if silent_auc is not None else None
        ),
        "tau_zero": tau0,
        "tau_calibrated": tau_best,
        "best_tau": float(tau_best["tau"]),
        "best_tau_p_yes": float(tau_best["p_yes_threshold"]),
        "score_definition": "logit_gap = logit(YES) - logit(NO) at first continuation token; frozen LoRA-OFF prefill + LoRA-ON final refresh",
    }


def summarize_repairs(
    records: Sequence[Mapping[str, Any]],
    *,
    version: str,
    subset_predicate: Callable[[Mapping[str, Any]], bool],
) -> Dict[str, Any]:
    picked = [r for r in records if subset_predicate(r)]
    n = len(picked)
    key = f"repairer_{version}"
    duplicate_exact = sum(1 for r in picked if r[key]["duplicate_patch_exact"])
    duplicate_norm = sum(1 for r in picked if r[key]["duplicate_patch_normalized"])
    substantive = sum(1 for r in picked if r[key]["substantive_edit"])
    empty = sum(1 for r in picked if not str(r[key]["repaired_sql"]).strip())
    fixed = sum(1 for r in picked if r[key]["ex_fixed"])
    rank_improved = sum(1 for r in picked if r[key]["rank_improved"])
    ex_regressed = sum(1 for r in picked if r[key]["ex_regressed"])
    status_counts: Dict[str, int] = {}
    for r in picked:
        st = str(r[key]["repaired_status"])
        status_counts[st] = status_counts.get(st, 0) + 1
    fp_rows = [r for r in picked if bool(r.get("proposer_ex"))]
    fp_regressed = sum(1 for r in fp_rows if r[key]["ex_regressed"])
    fp_substantive = sum(1 for r in fp_rows if r[key]["substantive_edit"])
    return {
        "version": version,
        "n": n,
        "duplicate_patch_exact": duplicate_exact,
        "duplicate_patch_exact_rate": round(duplicate_exact / n, 6) if n else 0.0,
        "duplicate_patch_normalized": duplicate_norm,
        "duplicate_patch_normalized_rate": round(duplicate_norm / n, 6) if n else 0.0,
        "substantive_edit": substantive,
        "substantive_edit_rate": round(substantive / n, 6) if n else 0.0,
        "empty_repair": empty,
        "ex_fixed": fixed,
        "ex_fixed_rate": round(fixed / n, 6) if n else 0.0,
        "rank_improved": rank_improved,
        "rank_improved_rate": round(rank_improved / n, 6) if n else 0.0,
        "ex_regressed": ex_regressed,
        "ex_regressed_rate": round(ex_regressed / n, 6) if n else 0.0,
        "repairer_false_positive_rows": len(fp_rows),
        "repairer_false_positive_ex_regressed": fp_regressed,
        "repairer_false_positive_ex_regressed_rate": (
            round(fp_regressed / len(fp_rows), 6) if fp_rows else None
        ),
        "repairer_false_positive_substantive": fp_substantive,
        "oracle_status_counts": dict(sorted(status_counts.items())),
    }


# ---------------------------------------------------------------------------
# Harvest
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    return _sha256(path)


def _assert_v1_proposer_hash(adapters_dir: Path) -> Dict[str, Any]:
    adapter_model = adapters_dir / "proposer" / "adapter_model.safetensors"
    if not adapter_model.is_file():
        raise FileNotFoundError(f"missing frozen v1 proposer adapter: {adapter_model}")
    digest = _sha256_file(adapter_model)
    ok = digest == EXPECTED_V1_PROPOSER_SHA256
    if not ok:
        raise RuntimeError(
            f"frozen v1 proposer SHA256 mismatch: actual={digest} "
            f"expected={EXPECTED_V1_PROPOSER_SHA256}"
        )
    return {
        "path": str(adapter_model),
        "sha256": digest,
        "expected_sha256": EXPECTED_V1_PROPOSER_SHA256,
        "matched": True,
        "size": int(adapter_model.stat().st_size),
    }


def _load_combined_harvest_items(
    data_dir: Path, harvest_dir: Path
) -> List[Dict[str, Any]]:
    harvest_rows = _read_jsonl(harvest_dir / "harvest_pool.jsonl")
    dev_rows = _read_jsonl(data_dir / "dev_gate.jsonl")
    combined: List[Dict[str, Any]] = []
    for i, row in enumerate(harvest_rows):
        item = dict(row)
        item["split"] = "harvest_pool"
        item["row_index"] = i
        item["global_index"] = len(combined)
        item["task_id"] = f"harvest-{i:05d}"
        combined.append(item)
    for i, row in enumerate(dev_rows):
        item = dict(row)
        item["split"] = "dev_gate"
        item["row_index"] = i
        item["global_index"] = len(combined)
        item["task_id"] = f"dev-{i:05d}"
        combined.append(item)
    return combined


def _generate_texts_batched(
    host: HostRoleBackend,
    prompts: Sequence[str],
    *,
    adapter: str,
    max_new_tokens: int,
    batch_size: int,
    parity_check: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Batched greedy generation with sequential parity check + fallback."""
    prompts = [str(p) for p in prompts]
    if not prompts:
        return [], {
            "used_batch": True,
            "parity": {"checked": False, "n": 0, "all_matched": True},
        }
    parity_info: Dict[str, Any] = {"checked": False, "n": 0, "all_matched": True}
    use_batch = True
    if parity_check and len(prompts) >= 2:
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        parity_indices = [order[0], order[-1]]
        parity_prompts = [prompts[i] for i in parity_indices]
        seq = [
            host.generate_text(
                p,
                adapter=adapter,
                max_new_tokens=int(max_new_tokens),
                temperature=0.0,
            )
            for p in parity_prompts
        ]
        bat = host.generate_batch_text(
            parity_prompts,
            adapter=adapter,
            max_new_tokens=int(max_new_tokens),
            temperature=0.0,
        )
        matches = [
            seq[i]["text"] == bat[i]["text"]
            and int(seq[i]["generated_tokens"]) == int(bat[i]["generated_tokens"])
            for i in range(len(parity_prompts))
        ]
        parity_info = {
            "checked": True,
            "n": len(parity_prompts),
            "all_matched": bool(all(matches)),
            "matches": matches,
            "seq_tokens": [int(x["generated_tokens"]) for x in seq],
            "batch_tokens": [int(x["generated_tokens"]) for x in bat],
            "prompt_lengths": [len(p) for p in parity_prompts],
            "first_mismatch": (
                None
                if all(matches)
                else {
                    "seq_text": seq[matches.index(False)]["text"],
                    "batch_text": bat[matches.index(False)]["text"],
                }
            ),
        }
        use_batch = bool(all(matches))
    elif parity_check:
        # Singleton: compare batch-of-1 too.
        seq = host.generate_text(
            prompts[0],
            adapter=adapter,
            max_new_tokens=int(max_new_tokens),
            temperature=0.0,
        )
        bat = host.generate_batch_text(
            prompts[:1],
            adapter=adapter,
            max_new_tokens=int(max_new_tokens),
            temperature=0.0,
        )
        all_match = (
            seq["text"] == bat[0]["text"]
            and int(seq["generated_tokens"]) == int(bat[0]["generated_tokens"])
        )
        parity_info = {
            "checked": True,
            "n": 1,
            "all_matched": bool(all_match),
            "matches": [bool(all_match)],
        }
        use_batch = bool(all_match)

    outputs: List[Dict[str, Any]] = [None] * len(prompts)  # type: ignore[list-item]
    if use_batch:
        order_idx = sorted(range(len(prompts)), key=lambda i: len(prompts[i]), reverse=True)
        for start in range(0, len(order_idx), max(1, int(batch_size))):
            chunk_idx = order_idx[start : start + max(1, int(batch_size))]
            chunk_prompts = [prompts[i] for i in chunk_idx]
            chunk_out = host.generate_batch_text(
                chunk_prompts,
                adapter=adapter,
                max_new_tokens=int(max_new_tokens),
                temperature=0.0,
            )
            for i, out in zip(chunk_idx, chunk_out):
                outputs[i] = out
    else:
        for i, p in enumerate(prompts):
            outputs[i] = host.generate_text(
                p,
                adapter=adapter,
                max_new_tokens=int(max_new_tokens),
                temperature=0.0,
            )
    return outputs, {
        "used_batch": bool(use_batch),
        "parity": parity_info,
        "batch_size": int(batch_size),
    }


def _harvest_yield(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    ex1 = sum(1 for r in records if bool(r.get("proposer_ex")))
    ex0 = n - ex1
    silent = sum(
        1 for r in records
        if not bool(r.get("proposer_ex"))
        and str(r.get("proposer_status", "")) == "exec_ok"
        and abs(float(r.get("proposer_rank", -1.0)) - 1.0) <= 1e-9
    )
    exec_error = ex0 - silent
    status_counts: Dict[str, int] = {}
    rank_counts: Dict[str, int] = {}
    for r in records:
        st = str(r.get("proposer_status", ""))
        status_counts[st] = status_counts.get(st, 0) + 1
        rk = f"{float(r.get('proposer_rank', 0.0)):.2f}"
        rank_counts[rk] = rank_counts.get(rk, 0) + 1
    return {
        "n": n,
        "ex1_yes": ex1,
        "ex1_percent": round(100.0 * ex1 / n, 3) if n else 0.0,
        "ex0_no": ex0,
        "ex0_percent": round(100.0 * ex0 / n, 3) if n else 0.0,
        "silent_rank1_exec_ok_ex0": silent,
        "silent_percent_of_ex0": round(100.0 * silent / ex0, 2) if ex0 else 0.0,
        "oracle_runtime_syntax_empty_ex0": exec_error,
        "oracle_error_percent_of_ex0": round(100.0 * exec_error / ex0, 2) if ex0 else 0.0,
        "status_counts": dict(sorted(status_counts.items())),
        "rank_counts": dict(sorted(rank_counts.items())),
        "tokens_total": int(sum(int(r.get("proposer_tokens", 0) or 0) for r in records)),
        "tokens_per_item": round(
            sum(int(r.get("proposer_tokens", 0) or 0) for r in records) / n, 4
        ) if n else 0.0,
        "wall_s_total": round(
            sum(float(r.get("proposer_wall_s", 0.0) or 0.0) for r in records), 3
        ),
        "wall_s_per_item": round(
            sum(float(r.get("proposer_wall_s", 0.0) or 0.0) for r in records) / n, 4
        ) if n else 0.0,
    }


def stage_harvest(args: argparse.Namespace) -> Dict[str, Any]:
    data_dir = Path(args.data_dir)
    harvest_dir = Path(args.harvest_dir)
    out_dir = Path(args.out_dir)
    adapters_dir = Path(args.adapters_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    proposer_check = _assert_v1_proposer_hash(adapters_dir)
    shard_index = int(args.shard_index)
    shard_count = max(1, int(args.shard_count))
    combined = _load_combined_harvest_items(data_dir, harvest_dir)
    selected = [
        item for idx, item in enumerate(combined) if idx % shard_count == shard_index
    ]
    oracle = SqlOracle()
    roles = [
        RoleSpec(
            name="proposer",
            role_kind="proposer",
            base_model=MODEL,
            l_fork=16,
            lora_r=8,
            lora_alpha=16,
            prefill_mode="off",
            temperature=0.0,
            max_tokens=192,
            adapter_dir=str(adapters_dir / "proposer"),
        )
    ]
    host = HostRoleBackend(roles)
    prompt_by_index = {
        int(item["global_index"]): build_proposer_prompt(item) for item in selected
    }
    prompts = [prompt_by_index[int(item["global_index"])] for item in selected]
    print(
        f"[harvest shard {shard_index}/{shard_count}] rows={len(selected)} "
        f"batch_size={args.batch_size}",
        flush=True,
    )
    started = time.monotonic()
    # Parity check + batched generation over all shard prompts.
    outputs, gen_info = _generate_texts_batched(
        host,
        prompts,
        adapter="proposer",
        max_new_tokens=192,
        batch_size=int(args.batch_size),
        parity_check=True,
    )
    records: List[Dict[str, Any]] = []
    for pos, (item, out) in enumerate(zip(selected, outputs)):
        pred_sql = _extract_sql(out["text"])
        ctx = str(item.get("sql_context", ""))
        gold = str(item.get("gold_sql", item.get("sql", "")))
        verdict = oracle.check({"sql": pred_sql, "sql_context": ctx})
        ex = bool(oracle.offline_evaluate(pred_sql, gold, ctx)["ex"])
        records.append(
            {
                "task_id": item.get("task_id"),
                "split": item.get("split"),
                "row_index": int(item.get("row_index", 0)),
                "global_index": int(item.get("global_index", 0)),
                "id": item.get("id"),
                "harvest_id": item.get("harvest_id"),
                "source_split": item.get("source_split"),
                "domain": item.get("domain"),
                "schema_signature": item.get("schema_signature"),
                "table_signature": item.get("table_signature"),
                "sql_context": ctx,
                "question": str(item.get("question", item.get("sql_prompt", ""))),
                "gold_sql": gold,
                "proposer_sql": pred_sql,
                "proposer_rank": float(verdict.rank),
                "proposer_status": str(verdict.status),
                "proposer_exec_ok": bool(
                    str(verdict.status) == "exec_ok"
                    and abs(float(verdict.rank) - 1.0) <= 1e-9
                ),
                "proposer_ex": bool(ex),
                "blame_ids": list(verdict.blame_ids),
                "oracle_feedback": dict(verdict.feedback),
                "proposer_tokens": int(out.get("generated_tokens", 0) or 0),
                "prompt_tokens": int(out.get("prompt_tokens", 0) or 0),
                "proposer_wall_s": float(out.get("wall_s", 0.0) or 0.0),
                "proposer_dtype": str(out.get("dtype", "")),
                "harvest_shard": shard_index,
                "harvest_shard_count": shard_count,
            }
        )
        if (pos + 1) % 200 == 0:
            elapsed = time.monotonic() - started
            print(
                f"[harvest shard {shard_index}/{shard_count}] "
                f"processed={pos + 1}/{len(selected)} elapsed_s={elapsed:.1f} "
                f"rate={((pos + 1) / elapsed if elapsed else 0):.2f}/s",
                flush=True,
            )
    records.sort(key=lambda r: int(r.get("global_index", 0)))
    shard_path = out_dir / f"onpolicy_shard_{shard_index}.jsonl"
    _write_jsonl(shard_path, records)
    harvest_records = [r for r in records if r.get("split") == "harvest_pool"]
    dev_records = [r for r in records if r.get("split") == "dev_gate"]
    elapsed = time.monotonic() - started
    summary = {
        "schema": "onb.exp009_v2_harvest_shard.v1",
        "shard_index": shard_index,
        "shard_count": shard_count,
        "rows": len(records),
        "elapsed_sec": round(elapsed, 3),
        "proposer_adapter_check": proposer_check,
        "generation": gen_info,
        "yield": {
            "combined": _harvest_yield(records),
            "harvest_pool": _harvest_yield(harvest_records),
            "dev_gate": _harvest_yield(dev_records),
        },
        "shard_jsonl": str(shard_path),
        "modal_spend_usd": 0.0,
    }
    _write_json(out_dir / f"harvest_shard_{shard_index}_summary.json", summary)
    print(
        json.dumps(
            {
                "shard": shard_index,
                "rows": len(records),
                "elapsed_sec": summary["elapsed_sec"],
                "used_batch": gen_info.get("used_batch"),
                "parity": gen_info.get("parity"),
                "yield": summary["yield"]["combined"],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    del host
    cleanup_gpu_memory()
    return summary


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _adapter_integrity(adapter_dir: Path) -> Dict[str, Any]:
    import torch
    from safetensors.torch import load_file

    weights_path = Path(adapter_dir) / "adapter_model.safetensors"
    state = load_file(str(weights_path), device="cpu")
    tensor_count = len(state)
    param_count = sum(int(v.numel()) for v in state.values())
    nonfinite_tensors: List[str] = []
    nonfinite_values = 0
    for key, tensor in state.items():
        t = tensor.float()
        bad = int((~torch.isfinite(t)).sum().item())
        if bad:
            nonfinite_tensors.append(key)
            nonfinite_values += bad
    finite_vals = [v.float().reshape(-1) for v in state.values()]
    all_vals = torch.cat(finite_vals) if finite_vals else torch.zeros(1)
    a_keys = sorted(k for k in state if "lora_A" in k)
    b_keys = sorted(k for k in state if "lora_B" in k)
    scale = 2.0
    delta_l2_sq = 0.0
    delta_max_abs = 0.0
    pair_count = 0
    for akey in a_keys:
        bkey = akey.replace(".lora_A.", ".lora_B.")
        if bkey not in state:
            continue
        A = state[akey].float()
        B = state[bkey].float()
        delta = scale * (B @ A)
        delta_l2_sq += float((delta * delta).sum().item())
        delta_max_abs = max(delta_max_abs, float(delta.abs().max().item()))
        pair_count += 1
    files = {}
    for name in (
        "adapter_config.json",
        "adapter_model.safetensors",
        "training_manifest.json",
    ):
        p = Path(adapter_dir) / name
        if p.is_file():
            files[name] = {
                "size": int(p.stat().st_size),
                "sha256": _sha256(p),
            }
    return {
        "adapter_dir": str(adapter_dir),
        "adapter_model_bytes": int(weights_path.stat().st_size),
        "tensor_count": int(tensor_count),
        "expected_tensor_count": 44,
        "parameter_count": int(param_count),
        "nonfinite_tensor_count": len(nonfinite_tensors),
        "nonfinite_value_count": int(nonfinite_values),
        "finite_all": len(nonfinite_tensors) == 0 and nonfinite_values == 0,
        "l2_norm_all": round(float(torch.linalg.vector_norm(all_vals).item()), 6),
        "max_abs_all": round(float(all_vals.abs().max().item()), 8),
        "lora_A_tensors": len(a_keys),
        "lora_B_tensors": len(b_keys),
        "delta_pair_count": int(pair_count),
        "delta_l2_norm": round(math.sqrt(delta_l2_sq), 6),
        "delta_max_abs": round(delta_max_abs, 8),
        "delta_nonzero": bool(delta_l2_sq > 0.0),
        "files": files,
    }


def _role_report(role: str, summary: Mapping[str, Any], adapter_dir: Path) -> Dict[str, Any]:
    losses = [float(x) for x in (summary.get("losses") or [])]
    grad_norms = [float(x) for x in (summary.get("grad_norms") or [])]
    amp_stats = dict(summary.get("amp_stats") or {})
    manifest_path = Path(adapter_dir) / "training_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )
    loss_best = min(losses) if losses else None
    loss_mean = summary.get("loss_mean")
    loss_collapse_warning = bool(
        (loss_best is not None and loss_best < 0.001)
        or (loss_mean is not None and float(loss_mean) < 0.01)
    )
    return {
        "role": role,
        "examples": summary.get("examples", manifest.get("examples")),
        "steps": summary.get("steps", manifest.get("training_steps")),
        "optimizer_steps": summary.get("optimizer_steps", manifest.get("optimizer_steps")),
        "compute_dtype": summary.get("compute_dtype", manifest.get("compute_dtype")),
        "amp_enabled": summary.get("amp_enabled", manifest.get("amp_enabled")),
        "amp_stats": amp_stats,
        "amp_skips": int(amp_stats.get("amp_skips", manifest.get("amp_skips", 0)) or 0),
        "amp_init_scale": amp_stats.get("init_scale"),
        "amp_final_scale": amp_stats.get("current_scale"),
        "amp_min_scale_floor": amp_stats.get("min_scale"),
        "nonfinite_loss_events": int(amp_stats.get("nonfinite_loss_events", 0) or 0),
        "nonfinite_grad_events": int(amp_stats.get("nonfinite_grad_events", 0) or 0),
        "nonfinite_scale_events": int(amp_stats.get("nonfinite_scale_events", 0) or 0),
        "loss_start": round(losses[0], 6) if losses else None,
        "loss_final": round(losses[-1], 6) if losses else None,
        "loss_best": round(loss_best, 6) if loss_best is not None else None,
        "loss_mean": loss_mean,
        "loss_count": len(losses),
        "loss_finite": bool(summary.get("loss_finite", False)),
        "loss_collapse_warning": loss_collapse_warning,
        "loss_collapse_note": "flag if loss_best < 0.001 or loss_mean < 0.01",
        "grad_norm_min": round(min(grad_norms), 6) if grad_norms else None,
        "grad_norm_max": round(max(grad_norms), 6) if grad_norms else None,
        "grad_norm_last": round(grad_norms[-1], 6) if grad_norms else None,
        "grad_norm_count": len(grad_norms),
        "load_sec": summary.get("load_sec"),
        "train_wall_sec": summary.get("train_wall_sec"),
        "save_sec": summary.get("save_sec"),
        "total_wall_sec": summary.get("total_wall_sec"),
        "peak_vram_allocated_mb": summary.get("peak_vram_allocated_mb", manifest.get("peak_vram_allocated_mb")),
        "peak_vram_reserved_mb": summary.get("peak_vram_reserved_mb", manifest.get("peak_vram_reserved_mb")),
        "max_seq_len": summary.get("max_seq_len"),
        "mean_seq_len": summary.get("mean_seq_len"),
        "mix_within_lengths": manifest.get("mix_within_lengths"),
        "trainable_scope": summary.get("trainable_scope") or manifest.get("trainable_scope"),
        "manifest": manifest,
        "adapter_integrity": _adapter_integrity(adapter_dir),
    }


def stage_train(args: argparse.Namespace) -> Dict[str, Any]:
    import torch

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    adapters_dir = Path(args.adapters_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapters_dir.mkdir(parents=True, exist_ok=True)
    harvest_jsonl = Path(args.onpolicy_jsonl) if getattr(args, "onpolicy_jsonl", None) else (out_dir / "onpolicy_harvest.jsonl")
    all_records = _read_jsonl(harvest_jsonl)
    harvest_records = [r for r in all_records if r.get("split") == "harvest_pool"]
    print(
        f"[v2 train] onpolicy harvest records={len(harvest_records)}",
        flush=True,
    )
    oracle = SqlOracle()
    verifier_rows, verifier_stats = build_verifier_v2_rows(
        harvest_records,
        oracle=oracle,
        target_yes=int(args.verifier_pairs),
        target_no=int(args.verifier_pairs),
        synthetic_fraction=float(args.synthetic_fraction),
        seed=int(args.seed),
    )
    repairer_rows, repairer_stats = build_repairer_v2_rows(
        harvest_records,
        oracle=oracle,
        max_examples=args.repairer_max_examples,
        seed=int(args.seed),
    )
    v2_data_dir = out_dir / "data_v2"
    _write_jsonl(v2_data_dir / "train_verifier_v2.jsonl", verifier_rows)
    _write_jsonl(v2_data_dir / "train_repairer_v2.jsonl", repairer_rows)
    data_stats = {
        "schema": "onb.exp009_v2_training_data.v1",
        "seed": int(args.seed),
        "harvest_records": len(harvest_records),
        "verifier": verifier_stats,
        "repairer": repairer_stats,
        "verifier_jsonl": str(v2_data_dir / "train_verifier_v2.jsonl"),
        "repairer_jsonl": str(v2_data_dir / "train_repairer_v2.jsonl"),
    }
    _write_json(out_dir / "v2_training_data_stats.json", data_stats)
    print("[v2 train] data stats:", json.dumps(data_stats, sort_keys=True), flush=True)

    # Fresh v2 role directories only (never touch v1 adapters).
    for role in ("verifier", "repairer"):
        role_dir = adapters_dir / role
        if role_dir.exists():
            shutil.rmtree(role_dir)
        role_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "verifier": RoleSpec(
            name="verifier",
            role_kind="verifier",
            base_model=MODEL,
            l_fork=16,
            lora_r=int(args.lora_r),
            lora_alpha=16,
            prefill_mode="off",
            temperature=0.0,
            max_tokens=4,
            adapter_dir=str(adapters_dir / "verifier"),
        ),
        "repairer": RoleSpec(
            name="repairer",
            role_kind="repairer",
            base_model=MODEL,
            l_fork=16,
            lora_r=int(args.lora_r),
            lora_alpha=16,
            prefill_mode="off",
            temperature=0.0,
            max_tokens=192,
            adapter_dir=str(adapters_dir / "repairer"),
        ),
    }
    rows_by_role = {"verifier": verifier_rows, "repairer": repairer_rows}
    report: Dict[str, Any] = {
        "schema": "onb.exp009_v2_train_report.v1",
        "commit": getattr(args, "commit", None),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "modal_spend_usd": 0.0,
        "data_stats": data_stats,
        "config": {
            "model": MODEL,
            "proposer_frozen_v1": True,
            "l_fork": 16,
            "lora_r": int(args.lora_r),
            "lora_alpha": 16,
            "trainable_layers": list(range(17, 28)),
            "prefill_mode": "off",
            "epochs": 1,
            "batch_size": 2,
            "grad_accum": 4,
            "max_length": 1024,
            "learning_rate": 2e-4,
            "seed": 42,
            "verifier_mix_within_lengths": True,
            "repairer_mix_within_lengths": False,
            "amp": "float16 + FailFastGradScaler(init=128.0,min=1.0)",
        },
        "roles": {},
    }
    start_all = time.monotonic()
    for role in ("verifier", "repairer"):
        started = time.monotonic()
        role_dir = adapters_dir / role
        summary = train_lora_cartridge(
            specs[role],
            rows_by_role[role],
            output_dir=role_dir,
            seed=42,
            epochs=1,
            batch_size=2,
            grad_accum=4,
            lr=2e-4,
            max_length=1024,
            mix_labels=(True if role == "verifier" else False),
            prefill_mode="off",
            return_summary=True,
        )
        cleanup_gpu_memory()
        role_report = _role_report(role, summary, role_dir)
        role_report["wall_s_outer"] = round(time.monotonic() - started, 3)
        role_report["before_memory_mb"] = None
        ok, reasons, details = verify_cartridge(specs[role])
        role_report["verify_cartridge_ok"] = bool(ok)
        role_report["verify_cartridge_reasons"] = reasons
        role_report["verify_cartridge_details"] = details
        report["roles"][role] = role_report
        _write_json(out_dir / "train_v2_report.partial.json", report)
        print(
            f"=== v2 role trained: {role} steps={role_report.get('steps')} "
            f"opt_steps={role_report.get('optimizer_steps')} "
            f"loss_mean={role_report.get('loss_mean')} "
            f"loss_best={role_report.get('loss_best')} "
            f"amp_skips={role_report.get('amp_skips')} "
            f"wall_s={role_report.get('total_wall_sec')} ===",
            flush=True,
        )
    report["train_elapsed_sec"] = round(time.monotonic() - start_all, 3)

    # Post-train host verification (IDLE drift 0.0 + frozen-prefill alignment).
    try:
        host_started = time.monotonic()
        dev_rows = _read_jsonl(data_dir / "dev_gate.jsonl")
        roles = [specs["verifier"], specs["repairer"]]
        host = HostRoleBackend(
            roles,
            dtype=select_compute_dtype(torch),
            idle_probe_prompt=build_proposer_prompt(dev_rows[0]),
        )
        report["post_train_host"] = {
            "load_sec": round(time.monotonic() - host_started, 4),
            "dtype": host.dtype_name,
            "adapters_loaded": sorted(host.roles.keys()),
            "memory_mb_after_load": _gpu_mem_mb(torch),
        }
        idle = host.idle_drift_check()
        report["post_train_host"]["idle_drift"] = idle
        prefill_alignment: Dict[str, Any] = {}
        for role in ("verifier", "repairer"):
            role_rows = rows_by_role[role]
            enc_list = _encode_examples(
                host.tokenizer,
                [role_rows[0]],
                max_length=1024,
                apply_chat_template=True,
            )
            if not enc_list:
                prefill_alignment[role] = {"error": "no_encoding"}
                continue
            enc_row = enc_list[0]
            pad_id = int(enc_row.get("pad_id", 0))
            ids = torch.tensor(enc_row["input_ids"], dtype=torch.long, device=host.device)
            labels = torch.tensor(enc_row["labels"], dtype=torch.long, device=host.device)
            batch = {
                "input_ids": ids.unsqueeze(0),
                "labels": labels.unsqueeze(0),
                "attention_mask": torch.ones((1, ids.shape[0]), dtype=torch.long, device=host.device),
            }
            setter = getattr(host.model, "set_adapter", None)
            if callable(setter):
                host.model.set_adapter(role)
            with torch.no_grad():
                train_out = frozen_prefill_continuation_logits(host.model, batch, pad_id=pad_id)
                eval_out = host.teacher_forced_continuation_logits(ids, labels, adapter=role)
                eval_off = host.teacher_forced_continuation_logits(
                    ids, labels, adapter=role, disable_adapter=True
                )
                diff_train_eval = float(
                    (train_out["logits"].float() - eval_out["logits"].float()).abs().max().item()
                )
                lora_signal = float(
                    (eval_out["logits"].float() - eval_off["logits"].float()).abs().max().item()
                )
            prefill_alignment[role] = {
                "train_eval_max_abs_diff": diff_train_eval,
                "aligned": bool(diff_train_eval <= 1e-3),
                "lora_on_vs_off_max_abs_diff": lora_signal,
                "train_loss": float(train_out["loss"].detach().float().item()),
                "eval_loss": float(eval_out["loss"]),
            }
        report["post_train_host"]["prefill_alignment"] = prefill_alignment
        del host
        cleanup_gpu_memory()
    except Exception as exc:
        report["post_train_checks_error"] = f"{type(exc).__name__}: {exc}"
        report["post_train_checks_traceback"] = traceback.format_exc()
        traceback.print_exc()

    report["gate_failures"] = []
    for role in ("verifier", "repairer"):
        rr = report["roles"].get(role) or {}
        if not rr.get("verify_cartridge_ok"):
            report["gate_failures"].append(f"verify_cartridge_failed:{role}")
        if int(rr.get("amp_skips", 0) or 0) != 0:
            report["gate_failures"].append(f"amp_skips_nonzero:{role}")
        if str(rr.get("compute_dtype")) != "float16":
            report["gate_failures"].append(f"dtype_not_float16:{role}")
        if not (rr.get("adapter_integrity") or {}).get("finite_all"):
            report["gate_failures"].append(f"adapter_nonfinite:{role}")
        scope = rr.get("trainable_scope") or {}
        if int(scope.get("trainable_param_count", 0)) != 44:
            report["gate_failures"].append(f"trainable_param_count_not_44:{role}")
    idle = (report.get("post_train_host") or {}).get("idle_drift") or {}
    if not idle.get("zero"):
        report["gate_failures"].append("idle_drift_nonzero")
    for role, pa in ((report.get("post_train_host") or {}).get("prefill_alignment") or {}).items():
        if not pa.get("aligned"):
            report["gate_failures"].append(f"prefill_not_aligned:{role}")
    report["ended_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["passed"] = bool(not report["gate_failures"])
    _write_json(out_dir / "train_v2_report.json", report)
    print("=== v2 train report ===", flush=True)
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "gate_failures": report["gate_failures"],
                "train_elapsed_sec": report["train_elapsed_sec"],
                "data_stats": data_stats,
                "roles": {
                    r: {
                        k: rr.get(k)
                        for k in (
                            "examples",
                            "steps",
                            "optimizer_steps",
                            "total_wall_sec",
                            "loss_start",
                            "loss_final",
                            "loss_best",
                            "loss_mean",
                            "loss_collapse_warning",
                            "amp_skips",
                            "amp_final_scale",
                            "grad_norm_max",
                            "peak_vram_allocated_mb",
                            "peak_vram_reserved_mb",
                            "verify_cartridge_ok",
                            "adapter_integrity",
                        )
                    }
                    for r, rr in report["roles"].items()
                },
                "post_train_host": report.get("post_train_host"),
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# Dev gates
# ---------------------------------------------------------------------------


def _verifier_label_token_ids(
    tokenizer: Any, rows: Sequence[Mapping[str, Any]]
) -> Tuple[int, int]:
    label_to_ids: Dict[str, set] = {}
    for row in rows:
        enc = _encode_examples(
            tokenizer, [row], max_length=1024, apply_chat_template=True
        )
        if not enc:
            continue
        cont = [
            int(i)
            for i, lab in zip(enc[0]["input_ids"], enc[0]["labels"])
            if int(lab) != -100
        ]
        if cont and cont[-1] == int(getattr(tokenizer, "eos_token_id", -1)):
            cont = cont[:-1]
        if not cont:
            continue
        label = str(row.get("label", "")).strip().upper()
        label_to_ids.setdefault(label, set()).add(int(cont[0]))
    if set(label_to_ids) != {"YES", "NO"} or any(len(v) != 1 for v in label_to_ids.values()):
        raise RuntimeError(f"non-unique verifier label ids: {label_to_ids}")
    return next(iter(label_to_ids["YES"])), next(iter(label_to_ids["NO"]))


def stage_gate(args: argparse.Namespace) -> Dict[str, Any]:
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    adapters_v1 = Path(args.adapters_v1_dir)
    adapters_v2 = Path(args.adapters_v2_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onpolicy_jsonl = Path(args.onpolicy_jsonl) if getattr(args, "onpolicy_jsonl", None) else (out_dir / "onpolicy_harvest.jsonl")
    all_records = _read_jsonl(onpolicy_jsonl)
    dev_rows = [r for r in all_records if r.get("split") == "dev_gate"]
    dev_rows.sort(key=lambda r: int(r.get("row_index", 0)))
    if not dev_rows:
        raise RuntimeError("no dev_gate rows found in onpolicy harvest")
    oracle = SqlOracle()
    verifier_train_rows = _read_jsonl(out_dir / "data_v2" / "train_verifier_v2.jsonl")
    for row in dev_rows:
        row.setdefault("question", row.get("question", row.get("sql_prompt", "")))
    roles = [
        RoleSpec(
            name="verifier_v1",
            role_kind="verifier",
            base_model=MODEL,
            l_fork=16,
            lora_r=8,
            lora_alpha=16,
            prefill_mode="off",
            temperature=0.0,
            max_tokens=4,
            adapter_dir=str(adapters_v1 / "verifier"),
        ),
        RoleSpec(
            name="repairer_v1",
            role_kind="repairer",
            base_model=MODEL,
            l_fork=16,
            lora_r=8,
            lora_alpha=16,
            prefill_mode="off",
            temperature=0.0,
            max_tokens=192,
            adapter_dir=str(adapters_v1 / "repairer"),
        ),
        RoleSpec(
            name="verifier_v2",
            role_kind="verifier",
            base_model=MODEL,
            l_fork=16,
            lora_r=int(args.lora_r),
            lora_alpha=16,
            prefill_mode="off",
            temperature=0.0,
            max_tokens=4,
            adapter_dir=str(adapters_v2 / "verifier"),
        ),
        RoleSpec(
            name="repairer_v2",
            role_kind="repairer",
            base_model=MODEL,
            l_fork=16,
            lora_r=int(args.lora_r),
            lora_alpha=16,
            prefill_mode="off",
            temperature=0.0,
            max_tokens=192,
            adapter_dir=str(adapters_v2 / "repairer"),
        ),
    ]
    host = HostRoleBackend(roles)
    yes_id, no_id = _verifier_label_token_ids(host.tokenizer, verifier_train_rows)
    print(f"[v2 gate] verifier ids YES={yes_id} NO={no_id} dev_rows={len(dev_rows)}", flush=True)

    # 1) Verifier logit-gap scoring (initial Proposer SQL) for v1 and v2.
    started = time.monotonic()
    initial_gaps: Dict[str, List[float]] = {"v1": [], "v2": []}
    initial_scores_all: Dict[str, List[Dict[str, Any]]] = {"v1": [], "v2": []}
    for version, adapter_name in (("v1", "verifier_v1"), ("v2", "verifier_v2")):
        for idx, row in enumerate(dev_rows):
            prompt = build_verifier_prompt(
                {
                    "sql_context": row.get("sql_context", ""),
                    "sql_prompt": row.get("question", ""),
                },
                str(row.get("proposer_sql", "")),
            )
            score = host.verifier_logit_gap(
                prompt,
                adapter=adapter_name,
                yes_id=yes_id,
                no_id=no_id,
            )
            initial_gaps[version].append(float(score["logit_gap"]))
            initial_scores_all[version].append(
                {
                    "id": row.get("id"),
                    "row_index": int(row.get("row_index", idx)),
                    "logit_yes": float(score["logit_yes"]),
                    "logit_no": float(score["logit_no"]),
                    "logit_gap": float(score["logit_gap"]),
                    "p_yes": float(score["p_yes"]),
                }
            )
        print(
            f"[v2 gate] verifier {version} scored {len(dev_rows)} prompts "
            f"in {time.monotonic() - started:.1f}s",
            flush=True,
        )
        started = time.monotonic()

    verifier_gate = {
        "v1": summarize_verifier_gate(dev_rows, initial_gaps["v1"]),
        "v2": summarize_verifier_gate(dev_rows, initial_gaps["v2"]),
    }
    v2_best_tau = float(verifier_gate["v2"]["best_tau"])
    v2_tau0 = 0.0
    v2_rejected_best = {
        idx for idx, gap in enumerate(initial_gaps["v2"]) if gap < v2_best_tau
    }
    v2_rejected_tau0 = {
        idx for idx, gap in enumerate(initial_gaps["v2"]) if gap < v2_tau0
    }
    all_failures_idx = {
        idx for idx, row in enumerate(dev_rows) if not bool(row.get("proposer_ex"))
    }
    union_repair_idx = sorted(all_failures_idx | v2_rejected_best | v2_rejected_tau0)
    print(
        f"[v2 gate] all_ex0={len(all_failures_idx)} "
        f"v2_rejected_best={len(v2_rejected_best)} "
        f"v2_rejected_tau0={len(v2_rejected_tau0)} "
        f"repair_union={len(union_repair_idx)}",
        flush=True,
    )

    # 2) Repairer gate over union of all EX=0 failures + v2-rejected rows.
    repair_prompts: List[str] = []
    repair_feedback_by_idx: Dict[int, str] = {}
    for idx in union_repair_idx:
        row = dev_rows[idx]
        status = str(row.get("proposer_status", ""))
        rank = float(row.get("proposer_rank", -1.0))
        feedback_text = format_repairer_feedback(
            status=status,
            rank=rank,
            feedback=row.get("oracle_feedback") or {},
            blame_ids=row.get("blame_ids") or [],
            verifier_label=("NO" if idx in v2_rejected_best else None),
            verifier_confidence=(
                _sigmoid(initial_gaps["v2"][idx])
                if idx in v2_rejected_best
                else None
            ),
        )
        repair_feedback_by_idx[idx] = feedback_text
        repair_prompts.append(
            build_repairer_prompt(
                {
                    "sql_context": row.get("sql_context", ""),
                    "sql_prompt": row.get("question", ""),
                },
                str(row.get("proposer_sql", "")),
                feedback_text,
            )
        )
    repair_outputs: Dict[str, List[Dict[str, Any]]] = {}
    repair_gen_info: Dict[str, Any] = {}
    for version, adapter_name in (("v1", "repairer_v1"), ("v2", "repairer_v2")):
        started = time.monotonic()
        outs, info = _generate_texts_batched(
            host,
            repair_prompts,
            adapter=adapter_name,
            max_new_tokens=192,
            batch_size=int(args.repairer_batch_size),
            parity_check=True,
        )
        repair_outputs[version] = outs
        repair_gen_info[version] = info
        print(
            f"[v2 gate] repairer {version} generated {len(outs)} prompts "
            f"in {time.monotonic() - started:.1f}s used_batch={info.get('used_batch')} "
            f"parity={info.get('parity', {}).get('all_matched')}",
            flush=True,
        )

    # Evaluate repairs + verifier logit gaps on repaired SQL (both verifiers).
    verifier_gap_cache: Dict[Tuple[int, str, str], Dict[str, Any]] = {}

    def score_repaired(idx: int, sql_text: str, version: str) -> Dict[str, Any]:
        row = dev_rows[idx]
        key = (int(idx), str(sql_text), str(version))
        if key in verifier_gap_cache:
            return verifier_gap_cache[key]
        prompt = build_verifier_prompt(
            {
                "sql_context": row.get("sql_context", ""),
                "sql_prompt": row.get("question", ""),
            },
            sql_text,
        )
        adapter_name = "verifier_v1" if version == "v1" else "verifier_v2"
        res = host.verifier_logit_gap(
            prompt,
            adapter=adapter_name,
            yes_id=yes_id,
            no_id=no_id,
        )
        payload = {
            "logit_yes": float(res["logit_yes"]),
            "logit_no": float(res["logit_no"]),
            "logit_gap": float(res["logit_gap"]),
            "p_yes": float(res["p_yes"]),
        }
        verifier_gap_cache[key] = payload
        return payload

    repair_records: List[Dict[str, Any]] = []
    for pos, idx in enumerate(union_repair_idx):
        row = dev_rows[idx]
        ctx = str(row.get("sql_context", ""))
        gold = str(row.get("gold_sql", ""))
        broken = str(row.get("proposer_sql", ""))
        broken_norm = normalize_sql_identity(broken)
        rec: Dict[str, Any] = {
            "id": row.get("id"),
            "row_index": int(row.get("row_index", idx)),
            "split": "dev_gate",
            "question": row.get("question"),
            "sql_context": ctx,
            "gold_sql": gold,
            "proposer_sql": broken,
            "proposer_rank": float(row.get("proposer_rank", -1.0)),
            "proposer_status": str(row.get("proposer_status", "")),
            "proposer_ex": bool(row.get("proposer_ex")),
            "failure_channel": (
                "silent_exec_ok_verifier_reject"
                if (
                    str(row.get("proposer_status", "")) == "exec_ok"
                    and abs(float(row.get("proposer_rank", -1.0)) - 1.0) <= 1e-9
                )
                else "oracle_exec_error"
            ),
            "feedback_sent_to_repairer": repair_feedback_by_idx[idx],
            "in_all_ex0_failures": bool(idx in all_failures_idx),
            "in_v2_rejected_best": bool(idx in v2_rejected_best),
            "in_v2_rejected_tau0": bool(idx in v2_rejected_tau0),
            "verifier_v1_logit_gap_initial": float(initial_gaps["v1"][idx]),
            "verifier_v2_logit_gap_initial": float(initial_gaps["v2"][idx]),
            "verifier_v1_p_yes_initial": _sigmoid(initial_gaps["v1"][idx]),
            "verifier_v2_p_yes_initial": _sigmoid(initial_gaps["v2"][idx]),
        }
        for version in ("v1", "v2"):
            out = repair_outputs[version][pos]
            repaired_sql = _extract_sql(out["text"])
            verdict = oracle.check({"sql": repaired_sql, "sql_context": ctx})
            ex_out = oracle.offline_evaluate(repaired_sql, gold, ctx)
            repaired_ex = bool(ex_out["ex"])
            duplicate_exact = repaired_sql.strip() == broken.strip()
            duplicate_norm = normalize_sql_identity(repaired_sql) == broken_norm
            substantive = bool(repaired_sql.strip()) and not duplicate_norm
            rank_improved = float(verdict.rank) > float(row.get("proposer_rank", -1.0)) + 1e-9
            rep_v1 = score_repaired(idx, repaired_sql, "v1")
            rep_v2 = score_repaired(idx, repaired_sql, "v2")
            rec[f"repairer_{version}"] = {
                "repaired_sql": repaired_sql,
                "repaired_rank": float(verdict.rank),
                "repaired_status": str(verdict.status),
                "repaired_ex": repaired_ex,
                "tokens": int(out.get("generated_tokens", 0) or 0),
                "wall_s": float(out.get("wall_s", 0.0) or 0.0),
                "duplicate_patch_exact": bool(duplicate_exact),
                "duplicate_patch_normalized": bool(duplicate_norm),
                "substantive_edit": bool(substantive),
                "rank_improved": bool(rank_improved),
                "ex_fixed": bool((not bool(row.get("proposer_ex"))) and repaired_ex),
                "ex_regressed": bool(bool(row.get("proposer_ex")) and not repaired_ex),
                "verifier_v1_logit_gap_repaired": rep_v1["logit_gap"],
                "verifier_v2_logit_gap_repaired": rep_v2["logit_gap"],
                "verifier_v2_logit_gap": rep_v2["logit_gap"],
                "verifier_v1_logit_gap": rep_v1["logit_gap"],
                "verifier_v2_p_yes_repaired": rep_v2["p_yes"],
                "verifier_v2_accepted_at_best_tau": bool(
                    rep_v2["logit_gap"] >= v2_best_tau
                ),
                "verifier_v2_accepted_at_tau0": bool(rep_v2["logit_gap"] >= 0.0),
            }
        repair_records.append(rec)

    # 3) Summaries.
    def _subset_all_failures(rec: Mapping[str, Any]) -> bool:
        return bool(rec.get("proposer_ex")) is False

    def _subset_rejected_best(rec: Mapping[str, Any]) -> bool:
        return bool(rec.get("in_v2_rejected_best"))

    def _subset_rejected_tau0(rec: Mapping[str, Any]) -> bool:
        return bool(rec.get("in_v2_rejected_tau0"))

    repairer_gate: Dict[str, Any] = {}
    for version in ("v1", "v2"):
        all_fail_summary = summarize_repairs(
            repair_records,
            version=version,
            subset_predicate=_subset_all_failures,
        )
        rejected_best_summary = summarize_repairs(
            repair_records,
            version=version,
            subset_predicate=_subset_rejected_best,
        )
        rejected_tau0_summary = summarize_repairs(
            repair_records,
            version=version,
            subset_predicate=_subset_rejected_tau0,
        )
        # Extra breakdowns for v2-rejected set: EX=0 true rejects vs EX=1 FPs.
        def _rejected_best_ex0(rec: Mapping[str, Any]) -> bool:
            return bool(rec.get("in_v2_rejected_best")) and not bool(rec.get("proposer_ex"))

        def _rejected_best_fp(rec: Mapping[str, Any]) -> bool:
            return bool(rec.get("in_v2_rejected_best")) and bool(rec.get("proposer_ex"))

        repairer_gate[version] = {
            "all_ex0_failures": all_fail_summary,
            "verifier_v2_rejected_at_best_tau": rejected_best_summary,
            "verifier_v2_rejected_at_tau0": rejected_tau0_summary,
            "verifier_v2_rejected_best_tau_ex0_invalid": summarize_repairs(
                repair_records,
                version=version,
                subset_predicate=_rejected_best_ex0,
            ),
            "verifier_v2_rejected_best_tau_ex1_false_positive": summarize_repairs(
                repair_records,
                version=version,
                subset_predicate=_rejected_best_fp,
            ),
        }

    verifier_rows_out = []
    for idx, row in enumerate(dev_rows):
        verifier_rows_out.append(
            {
                "id": row.get("id"),
                "row_index": int(row.get("row_index", idx)),
                "proposer_sql": row.get("proposer_sql"),
                "gold_sql": row.get("gold_sql"),
                "proposer_rank": row.get("proposer_rank"),
                "proposer_status": row.get("proposer_status"),
                "proposer_ex": row.get("proposer_ex"),
                "label": "YES" if bool(row.get("proposer_ex")) else "NO",
                "silent_exec_ok_error": bool(
                    not bool(row.get("proposer_ex"))
                    and str(row.get("proposer_status", "")) == "exec_ok"
                    and abs(float(row.get("proposer_rank", -1.0)) - 1.0) <= 1e-9
                ),
                "v1_logit_yes": initial_scores_all["v1"][idx]["logit_yes"],
                "v1_logit_no": initial_scores_all["v1"][idx]["logit_no"],
                "v1_logit_gap": initial_gaps["v1"][idx],
                "v1_p_yes": _sigmoid(initial_gaps["v1"][idx]),
                "v1_pred_tau0": bool(initial_gaps["v1"][idx] >= 0.0),
                "v1_pred_best_tau": bool(
                    initial_gaps["v1"][idx] >= float(verifier_gate["v1"]["best_tau"])
                ),
                "v2_logit_yes": initial_scores_all["v2"][idx]["logit_yes"],
                "v2_logit_no": initial_scores_all["v2"][idx]["logit_no"],
                "v2_logit_gap": initial_gaps["v2"][idx],
                "v2_p_yes": _sigmoid(initial_gaps["v2"][idx]),
                "v2_pred_tau0": bool(initial_gaps["v2"][idx] >= 0.0),
                "v2_pred_best_tau": bool(initial_gaps["v2"][idx] >= v2_best_tau),
                "in_v2_rejected_best": bool(idx in v2_rejected_best),
                "in_v2_rejected_tau0": bool(idx in v2_rejected_tau0),
            }
        )

    gate_report = {
        "schema": "onb.exp009_v2_dev_gates.v1",
        "commit": getattr(args, "commit", None),
        "dev_split": "dev_onpolicy",
        "n_dev": len(dev_rows),
        "dev_gate_proposer_ex": {
            "correct": sum(1 for r in dev_rows if bool(r.get("proposer_ex"))),
            "percent": round(
                100.0 * sum(1 for r in dev_rows if bool(r.get("proposer_ex"))) / len(dev_rows),
                3,
            ),
        },
        "verifier_gate": verifier_gate,
        "verifier_v2_best_tau": v2_best_tau,
        "verifier_v2_best_tau_p_yes": _sigmoid(v2_best_tau),
        "repairer_gate": repairer_gate,
        "repairer_generation": repair_gen_info,
        "repair_union_n": len(union_repair_idx),
        "repair_feedback_channels": {
            "rank_lt_1": "real SqlOracle error string",
            "rank_eq_1_exec_ok": EXEC_OK_VERIFIER_REJECTION_MESSAGE,
        },
        "verifier_rows": verifier_rows_out,
        "repairer_rows": repair_records,
        "modal_spend_usd": 0.0,
    }
    _write_json(out_dir / "dev_onpolicy_gates.json", gate_report)
    _write_json(
        out_dir / "verifier_gate_dev_onpolicy.json",
        {
            "schema": "onb.exp009_v2_verifier_gate.v1",
            "dev_gate_proposer_ex": gate_report["dev_gate_proposer_ex"],
            "verifier_gate": verifier_gate,
            "rows": verifier_rows_out,
        },
    )
    _write_json(
        out_dir / "repairer_gate_dev_onpolicy.json",
        {
            "schema": "onb.exp009_v2_repairer_gate.v1",
            "repairer_gate": repairer_gate,
            "repairer_generation": repair_gen_info,
            "rows": repair_records,
        },
    )
    print("=== v2 dev_onpolicy gates ===", flush=True)
    print(
        json.dumps(
            {
                "n_dev": len(dev_rows),
                "verifier_gate": verifier_gate,
                "repairer_gate": repairer_gate,
                "repair_union_n": len(union_repair_idx),
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    del host
    cleanup_gpu_memory()
    return gate_report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["harvest", "train", "gate"],
        required=True,
    )
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--harvest-dir", default="")
    parser.add_argument("--adapters-dir", default="")
    parser.add_argument("--adapters-v1-dir", default="")
    parser.add_argument("--adapters-v2-dir", default="")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--onpolicy-jsonl", default="")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--repairer-batch-size", type=int, default=8)
    parser.add_argument("--verifier-pairs", type=int, default=DEFAULT_VERIFIER_V2_PAIRS)
    parser.add_argument("--synthetic-fraction", type=float, default=DEFAULT_SYNTHETIC_NO_FRACTION)
    parser.add_argument("--repairer-max-examples", type=int, default=None)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--commit", default="")
    args = parser.parse_args(argv)
    if args.stage == "harvest":
        if not args.harvest_dir:
            raise SystemExit("--harvest-dir required for harvest stage")
        if not args.adapters_dir:
            raise SystemExit("--adapters-dir required for harvest stage")
        stage_harvest(args)
        return 0
    if args.stage == "train":
        if not args.adapters_dir:
            args.adapters_dir = args.adapters_v2_dir
        if not args.adapters_dir:
            raise SystemExit("--adapters-dir or --adapters-v2-dir required for train stage")
        report = stage_train(args)
        return 0 if report.get("passed") else 1
    if args.stage == "gate":
        if not args.adapters_v1_dir or not args.adapters_v2_dir:
            raise SystemExit("--adapters-v1-dir and --adapters-v2-dir required for gate stage")
        stage_gate(args)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
