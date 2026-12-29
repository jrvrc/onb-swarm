#!/usr/bin/env python3
"""Build EXP-010 Phase 3b CPU training data (rich-context SFT + std refresh).

Derives both new train files solely from pinned Blood v0.0.25 package sources
and existing Phase 1.5 train splits:

* ``train_tasks_rich_p3b.jsonl``: verified train tasks selected for a balanced
  high-signal subset, with the exact Phase 3a non-cheating helper-signature
  selector applied to their prompts (strict target-only loss masking is applied
  at training time; selector never reads gold_body).
* ``train_std_refresh_p3b.jsonl``: clean, deduplicated std usage chunks +
  compact public API signature blocks from the pinned std/ package.

``dev.jsonl`` is read for the post-hoc zero-leak audit; ``test.jsonl`` is only
whole-file SHA256 checked and never parsed/loaded/trained/evaluated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.blood_swarm import phase2_train as p2  # noqa: E402
from experiments.blood_swarm import phase3a, phase3b  # noqa: E402
from experiments.blood_swarm.dataset import (  # noqa: E402
    discover_packages,
    package_sandbox_files,
    percentile,
)

DEFAULT_REPO = REPO_ROOT
DEFAULT_TRAIN = REPO_ROOT / "experiments/blood_swarm/data/train_tasks_v2.jsonl"
DEFAULT_DEV = REPO_ROOT / "experiments/blood_swarm/data/dev.jsonl"
DEFAULT_TEST = REPO_ROOT / "experiments/blood_swarm/data/test.jsonl"
DEFAULT_OUT_RICH = REPO_ROOT / "experiments/blood_swarm/data/train_tasks_rich_p3b.jsonl"
DEFAULT_OUT_STD = REPO_ROOT / "experiments/blood_swarm/data/train_std_refresh_p3b.jsonl"
DEFAULT_AUDIT_JSON = REPO_ROOT / "experiments/blood_swarm/artifacts/phase3b_data_audit.json"
DEFAULT_AUDIT_MD = REPO_ROOT / "experiments/blood_swarm/artifacts/phase3b_data_audit.md"
DEFAULT_BLOOD_REPO = Path("/home/vm/.cache/exp010_blood/blood")
DEFAULT_TOKENIZER = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

_DECL_LINE_RE = re.compile(
    r"^\s*(?:pub|priv)?\s*(?:linear\s+)?"
    r"(?:fn|struct|enum|const|type|trait|extern|service|layer)\s+"
    r"([A-Za-z_][A-Za-z0-9_.]*)",
    re.M,
)
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_STD_REF_RE = re.compile(r"\bstd\.[A-Za-z_][A-Za-z0-9_]*")


def _decl_names_by_file(files: Mapping[str, str]) -> Dict[str, set]:
    out: Dict[str, set] = {}
    for rel, text in files.items():
        names = set()
        for full in _DECL_LINE_RE.findall(text):
            names.add(full.split(".")[-1])
            if "." in full:
                names.add(full)
        out[rel] = names
    return out


def _signal_features(
    task: Mapping[str, Any],
    pkg_decls: Mapping[str, set],
) -> Dict[str, Any]:
    target_file = str(task["file"])
    target_tail = str(task["target_name"]).split(".")[-1]
    gold = str(task.get("gold_body") or "")
    prompt = str(task.get("prompt") or "")
    gold_ids = _IDENT_RE.findall(gold)
    prompt_ids = _IDENT_RE.findall(prompt)
    other_names: set = set()
    same_names: set = set()
    for rel, names in pkg_decls.items():
        if rel == target_file:
            same_names.update(n for n in names if n != target_tail)
        else:
            other_names.update(n for n in names if n != target_tail)
    cross = sum(1 for tok in gold_ids if tok in other_names)
    same = sum(1 for tok in gold_ids if tok in same_names)
    cross_prompt = sum(1 for tok in prompt_ids if tok in other_names)
    std_gold = len(_STD_REF_RE.findall(gold))
    std_prompt = len(_STD_REF_RE.findall(prompt))
    mode = str(task.get("mode") or "")
    score = (
        4 * min(cross, 6)
        + 2 * min(same, 4)
        + 3 * min(std_gold, 4)
        + min(std_prompt, 4)
        + min(cross_prompt, 3)
    )
    if mode == "test":
        tier = 0
    elif cross > 0 and (std_gold > 0 or std_prompt > 0):
        tier = 1
    elif cross > 0 or std_gold > 0:
        tier = 2
    else:
        tier = 3
    return {
        "helper_cross_file_refs": int(cross),
        "helper_same_file_refs": int(same),
        "helper_cross_file_refs_in_prompt": int(cross_prompt),
        "std_refs_in_gold_body": int(std_gold),
        "std_refs_in_prompt": int(std_prompt),
        "multi_file_helper_calls": bool(cross > 0),
        "uses_std": bool(std_gold > 0 or std_prompt > 0),
        "signal_score": int(score),
        "priority_tier": int(tier),
    }


def _make_rich_train_row(
    *,
    task: Mapping[str, Any],
    rich_row: Mapping[str, Any],
    sft_meta: Mapping[str, Any],
    signal: Mapping[str, Any],
    augment_index: int,
    is_compile_plus_test: bool,
) -> Dict[str, Any]:
    sample_id = f"{task['task_id']}#{augment_index}"
    return {
        "schema": "onb.blood_phase3b.rich_task.v1",
        "sample_id": sample_id,
        "task_id": task["task_id"],
        "package": task["package"],
        "file": task["file"],
        "target_name": task["target_name"],
        "target_start": task.get("target_start"),
        "target_signature": task.get("target_signature"),
        "target_inner_start": task.get("target_inner_start"),
        "target_inner_end": task.get("target_inner_end"),
        "target_lines": task.get("target_lines"),
        "mode": task.get("mode"),
        "test_names": list(task.get("test_names") or []),
        "namespace": task.get("namespace"),
        "file_sha256": task.get("file_sha256"),
        "split": "train",
        "verified": True,
        "gold_status": task.get("gold_status"),
        "gold_rank": task.get("gold_rank"),
        "verification": task.get("verification"),
        "gold_body": task.get("gold_body"),
        "gold_body_sha256": task.get("gold_body_sha256"),
        "augment_index": int(augment_index),
        "is_compile_plus_test": bool(is_compile_plus_test),
        "selection": dict(signal),
        "base_prompt": rich_row["base_prompt"],
        "prompt": rich_row["prompt"],
        "helper_section": rich_row.get("helper_section") or (
            rich_row["prompt"][len(rich_row["base_prompt"]):] if False else ""
        ),
        "base_prompt_tokens": int(rich_row["base_prompt_tokens"]),
        "prompt_tokens": int(rich_row["prompt_tokens"]),
        "helper_section_tokens": int(rich_row["helper_section_tokens"]),
        "helper_context": dict(rich_row.get("helper_context") or {}),
        "sft_prompt_tokens": int(sft_meta["prompt_tokens"]),
        "sft_target_tokens": int(sft_meta["target_tokens"]),
        "sft_total_tokens": int(sft_meta["total_tokens"]),
        "sft_max_seq_len": int(phase3b.RICH_SFT_MAX_SEQ_LEN),
    }


def _selector_invariance_probe(
    *,
    task: Mapping[str, Any],
    pkg_files: Mapping[str, str],
    tokenizer: Any,
) -> Dict[str, Any]:
    gold = dict(task)
    stub = dict(task)
    stub["gold_body"] = "\n    // PHASE3B_STUB_SENTINEL_DO_NOT_READ\n    .None\n"
    stub["gold_body_sha256"] = "0" * 64
    gold_marker = dict(task)
    gold_marker["gold_body"] = "\n    // PHASE3B_GOLD_SENTINEL_DO_NOT_READ\n    .None\n"
    res_gold = phase3a.select_helper_signatures(gold_marker, pkg_files, tokenizer)
    res_stub = phase3a.select_helper_signatures(stub, pkg_files, tokenizer)
    ok = (
        res_gold["rich_prompt"] == res_stub["rich_prompt"]
        and res_gold["helper_section"] == res_stub["helper_section"]
        and res_gold["selected_sibling"] == res_stub["selected_sibling"]
        and "PHASE3B_GOLD_SENTINEL_DO_NOT_READ" not in res_gold["rich_prompt"]
        and "PHASE3B_STUB_SENTINEL_DO_NOT_READ" not in res_stub["rich_prompt"]
    )
    return {"task_id": task["task_id"], "pass": bool(ok)}


def _stats(values: Sequence[int]) -> Dict[str, Any]:
    if not values:
        return {}
    return {
        "min": int(min(values)),
        "p50": percentile(values, 0.50),
        "p90": percentile(values, 0.90),
        "max": int(max(values)),
        "sum": int(sum(values)),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-jsonl", default=str(DEFAULT_TRAIN))
    ap.add_argument("--dev-jsonl", default=str(DEFAULT_DEV))
    ap.add_argument("--test-jsonl", default=str(DEFAULT_TEST))
    ap.add_argument("--blood-repo", default=str(DEFAULT_BLOOD_REPO))
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--out-rich", default=str(DEFAULT_OUT_RICH))
    ap.add_argument("--out-std", default=str(DEFAULT_OUT_STD))
    ap.add_argument("--out-audit-json", default=str(DEFAULT_AUDIT_JSON))
    ap.add_argument("--out-audit-md", default=str(DEFAULT_AUDIT_MD))
    ap.add_argument("--target-rich-rows", type=int, default=1500)
    ap.add_argument("--std-target-tokens", type=int, default=1_120_000)
    ap.add_argument("--std-api-tokens", type=int, default=210_000)
    ap.add_argument("--max-seq-len", type=int, default=phase3b.RICH_SFT_MAX_SEQ_LEN)
    args = ap.parse_args(argv)

    t0 = time.time()
    blood_repo = Path(args.blood_repo)
    train_path = Path(args.train_jsonl)
    dev_path = Path(args.dev_jsonl)
    test_path = Path(args.test_jsonl)
    out_rich = Path(args.out_rich)
    out_std = Path(args.out_std)
    audit_json = Path(args.out_audit_json)
    audit_md = Path(args.out_audit_md)

    dev_sha = phase3b.sha256_file(dev_path)
    test_sha = phase3b.sha256_file(test_path)  # whole-file only; never parsed
    if dev_sha != phase3b.EXPECTED_DEV_SHA256:
        raise SystemExit(f"dev.jsonl SHA256 mismatch: {dev_sha}")
    if test_sha != phase3b.EXPECTED_TEST_SHA256:
        raise SystemExit(f"test.jsonl SHA256 mismatch: {test_sha}")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    # ---------------- Rich-context SFT subset ----------------
    all_rows = phase3b.read_jsonl(train_path)
    if len(all_rows) != 5828:
        raise SystemExit(f"unexpected train_tasks_v2 row count: {len(all_rows)}")
    verified = [r for r in all_rows if r.get("verified") is True and str(r.get("split")) == "train"]
    excluded = set(phase3b.DEV_TEST_EXCLUDED_PACKAGES)
    if any(str(r.get("package")) in excluded for r in verified):
        raise SystemExit("train_tasks_v2 unexpectedly contains a dev/test packet")
    pkgs = {str(p["prefix"]): p for p in discover_packages(blood_repo)}
    needed_prefixes = sorted({str(r["package"]) for r in verified})
    missing_pkgs = [p for p in needed_prefixes if p not in pkgs]
    if missing_pkgs:
        raise SystemExit(f"missing packages in pinned Blood repo: {missing_pkgs[:5]}")
    pkg_files_cache: Dict[str, Dict[str, str]] = {}
    pkg_decls_cache: Dict[str, Dict[str, set]] = {}

    def files_for(prefix: str) -> Dict[str, str]:
        if prefix not in pkg_files_cache:
            pkg_files_cache[prefix] = package_sandbox_files(pkgs[prefix], blood_repo)
            pkg_decls_cache[prefix] = _decl_names_by_file(pkg_files_cache[prefix])
        return pkg_files_cache[prefix]

    for r in verified:
        files_for(str(r["package"]))

    signals: Dict[str, Dict[str, Any]] = {}
    for r in verified:
        signals[str(r["task_id"])] = _signal_features(r, pkg_decls_cache[str(r["package"])])

    test_tasks = sorted(
        [r for r in verified if str(r.get("mode")) == "test"],
        key=lambda r: str(r["task_id"]),
    )
    if len(test_tasks) != 11:
        raise SystemExit(f"expected 11 verified compile+test train tasks, got {len(test_tasks)}")

    rich_rows: List[Dict[str, Any]] = []
    selected_meta: List[Dict[str, Any]] = []
    skipped_overlong = 0
    skipped_unverified = len(all_rows) - len(verified)
    fallback_info = {"count": 0}
    max_sft_len = int(args.max_seq_len)

    print(
        f"[build-p3b] verified={len(verified)} test_tasks={len(test_tasks)} "
        f"target_rich_rows={args.target_rich_rows} max_seq_len={max_sft_len}",
        flush=True,
    )

    with phase3b.phase3a_safe_parser() as fallback_calls:
        # 1) All verified compile+test tasks, upsampled 3x total (2 extra copies).
        test_rich_results: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
        for task in test_tasks:
            prefix = str(task["package"])
            rich_row, _sel = phase3a.build_rich_task_row(task, files_for(prefix), tokenizer)
            ex = p2.build_sft_example(
                tokenizer, rich_row["prompt"], str(task["gold_body"]), max_seq_len=999999
            )
            if ex is None:
                raise SystemExit(f"empty SFT example for test task {task['task_id']}")
            _ids, _labels, meta = ex
            if int(meta["total_tokens"]) > max_sft_len:
                raise SystemExit(
                    f"compile+test task {task['task_id']} over max_seq_len "
                    f"{max_sft_len}: {meta['total_tokens']} tokens"
                )
            test_rich_results.append((task, rich_row, meta))
        for task, rich_row, meta in test_rich_results:
            sig = signals[str(task["task_id"])]
            for aug in range(3):
                rich_rows.append(
                    _make_rich_train_row(
                        task=task,
                        rich_row=rich_row,
                        sft_meta=meta,
                        signal=sig,
                        augment_index=aug,
                        is_compile_plus_test=True,
                    )
                )
        test_copies = len(rich_rows)
        target_non_test = max(0, int(args.target_rich_rows) - test_copies)

        # 2) Balanced high-signal subset: round-robin across packages, each
        # package sorted by signal score then stable hash.
        by_pkg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in verified:
            if str(r.get("mode")) == "test":
                continue
            by_pkg[str(r["package"])].append(r)
        for prefix in by_pkg:
            by_pkg[prefix].sort(
                key=lambda r: (
                    -int(signals[str(r["task_id"])]["signal_score"]),
                    phase3b.stable_key(str(r["task_id"])),
                    str(r["task_id"]),
                )
            )
        pkg_order = sorted(by_pkg)
        max_round = max(len(v) for v in by_pkg.values())
        candidate_stream: List[Dict[str, Any]] = []
        for round_idx in range(max_round):
            for prefix in pkg_order:
                lst = by_pkg[prefix]
                if round_idx < len(lst):
                    candidate_stream.append(lst[round_idx])
        print(f"[build-p3b] candidate_stream={len(candidate_stream)} test_copies={test_copies}", flush=True)

        kept_non_test = 0
        tested_candidates = 0
        for task in candidate_stream:
            if kept_non_test >= target_non_test:
                break
            tested_candidates += 1
            prefix = str(task["package"])
            rich_row, _sel = phase3a.build_rich_task_row(task, files_for(prefix), tokenizer)
            ex = p2.build_sft_example(
                tokenizer, rich_row["prompt"], str(task["gold_body"]), max_seq_len=999999
            )
            if ex is None:
                skipped_overlong += 1
                continue
            _ids, _labels, meta = ex
            if int(meta["total_tokens"]) > max_sft_len:
                skipped_overlong += 1
                continue
            sig = signals[str(task["task_id"])]
            rich_rows.append(
                _make_rich_train_row(
                    task=task,
                    rich_row=rich_row,
                    sft_meta=meta,
                    signal=sig,
                    augment_index=0,
                    is_compile_plus_test=False,
                )
            )
            kept_non_test += 1
            if tested_candidates % 100 == 0:
                print(
                    f"[build-p3b] rich candidates tested={tested_candidates} "
                    f"kept_non_test={kept_non_test} skipped_overlong={skipped_overlong} "
                    f"elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
        fallback_info = dict(fallback_calls)
    if kept_non_test < target_non_test:
        print(
            f"[build-p3b] WARNING: only {kept_non_test} non-test rows available < {target_non_test}",
            flush=True,
        )
    # Order: test copies first, then non-test selection order (round-robin balanced).
    test_rows_out = [r for r in rich_rows if r["is_compile_plus_test"]]
    non_test_out = [r for r in rich_rows if not r["is_compile_plus_test"]]
    rich_rows = test_rows_out + non_test_out
    for idx, row in enumerate(rich_rows):
        row["keep_priority"] = idx
    if any("gold_body" not in r for r in rich_rows):
        raise SystemExit("internal error: rich train row missing gold_body")

    # Mandatory selector invariance probe on a selected train task (non-test).
    probe_task = next(
        r for r in verified
        if (not r.get("mode") == "test")
        and str(r["task_id"]) == str(rich_rows[test_copies]["task_id"])
    )
    with phase3b.phase3a_safe_parser():
        probe = _selector_invariance_probe(
            task=probe_task,
            pkg_files=files_for(str(probe_task["package"])),
            tokenizer=tokenizer,
        )
    if not probe["pass"]:
        raise SystemExit(f"selector invariance probe failed on train task: {probe}")

    out_rich.parent.mkdir(parents=True, exist_ok=True)
    out_rich.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rich_rows) + "\n",
        encoding="utf-8",
    )
    print(
        f"[build-p3b] wrote {out_rich} rows={len(rich_rows)} skipped_overlong={skipped_overlong} "
        f"fallback_parser_calls={fallback_info.get('count', 0)} elapsed={time.time()-t0:.1f}s",
        flush=True,
    )

    # ---------------- std.* refresh ----------------
    t1 = time.time()
    std_rows, std_audit = phase3b.build_std_refresh_dataset(
        blood_repo=blood_repo,
        tokenizer=tokenizer,
        target_total_tokens=int(args.std_target_tokens),
        api_tokens=int(args.std_api_tokens),
        max_seq_len=phase3b.STD_MAX_SEQ_LEN,
    )
    out_std.parent.mkdir(parents=True, exist_ok=True)
    out_std.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in std_rows) + "\n",
        encoding="utf-8",
    )
    print(
        f"[build-p3b] wrote {out_std} rows={len(std_rows)} "
        f"chunk_tokens={std_audit['final']['chunk_tokens']} "
        f"tokens_with_eos={std_audit['final']['tokens_with_eos']} "
        f"elapsed={time.time()-t1:.1f}s",
        flush=True,
    )

    # Exact training token accounting via Phase 2 builders (no truncation).
    cpt_items, cpt_meta = p2.build_cpt_items(
        out_std, tokenizer, max_seq_len=phase3b.STD_MAX_SEQ_LEN
    )
    if int(cpt_meta.get("truncated_to_max_seq_len") or 0) != 0:
        raise SystemExit(f"std refresh items truncated: {cpt_meta}")
    sft_total_tokens = sum(int(r["sft_total_tokens"]) for r in rich_rows)
    if any(int(r["sft_total_tokens"]) > max_sft_len for r in rich_rows):
        raise SystemExit("rich row exceeds max_seq_len")

    # ---------------- Mandatory zero-leak audit ----------------
    audit_leak = phase3b.audit_new_train_files_zero_leak(
        dev_path=dev_path,
        test_path=test_path,
        rich_rows=rich_rows,
        std_rows=std_rows,
    )
    if not audit_leak.get("zero_leakage_pass"):
        raise SystemExit(
            "FAIL: Phase 3b zero-leak audit failed: "
            + json.dumps(audit_leak, indent=2)[:4000]
        )

    # Stats / audit artifact
    tiers = Counter(int(r["selection"]["priority_tier"]) for r in rich_rows)
    pkg_counts = Counter(str(r["package"]) for r in rich_rows)
    prompt_tokens = [int(r["prompt_tokens"]) for r in rich_rows]
    base_tokens = [int(r["base_prompt_tokens"]) for r in rich_rows]
    extra_tokens = [int(r["helper_section_tokens"]) for r in rich_rows]
    sft_prompt_tokens = [int(r["sft_prompt_tokens"]) for r in rich_rows]
    sft_target_tokens = [int(r["sft_target_tokens"]) for r in rich_rows]
    sft_total = [int(r["sft_total_tokens"]) for r in rich_rows]
    rich_audit = {
        "rows": len(rich_rows),
        "unique_tasks": len({r["task_id"] for r in rich_rows}),
        "non_test_rows": len(rich_rows) - test_copies,
        "compile_plus_test_unique_tasks": len(test_tasks),
        "compile_plus_test_rows_upsampled_3x": test_copies,
        "candidate_stream": len(candidate_stream),
        "candidates_tested": tested_candidates,
        "skipped_overlong": skipped_overlong,
        "skipped_unverified": skipped_unverified,
        "max_seq_len": max_sft_len,
        "fallback_parser_calls": int(fallback_info.get("count", 0)),
        "selection_tiers": {str(k): int(v) for k, v in sorted(tiers.items())},
        "packages": len(pkg_counts),
        "package_counts_top20": dict(pkg_counts.most_common(20)),
        "signal_totals": {
            "multi_file_helper_call_tasks": sum(
                1 for r in rich_rows if r["selection"]["multi_file_helper_calls"]
            ),
            "uses_std_tasks": sum(1 for r in rich_rows if r["selection"]["uses_std"]),
        },
        "prompt_tokens": {
            "base": _stats(base_tokens),
            "extra_helper": _stats(extra_tokens),
            "rich": _stats(prompt_tokens),
        },
        "sft_tokens": {
            "prompt": _stats(sft_prompt_tokens),
            "target": _stats(sft_target_tokens),
            "total": _stats(sft_total),
            "total_sum": int(sft_total_tokens),
        },
        "selector_invariance_probe": probe,
        "selector_reads_gold_body": False,
        "tokenizer": args.tokenizer,
        "hashes": {
            "dev.jsonl": dev_sha,
            "test.jsonl": test_sha,
            "train_tasks_v2.jsonl": phase3b.sha256_file(train_path),
            "train_tasks_rich_p3b.jsonl": phase3b.sha256_file(out_rich),
            "train_std_refresh_p3b.jsonl": phase3b.sha256_file(out_std),
        },
    }
    audit = {
        "schema": "onb.blood_phase3b.data_audit.v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "blood_repo_commit": phase3b.BLOOD_REPO_COMMIT,
        "blood_repo": str(blood_repo),
        "tokenizer": args.tokenizer,
        "dev_sha256": dev_sha,
        "test_sha256_whole_file_check_only": test_sha,
        "test_jsonl_parsed_loaded_trained_evaluated": False,
        "rich_train": rich_audit,
        "std_refresh": std_audit,
        "std_train_token_meta": {
            "rows": int(cpt_meta.get("items", 0)),
            "tokens_per_epoch": int(cpt_meta.get("total_tokens_per_epoch", 0)),
            "truncated_to_max_seq_len": int(cpt_meta.get("truncated_to_max_seq_len", 0)),
            "max_seq_len": int(phase3b.STD_MAX_SEQ_LEN),
        },
        "zero_leak_audit": audit_leak,
        "total_new_train_tokens": {
            "std_refresh_tokens_per_epoch": int(cpt_meta.get("total_tokens_per_epoch", 0)),
            "rich_sft_total_tokens": int(sft_total_tokens),
            "combined": int(cpt_meta.get("total_tokens_per_epoch", 0)) + int(sft_total_tokens),
        },
        "projected_arm_b_full_hours": {
            "assumption_tok_s_cpt": 681.5,
            "assumption_tok_s_sft_phase2_style": 571.35,
            "std_refresh_hours": round(
                int(cpt_meta.get("total_tokens_per_epoch", 0)) / (681.5 * 3600.0), 4
            ),
            "rich_sft_hours": round(int(sft_total_tokens) / (571.35 * 3600.0), 4),
            "sum_hours": round(
                int(cpt_meta.get("total_tokens_per_epoch", 0)) / (681.5 * 3600.0)
                + int(sft_total_tokens) / (571.35 * 3600.0),
                4,
            ),
        },
    }
    phase3b.write_json(audit_json, audit)

    md = [
        "# EXP-010 Phase 3b — CPU Data Prep Audit (rich-context SFT + std.* refresh)",
        "",
        f"- `dev.jsonl` SHA256 `{dev_sha}` unchanged; `test.jsonl` SHA256 `{test_sha}` whole-file check only (never parsed/loaded/trained/evaluated).",
        f"- Zero-leak gate: **{'PASS' if audit_leak['zero_leakage_pass'] else 'FAIL'}** (dev direct body-substring/long-line hits = 0; train packages disjoint from frozen devtest package list; no dev/test body hashes; no package-prefix mentions in text). `test.jsonl` was not parsed; test package disjointness uses the frozen Phase 1.5 excluded package list.",
        f"- Selector invariance probe (train task `{probe['task_id']}`): `selector(stub) == selector(gold)` = **{probe['pass']}**; selector never reads `gold_body`.",
        "",
        "## Rich-context SFT (`train_tasks_rich_p3b.jsonl`)",
        "",
        f"- Rows: **{len(rich_rows)}** (unique tasks {rich_audit['unique_tasks']}; compile+test {len(test_tasks)} unique × 3 = {test_copies} rows; non-test {rich_audit['non_test_rows']})",
        f"- Candidate stream {len(candidate_stream)}, tested {tested_candidates}, skipped overlong `>{max_sft_len}` tokens: {skipped_overlong}; parser fallback calls: {rich_audit['fallback_parser_calls']}",
        f"- Selection tiers (0=compile+test, 1=multi-file helper+std, 2=helper or std, 3=other): `{rich_audit['selection_tiers']}`",
        f"- Multi-file helper-call rows: **{rich_audit['signal_totals']['multi_file_helper_call_tasks']}**; std-using rows: **{rich_audit['signal_totals']['uses_std_tasks']}**; packages covered: **{rich_audit['packages']}**",
        f"- Rich prompt tokens p50/p90/max: **{rich_audit['prompt_tokens']['rich']['p50']:.1f} / {rich_audit['prompt_tokens']['rich']['p90']:.1f} / {rich_audit['prompt_tokens']['rich']['max']}** "
        f"(base p50 {rich_audit['prompt_tokens']['base']['p50']:.1f}, extra helper p50 {rich_audit['prompt_tokens']['extra_helper']['p50']:.1f})",
        f"- SFT total tokens (chat template + target + EOS) p50/p90/max/sum: **{rich_audit['sft_tokens']['total']['p50']:.1f} / {rich_audit['sft_tokens']['total']['p90']:.1f} / {rich_audit['sft_tokens']['total']['max']} / {sft_total_tokens:,}**",
        "",
        "## std.* refresh (`train_std_refresh_p3b.jsonl`)",
        "",
        f"- Rows: **{len(std_rows)}** ({std_audit['final']['kind_counts']}); chunk tokens {std_audit['final']['chunk_tokens']:,}; tokens per epoch incl EOS **{std_audit['final']['tokens_with_eos']:,}**; truncated {cpt_meta.get('truncated_to_max_seq_len', 0)}",
        f"- Pre-dedup usage {std_audit['pre_dedup']['usage_chunks']} chunks/{std_audit['pre_dedup']['usage_tokens']:,} tok; API {std_audit['pre_dedup']['api_chunks']} chunks/{std_audit['pre_dedup']['api_tokens']:,} tok; dedupe `{std_audit['dedupe']}`",
        f"- Selected files: {std_audit['selected_files']}; module group weights `{phase3b.STD_GROUP_WEIGHTS}`",
        "",
        "## Projected arm_b_full training hours (Phase 2 measured throughput, no overhead)",
        "",
        f"- std refresh: {audit['projected_arm_b_full_hours']['std_refresh_hours']:.3f}h; rich SFT: {audit['projected_arm_b_full_hours']['rich_sft_hours']:.3f}h; sum {audit['projected_arm_b_full_hours']['sum_hours']:.3f}h",
        "",
        "## File hashes",
        "",
        f"- rich: `{rich_audit['hashes']['train_tasks_rich_p3b.jsonl']}`",
        f"- std: `{rich_audit['hashes']['train_std_refresh_p3b.jsonl']}`",
    ]
    audit_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[build-p3b] wrote {audit_json}")
    print(f"[build-p3b] wrote {audit_md}")
    print(
        json.dumps(
            {
                "rich_rows": len(rich_rows),
                "rich_sft_total_tokens": sft_total_tokens,
                "std_rows": len(std_rows),
                "std_tokens_per_epoch": int(cpt_meta.get("total_tokens_per_epoch", 0)),
                "zero_leakage_pass": audit_leak["zero_leakage_pass"],
                "projected_hours": audit["projected_arm_b_full_hours"],
                "elapsed_s": round(time.time() - t0, 1),
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
