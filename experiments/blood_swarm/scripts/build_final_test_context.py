#!/usr/bin/env python3
"""EXP-010 frozen pre-flight builder for sealed ``test_rich_ctx.jsonl`` (CPU).

Uses the exact frozen Phase 3a non-cheating helper-signature selector
(``phase3a.build_rich_task_row``) with unchanged caps and logic.  The selector
never reads gold target bodies; this script additionally proves
``selector(stub_body) == selector(gold_body)`` per task and audits that the
built prompts contain zero target-body leaks.

Writes local-only ``test_rich_ctx.jsonl`` plus compact aggregate audit
JSON/Markdown (token stats, hashes, invariance/leak proofs).  It never prints
prompts or target bodies and never tunes caps/selection based on test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping

REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.blood_swarm.dataset import (  # noqa: E402
    package_sandbox_files,
    percentile,
)
from experiments.blood_swarm.phase3a import (  # noqa: E402
    EXPECTED_DEV_SHA256,
    EXPECTED_TEST_SHA256,
    RICH_EXTRA_TOKEN_CAP,
    RICH_PROMPT_TOKEN_CAP,
    build_rich_task_row,
    find_target_body_leaks,
    sha256_file,
)
from onb_swarm.blood_symbol_index import (  # noqa: E402
    DEFAULT_STD_CACHE,
    _is_test_path,
    load_std_entries,
)

DEFAULT_TEST = REPO_ROOT / "experiments/blood_swarm/data/test.jsonl"
DEFAULT_DEV = REPO_ROOT / "experiments/blood_swarm/data/dev.jsonl"
DEFAULT_OUT_TEST_RICH = REPO_ROOT / "experiments/blood_swarm/data/test_rich_ctx.jsonl"
DEFAULT_BLOOD_REPO = Path("/home/vm/.cache/exp010_blood/blood")
DEFAULT_AUDIT_JSON = (
    REPO_ROOT / "experiments/blood_swarm/artifacts/final_test_context_audit.json"
)
DEFAULT_AUDIT_MD = (
    REPO_ROOT / "experiments/blood_swarm/artifacts/final_test_context_audit.md"
)
DEFAULT_TOKENIZER = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
EXPECTED_TEST_ROWS = 102


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def main(argv: Any = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-jsonl", default=str(DEFAULT_TEST))
    ap.add_argument("--dev-jsonl", default=str(DEFAULT_DEV))
    ap.add_argument("--blood-repo", default=str(DEFAULT_BLOOD_REPO))
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--out-test-rich", default=str(DEFAULT_OUT_TEST_RICH))
    ap.add_argument("--out-audit-json", default=str(DEFAULT_AUDIT_JSON))
    ap.add_argument("--out-audit-md", default=str(DEFAULT_AUDIT_MD))
    args = ap.parse_args(argv)

    test_path = Path(args.test_jsonl)
    dev_path = Path(args.dev_jsonl)
    blood_repo = Path(args.blood_repo)
    out_rich = Path(args.out_test_rich)
    out_json = Path(args.out_audit_json)
    out_md = Path(args.out_audit_md)

    # Whole-file hash checks before parsing the freshly-unsealed final test split.
    test_sha = sha256_file(test_path)
    if test_sha != EXPECTED_TEST_SHA256:
        raise SystemExit(
            f"test.jsonl SHA256 mismatch: {test_sha} != {EXPECTED_TEST_SHA256}"
        )
    dev_sha = sha256_file(dev_path)
    if dev_sha != EXPECTED_DEV_SHA256:
        raise SystemExit(
            f"dev.jsonl SHA256 mismatch: {dev_sha} != {EXPECTED_DEV_SHA256}"
        )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    rows = read_jsonl(test_path)
    if len(rows) != EXPECTED_TEST_ROWS:
        raise SystemExit(f"expected {EXPECTED_TEST_ROWS} test rows, got {len(rows)}")
    if len({str(r["task_id"]) for r in rows}) != len(rows):
        raise SystemExit("duplicate task_id in test.jsonl")

    packages: Dict[str, Dict[str, str]] = {}
    for prefix in sorted({str(r["package"]) for r in rows}):
        pkg_dir = blood_repo / prefix
        if not (pkg_dir / "package.blood").is_file():
            raise SystemExit(f"missing pinned package {prefix} under {blood_repo}")
        packages[prefix] = package_sandbox_files(
            {"prefix": prefix, "dir": pkg_dir}, blood_repo
        )

    rich_rows: List[Dict[str, Any]] = []
    invariance_pass = 0
    invariance_mismatches: List[str] = []
    leak_tasks: List[str] = []
    leak_total = 0
    for row in rows:
        tid = str(row["task_id"])
        prefix = str(row["package"])
        pkg_files = packages[prefix]
        stub_body = "STUB_BODY_SENTINEL_NOT_USED_BY_SELECTOR"
        task_stub = {
            **row,
            "gold_body": stub_body,
            "gold_body_sha256": hashlib.sha256(stub_body.encode("utf-8")).hexdigest(),
        }
        row_gold, sel_gold = build_rich_task_row(row, pkg_files, tokenizer)
        row_stub, sel_stub = build_rich_task_row(task_stub, pkg_files, tokenizer)
        if _canonical(row_stub) == _canonical(row_gold) and _canonical(sel_stub) == _canonical(
            sel_gold
        ):
            invariance_pass += 1
        else:
            invariance_mismatches.append(tid)
        if "gold_body" in row_gold or "gold_body_sha256" in row_gold:
            raise SystemExit("internal error: gold field present in test_rich_ctx row")
        leaks = find_target_body_leaks(
            str(row_gold["prompt"]), str(row.get("gold_body") or "")
        )
        if leaks:
            leak_total += len(leaks)
            leak_tasks.append(tid)
        rich_rows.append(row_gold)

    if invariance_mismatches:
        raise SystemExit(
            f"selector(stub) != selector(gold) on {len(invariance_mismatches)} tasks"
        )
    if leak_total != 0:
        raise SystemExit(f"target-body leaks found in rich prompt: {leak_total}")

    out_rich.parent.mkdir(parents=True, exist_ok=True)
    out_rich.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rich_rows)
        + "\n",
        encoding="utf-8",
    )

    base_tokens = [int(r["base_prompt_tokens"]) for r in rich_rows]
    rich_tokens = [int(r["prompt_tokens"]) for r in rich_rows]
    extra_tokens = [int(r["helper_section_tokens"]) for r in rich_rows]
    mode_counts = Counter(str(r["mode"]) for r in rich_rows)
    package_counts = Counter(str(r["package"]) for r in rich_rows)
    helper_counts = [
        int(r["helper_context"]["selected_same_file_count"])
        + int(r["helper_context"]["selected_sibling_count"])
        for r in rich_rows
    ]
    sibling_file_counts = Counter(
        rel for r in rich_rows for rel in r["helper_context"]["selected_sibling_files"]
    )

    # Build (or verify cached) std-only symbol index; no task packages are
    # globally indexed -- task-local package siblings are added per lookup.
    std_entries, std_meta = load_std_entries(
        blood_repo, cache_path=DEFAULT_STD_CACHE
    )
    if not std_entries:
        raise SystemExit("std-only symbol index is empty")
    if any(entry.source != "std" for entry in std_entries):
        raise SystemExit("std-only symbol index contains non-std entries")
    test_like = [e.file for e in std_entries if _is_test_path(e.file)]
    if test_like:
        raise SystemExit(f"std index includes test files: {test_like[:3]}")
    cache_path = Path(DEFAULT_STD_CACHE)
    cache_info = {
        "path": str(cache_path),
        "entry_count": len(std_entries),
        "include_test_files": False,
        "cache_hit": bool(std_meta.get("cache_hit")),
        "cache_sha256": sha256_file(cache_path) if cache_path.is_file() else "",
    }

    audit: Dict[str, Any] = {
        "schema": "onb.blood_final_test.context_audit.v1",
        "selector": "phase3a.build_rich_task_row (frozen, unchanged)",
        "selector_reads_gold_body": False,
        "test_jsonl_sha256": test_sha,
        "dev_jsonl_sha256": dev_sha,
        "n": len(rows),
        "test_rich_ctx_sha256": sha256_file(out_rich),
        "test_rich_ctx_rows_contain_gold_fields": any(
            "gold_body" in r or "gold_body_sha256" in r for r in rich_rows
        ),
        "caps": {
            "max_extra_tokens": RICH_EXTRA_TOKEN_CAP,
            "max_prompt_tokens": RICH_PROMPT_TOKEN_CAP,
        },
        "zero_leak_proof": {
            "selector_stub_gold_invariance_tasks_checked": len(rows),
            "selector_stub_gold_invariance_pass": invariance_pass,
            "selector_stub_gold_invariance_all_pass": invariance_pass == len(rows),
            "target_body_leak_tasks": len(leak_tasks),
            "target_body_leak_count": leak_total,
            "zero_target_body_leaks": leak_total == 0,
        },
        "mode_counts": dict(sorted(mode_counts.items())),
        "package_count": len(package_counts),
        "package_counts": dict(sorted(package_counts.items())),
        "prompt_tokens": {
            "base_mean": round(sum(base_tokens) / len(base_tokens), 2),
            "base_p50": percentile(base_tokens, 0.50),
            "base_p90": percentile(base_tokens, 0.90),
            "base_max": max(base_tokens),
            "rich_mean": round(sum(rich_tokens) / len(rich_tokens), 2),
            "rich_p50": percentile(rich_tokens, 0.50),
            "rich_p90": percentile(rich_tokens, 0.90),
            "rich_max": max(rich_tokens),
            "extra_mean": round(sum(extra_tokens) / len(extra_tokens), 2),
            "extra_p50": percentile(extra_tokens, 0.50),
            "extra_p90": percentile(extra_tokens, 0.90),
            "extra_max": max(extra_tokens),
        },
        "helper_selection": {
            "selected_decls_mean": round(sum(helper_counts) / len(helper_counts), 2),
            "selected_decls_p50": percentile(helper_counts, 0.50),
            "selected_decls_p90": percentile(helper_counts, 0.90),
            "selected_decls_max": max(helper_counts),
            "sibling_files_distinct": len(sibling_file_counts),
        },
        "std_symbol_index": cache_info,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    pt = audit["prompt_tokens"]
    md = [
        "# EXP-010 Final Frozen Test Pre-Flight Context Audit (`test.jsonl`, n=102)",
        "",
        f"- `test.jsonl` SHA256 `{test_sha}` verified before parsing; `dev.jsonl` SHA256 `{dev_sha}` unchanged.",
        f"- Selector: frozen `phase3a.build_rich_task_row` (caps extra={RICH_EXTRA_TOKEN_CAP}, prompt={RICH_PROMPT_TOKEN_CAP}); no logic/cap changes.",
        f"- Zero-leak proof: `selector(stub) == selector(gold)` **{invariance_pass}/{len(rows)} PASS**; target-body leaks **{leak_total}** across {len(rows)} tasks; output rows contain no gold fields.",
        f"- Modes: `{dict(sorted(mode_counts.items()))}`; packages: **{len(package_counts)}**.",
        "",
        "## Prompt token stats (exact Qwen2.5-Coder-1.5B-Instruct tokenizer)",
        "",
        "| Field | mean | p50 | p90 | max |",
        "| :--- | ---: | ---: | ---: | ---: |",
        f"| Base prompt | {pt['base_mean']:.1f} | {pt['base_p50']:.1f} | {pt['base_p90']:.1f} | {pt['base_max']} |",
        f"| Rich prompt | {pt['rich_mean']:.1f} | {pt['rich_p50']:.1f} | {pt['rich_p90']:.1f} | {pt['rich_max']} |",
        f"| Helper section only | {pt['extra_mean']:.1f} | {pt['extra_p50']:.1f} | {pt['extra_p90']:.1f} | {pt['extra_max']} |",
        "",
        f"- Helper declarations selected/task: mean {audit['helper_selection']['selected_decls_mean']}, p50 {audit['helper_selection']['selected_decls_p50']}, p90 {audit['helper_selection']['selected_decls_p90']}, max {audit['helper_selection']['selected_decls_max']}.",
        f"- Std-only symbol index: **{len(std_entries):,}** entries (no test files, `source=std` only; task-local package siblings indexed per lookup only); cache `{cache_path}` sha256 `{cache_info['cache_sha256']}`.",
        "",
    ]
    out_md.write_text("\n".join(md), encoding="utf-8")

    print(
        json.dumps(
            {
                "n": len(rows),
                "test_rich_ctx_sha256": audit["test_rich_ctx_sha256"],
                "zero_leak_proof": audit["zero_leak_proof"],
                "mode_counts": audit["mode_counts"],
                "package_count": audit["package_count"],
                "prompt_tokens": audit["prompt_tokens"],
                "helper_selection": audit["helper_selection"],
                "std_symbol_index": cache_info,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
