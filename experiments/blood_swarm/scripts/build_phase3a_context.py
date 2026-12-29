#!/usr/bin/env python3
"""Build EXP-010 Phase 3a non-cheating rich-context dev split (CPU only).

Derives ``dev_rich_ctx.jsonl`` solely from sealed ``dev.jsonl`` task metadata /
base prompts plus pinned Blood v0.0.25 package sources.  The selector never
reads ``gold_body``; post-hoc audit checks helper coverage and target-body
leaks afterwards.  ``test.jsonl`` is only whole-file SHA256 checked and is
never parsed, opened for JSON, trained on or evaluated.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "src"
for p in (str(SRC), str(REPO_ROOT)):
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

DEFAULT_DEV = REPO_ROOT / "experiments/blood_swarm/data/dev.jsonl"
DEFAULT_TEST = REPO_ROOT / "experiments/blood_swarm/data/test.jsonl"
DEFAULT_OUT_DEV_RICH = REPO_ROOT / "experiments/blood_swarm/data/dev_rich_ctx.jsonl"
DEFAULT_BLOOD_REPO = Path("/home/vm/.cache/exp010_blood/blood")
DEFAULT_AUDIT_JSON = REPO_ROOT / "experiments/blood_swarm/artifacts/phase3a_context_audit.json"
DEFAULT_AUDIT_MD = REPO_ROOT / "experiments/blood_swarm/artifacts/phase3a_context_audit.md"
DEFAULT_TOKENIZER = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def package_declarations(pkg_files: Dict[str, Dict[str, str]]) -> Dict[str, set]:
    decls: Dict[str, set] = {}
    for prefix, files in pkg_files.items():
        names: set = set()
        for _rel, text in files.items():
            for m in re.finditer(
                r"^\s*(?:pub|priv)?\s*(?:linear\s+)?"
                r"(?:fn|struct|enum|const|type|trait|extern|service|layer)\s+"
                r"([A-Za-z_][A-Za-z0-9_]*)",
                text,
                re.M,
            ):
                names.add(m.group(1))
        decls[prefix] = names
    return decls


def missing_gold_decls(task: Dict[str, Any], decls: Dict[str, set], prompt: str) -> List[str]:
    gold_ids = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(task.get("gold_body") or "")))
    return sorted(
        ident
        for ident in gold_ids
        if ident in decls.get(str(task["package"]), set())
        and not re.search(rf"\b{re.escape(ident)}\b", prompt)
    )


def main(argv: Any = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev-jsonl", default=str(DEFAULT_DEV))
    ap.add_argument("--test-jsonl", default=str(DEFAULT_TEST))
    ap.add_argument("--blood-repo", default=str(DEFAULT_BLOOD_REPO))
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--out-dev-rich", default=str(DEFAULT_OUT_DEV_RICH))
    ap.add_argument("--out-audit-json", default=str(DEFAULT_AUDIT_JSON))
    ap.add_argument("--out-audit-md", default=str(DEFAULT_AUDIT_MD))
    args = ap.parse_args(argv)

    dev_path = Path(args.dev_jsonl)
    test_path = Path(args.test_jsonl)
    blood_repo = Path(args.blood_repo)
    out_dev_rich = Path(args.out_dev_rich)
    out_json = Path(args.out_audit_json)
    out_md = Path(args.out_audit_md)

    dev_sha = sha256_file(dev_path)
    test_sha = sha256_file(test_path)  # whole-file integrity hash only; never parsed
    if dev_sha != EXPECTED_DEV_SHA256:
        raise SystemExit(f"dev.jsonl SHA256 mismatch: {dev_sha}")
    if test_sha != EXPECTED_TEST_SHA256:
        raise SystemExit(f"test.jsonl SHA256 mismatch: {test_sha}")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    rows = read_jsonl(dev_path)
    pkg_files: Dict[str, Dict[str, str]] = {}
    for prefix in sorted({str(r["package"]) for r in rows}):
        pkg_dir = blood_repo / prefix
        if not (pkg_dir / "package.blood").is_file():
            raise SystemExit(f"missing pinned package {prefix} under {blood_repo}")
        pkg_files[prefix] = package_sandbox_files({"prefix": prefix, "dir": pkg_dir}, blood_repo)

    rich_rows: List[Dict[str, Any]] = []
    selector_results: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        prefix = str(row["package"])
        rich_row, sel = build_rich_task_row(
            row,
            pkg_files[prefix],
            tokenizer,
        )
        rich_rows.append(rich_row)
        selector_results[str(row["task_id"])] = sel
    if any("gold_body" in r or "gold_body_sha256" in r for r in rich_rows):
        raise SystemExit("internal error: gold field present in dev_rich_ctx rows")

    out_dev_rich.parent.mkdir(parents=True, exist_ok=True)
    out_dev_rich.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rich_rows) + "\n",
        encoding="utf-8",
    )

    # ---- Post-hoc audit only (after selector ran independently) ----
    decls = package_declarations(pkg_files)
    rich_by_id = {str(r["task_id"]): r for r in rich_rows}
    audit_rows: List[Dict[str, Any]] = []
    total_missing_before = 0
    total_covered = 0
    tasks_before = 0
    tasks_fully_covered = 0
    tasks_any_covered = 0
    tasks_still_missing = 0
    leak_rows: List[Dict[str, Any]] = []
    for row in rows:
        tid = str(row["task_id"])
        rich_prompt = str(rich_by_id[tid]["prompt"])
        before = missing_gold_decls(row, decls, str(row["prompt"]))
        still = missing_gold_decls(row, decls, rich_prompt)
        covered = sorted(set(before) - set(still))
        if before:
            tasks_before += 1
            total_missing_before += len(before)
            total_covered += len(covered)
            if not still:
                tasks_fully_covered += 1
            if covered:
                tasks_any_covered += 1
            if still:
                tasks_still_missing += 1
        leaks = find_target_body_leaks(rich_prompt, str(row.get("gold_body") or ""))
        if leaks:
            leak_rows.append({"task_id": tid, "leaks": leaks})
        audit_rows.append(
            {
                "task_id": tid,
                "package": row["package"],
                "file": row["file"],
                "target_name": row["target_name"],
                "mode": row["mode"],
                "base_prompt_tokens": int(rich_by_id[tid]["base_prompt_tokens"]),
                "rich_prompt_tokens": int(rich_by_id[tid]["prompt_tokens"]),
                "helper_section_tokens": int(rich_by_id[tid]["helper_section_tokens"]),
                "sibling_files_included": rich_by_id[tid]["helper_context"]["selected_sibling_files"],
                "skipped_by_cap_decls": rich_by_id[tid]["helper_context"]["skipped_by_cap_decls"],
                "missing_gold_decls_before": before,
                "missing_gold_decls_after": still,
                "covered_gold_decls": covered,
                "target_body_leaks": leaks,
            }
        )

    base_tokens = [int(r["base_prompt_tokens"]) for r in rich_rows]
    rich_tokens = [int(r["prompt_tokens"]) for r in rich_rows]
    extra_tokens = [int(r["helper_section_tokens"]) for r in rich_rows]
    sibling_file_counts = Counter(
        rel
        for r in rich_rows
        for rel in r["helper_context"]["selected_sibling_files"]
    )
    audit = {
        "schema": "onb.blood_phase3a.context_audit.v1",
        "blood_repo_commit": "427981f4d5a53da52eaa1f70b75170bd23c2de46",
        "dev_sha256": dev_sha,
        "test_sha256_whole_file_check_only": test_sha,
        "test_jsonl_parsed_loaded_trained_evaluated": False,
        "n": len(rows),
        "selector_reads_gold_body": False,
        "dev_rich_rows_contain_gold_fields": False,
        "caps": {
            "max_extra_tokens": RICH_EXTRA_TOKEN_CAP,
            "max_prompt_tokens": RICH_PROMPT_TOKEN_CAP,
        },
        "prompt_tokens": {
            "base_p50": percentile(base_tokens, 0.50),
            "base_p90": percentile(base_tokens, 0.90),
            "base_max": max(base_tokens),
            "rich_p50": percentile(rich_tokens, 0.50),
            "rich_p90": percentile(rich_tokens, 0.90),
            "rich_max": max(rich_tokens),
            "extra_p50": percentile(extra_tokens, 0.50),
            "extra_p90": percentile(extra_tokens, 0.90),
            "extra_max": max(extra_tokens),
        },
        "post_hoc_helper_coverage": {
            "tasks_with_missing_gold_helpers_before": tasks_before,
            "tasks_with_any_previously_missing_helper_now_visible": tasks_any_covered,
            "tasks_with_all_previously_missing_helpers_now_visible": tasks_fully_covered,
            "tasks_still_missing_a_previously_missing_helper": tasks_still_missing,
            "missing_helper_symbols_before": total_missing_before,
            "missing_helper_symbols_now_visible": total_covered,
            "symbol_coverage_fraction": round(total_covered / total_missing_before, 4)
            if total_missing_before
            else 1.0,
            "task_any_coverage_fraction": round(tasks_any_covered / tasks_before, 4)
            if tasks_before
            else 1.0,
            "task_full_coverage_fraction": round(tasks_fully_covered / tasks_before, 4)
            if tasks_before
            else 1.0,
        },
        "target_body_leak_audit": {
            "tasks_with_leak": len(leak_rows),
            "leaks": leak_rows,
        },
        "sibling_file_inclusion_task_counts": dict(sibling_file_counts.most_common()),
        "per_task": audit_rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    cov = audit["post_hoc_helper_coverage"]
    pt = audit["prompt_tokens"]
    md = [
        "# EXP-010 Phase 3a — Non-Cheating Helper-Signature Context Audit (dev, n=40)",
        "",
        f"- Selector never inspects/parses/references `gold_body`; `dev_rich_ctx.jsonl` contains no gold fields.",
        f"- Caps: max extra `{RICH_EXTRA_TOKEN_CAP}` tokens, max total rich prompt `{RICH_PROMPT_TOKEN_CAP}` tokens.",
        f"- `dev.jsonl` SHA256 `{dev_sha}` unchanged; `test.jsonl` SHA256 `{test_sha}` whole-file check only (never parsed/loaded/evaluated).",
        "",
        "## Prompt token counts (Qwen2.5-Coder tokenizer, prompt only)",
        "",
        "| Metric | Base prompt | Rich prompt | Extra helper section |",
        "| :--- | ---: | ---: | ---: |",
        f"| p50 | {pt['base_p50']:.1f} | {pt['rich_p50']:.1f} | {pt['extra_p50']:.1f} |",
        f"| p90 | {pt['base_p90']:.1f} | {pt['rich_p90']:.1f} | {pt['extra_p90']:.1f} |",
        f"| max | {pt['base_max']} | {pt['rich_max']} | {pt['extra_max']} |",
        "",
        "## Post-hoc helper coverage (previously missing gold-referenced helpers, Phase 2.5 baseline 28/40 tasks)",
        "",
        f"- Tasks with >=1 missing helper before: **{cov['tasks_with_missing_gold_helpers_before']}/40**",
        f"- Tasks with >=1 previously missing helper now visible: **{cov['tasks_with_any_previously_missing_helper_now_visible']}/{cov['tasks_with_missing_gold_helpers_before']}** ({100*cov['task_any_coverage_fraction']:.1f}%)",
        f"- Tasks with ALL previously missing helpers now visible: **{cov['tasks_with_all_previously_missing_helpers_now_visible']}/{cov['tasks_with_missing_gold_helpers_before']}** ({100*cov['task_full_coverage_fraction']:.1f}%)",
        f"- Missing helper symbols before: **{cov['missing_helper_symbols_before']}**; now visible: **{cov['missing_helper_symbols_now_visible']}** ({100*cov['symbol_coverage_fraction']:.1f}%)",
        f"- Tasks still missing a previously missing helper: **{cov['tasks_still_missing_a_previously_missing_helper']}**",
        f"- Target-body leak audit: **{len(leak_rows)} tasks with leaks** (normalized gold body / >=24-char gold lines checked post-hoc).",
        "",
        "## Sibling file inclusion (task counts)",
        "",
        "| File | Tasks |",
        "| :--- | ---: |",
    ]
    for rel, cnt in sibling_file_counts.most_common():
        md.append(f"| `{rel}` | {cnt} |")
    md.append("")
    if leak_rows:
        md.append("## Leak details")
        for lr in leak_rows:
            md.append(f"- `{lr['task_id']}`: {lr['leaks']}")
        md.append("")
    md.append("## Tasks still missing any previously missing helper")
    md.append("")
    for ar in audit_rows:
        if ar["missing_gold_decls_after"] and ar["missing_gold_decls_before"]:
            md.append(
                f"- `{ar['task_id']}`: still missing {ar['missing_gold_decls_after']} "
                f"(covered {ar['covered_gold_decls']}; rich {ar['rich_prompt_tokens']} tok)"
            )
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"wrote {out_dev_rich}")
    print(f"wrote {out_json}")
    print(f"wrote {out_md}")
    print(
        json.dumps(
            {
                "prompt_tokens": audit["prompt_tokens"],
                "helper_coverage": cov,
                "leak_tasks": len(leak_rows),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
