#!/usr/bin/env python
"""EXP-009 CPU dataset audit + deterministic schema-disjoint split builder.

Downloads ``gretelai/synthetic_text_to_sql`` via ``huggingface_hub`` (cached;
no rows committed), filters to single-query read-only SELECT/WITH gold SQL that
executes cleanly in an isolated ``:memory:`` SQLite with non-empty rows, then
constructs schema/table-signature disjoint role datasets:

* ``train_proposer`` (~3.5k rows)
* ``train_verifier`` (~3.5k balanced 50/50 YES/NO pairs)
* ``train_repairer`` (~1.75k broken -> fixed SQL pairs)
* ``dev_gate`` (250 rows) + ``dev_verifier`` (derived pairs on same schemas)
* ``test_eval`` (200 unseen-schema rows, never used for training)

Generated data JSONL files are local-only and git-ignored; a compact audit
report JSON can be committed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onb_swarm.sql_oracle import SqlOracle  # noqa: E402
from experiments.text2sql_swarm.dataset import (  # noqa: E402
    DATASET_NAME,
    DEFAULT_SEED,
    DEFAULT_TARGETS,
    PRIMARY_SPLITS,
    audit_and_filter_rows,
    build_role_splits,
    load_raw_rows,
    split_overlap_report,
    summarize_splits,
    write_splits,
)


def run_audit(
    *,
    out_dir: str | Path,
    report_path: Optional[str | Path],
    seed: int = DEFAULT_SEED,
    source: str = "both",
    max_rows: Optional[int] = None,
    parquet_path: Optional[str] = None,
    write_data: bool = True,
    include_ordered_schema_tokens: bool = True,
    progress_every: int = 10_000,
) -> Dict[str, Any]:
    raw = load_raw_rows(
        source=source,
        parquet_path=parquet_path,
        max_rows=max_rows,
    )
    oracle = SqlOracle()
    clean_rows, filter_stats = audit_and_filter_rows(
        raw,
        oracle=oracle,
        progress_every=progress_every,
        progress_prefix="[audit] ",
    )
    if not clean_rows:
        raise RuntimeError("no clean executable rows survived filtering")
    splits = build_role_splits(
        clean_rows,
        seed=seed,
        targets=DEFAULT_TARGETS,
        oracle=oracle,
        include_ordered_schema_tokens=include_ordered_schema_tokens,
    )
    overlap = split_overlap_report(splits)
    if not overlap["zero_overlap"]:
        raise RuntimeError(f"schema/table leakage detected: {overlap}")
    # Also verify derived dev_verifier schemas stay inside dev_gate only.
    dev_schema = {r["schema_signature"] for r in splits["dev_gate"]}
    dev_verifier_schema = {r["schema_signature"] for r in splits["dev_verifier"]}
    dev_verifier_subset = dev_verifier_schema.issubset(dev_schema)
    if not dev_verifier_subset:
        raise RuntimeError("dev_verifier contains a schema outside dev_gate")
    summary = summarize_splits(splits)
    if write_data:
        written_raw = write_splits(splits, out_dir)
        # Keep report paths relative/name-only (portable across local/Kaggle).
        written = {k: Path(v).name for k, v in written_raw.items()}
    else:
        written = {}
    report: Dict[str, Any] = {
        "schema": "onb.text2sql_dataset_audit.v1",
        "dataset": DATASET_NAME,
        "license": "Apache-2.0",
        "seed": int(seed),
        "audit": filter_stats,
        "splits": summary,
        "disjointness": overlap,
        "dev_verifier_schema_subset_of_dev_gate": bool(dev_verifier_subset),
        "metadata": dict(splits.get("metadata") or {}),
        "written_files": written,
    }
    if report_path:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return report


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "experiments/text2sql_swarm/data"),
    )
    parser.add_argument(
        "--report",
        default=str(
            REPO_ROOT / "experiments/text2sql_swarm/artifacts/dataset_audit.json"
        ),
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--source",
        choices=["train", "test", "both"],
        default="both",
    )
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--parquet-path", default=None)
    parser.add_argument("--no-write-splits", action="store_true")
    parser.add_argument(
        "--no-ordered-schema-tokens",
        action="store_true",
    )
    parser.add_argument("--progress-every", type=int, default=10_000)
    args = parser.parse_args(argv)
    report = run_audit(
        out_dir=args.out_dir,
        report_path=args.report,
        seed=args.seed,
        source=args.source,
        max_rows=args.max_rows,
        parquet_path=args.parquet_path,
        write_data=not args.no_write_splits,
        include_ordered_schema_tokens=not args.no_ordered_schema_tokens,
        progress_every=args.progress_every,
    )
    audit = report["audit"]
    print(
        f"AUDIT {report['dataset']}: total={audit['total_rows']} "
        f"clean_executable={audit['clean_executable_rows']} "
        f"yield={audit['executable_yield_percent']}% "
        f"unique_schema_groups={audit['clean_unique_table_signatures']}"
    )
    for name in list(PRIMARY_SPLITS) + ["dev_verifier"]:
        info = report["splits"][name]
        print(
            f"  {name}: rows={info['rows']} "
            f"schemas={info['unique_schema_signatures']} "
            f"table_sigs={info['unique_table_signatures']}"
        )
    dis = report["disjointness"]
    print(
        "  disjointness: "
        f"shared_schemas={dis['total_shared_schema_signatures']} "
        f"shared_table_signatures={dis['total_shared_table_signatures']} "
        f"zero_overlap={dis['zero_overlap']}"
    )
    meta = report.get("metadata") or {}
    print("  verifier labels:", meta.get("verifier_label_counts"))
    print("  verifier mutations:", meta.get("verifier_mutation_counts"))
    print("  repairer mutations:", meta.get("repairer_mutation_counts"))
    print("  repairer statuses:", meta.get("repairer_status_counts"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
