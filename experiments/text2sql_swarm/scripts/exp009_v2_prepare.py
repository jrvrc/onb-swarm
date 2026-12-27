#!/usr/bin/env python
"""CPU-only preparation of the EXP-009 v2 unseen on-policy harvest pool.

Reads the local/HF-cached ``gretelai/synthetic_text_to_sql`` rows, applies the
same read-only/executable audit as v1, excludes every schema and table
signature used by any v1 split (train_proposer / train_verifier /
train_repairer / dev_gate / dev_verifier / test_eval), and reserves a
deterministic 4k-6k-row unseen-schema harvest pool for frozen v1 Proposer
on-policy harvesting.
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
    DEFAULT_SEED,
    audit_and_filter_rows,
    load_raw_rows,
)
from experiments.text2sql_swarm.v2_dataset import (  # noqa: E402
    DEFAULT_HARVEST_TARGET,
    collect_v1_signatures,
    harvest_overlap_report,
    select_harvest_pool,
)


def prepare_harvest_pool(
    *,
    v1_splits_dir: str | Path,
    out_dir: str | Path,
    seed: int = DEFAULT_SEED,
    target: int = DEFAULT_HARVEST_TARGET,
    source: str = "both",
    max_rows: Optional[int] = None,
    progress_every: int = 25_000,
) -> Dict[str, Any]:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    v1 = collect_v1_signatures(v1_splits_dir)
    raw = load_raw_rows(source=source, max_rows=max_rows)
    clean, audit_stats = audit_and_filter_rows(
        raw,
        oracle=SqlOracle(),
        progress_every=progress_every,
        progress_prefix="[v2-prepare] ",
    )
    harvest_rows, selection_stats = select_harvest_pool(
        clean,
        excluded_schema_signatures=v1["schema_signatures"],
        excluded_table_signatures=v1["table_signatures"],
        target=target,
        seed=seed,
    )
    overlap = harvest_overlap_report(harvest_rows, v1_splits_dir)
    if not overlap["zero_overlap"]:
        raise RuntimeError(f"v2 harvest pool overlaps v1 splits: {overlap}")
    # Also ensure internal uniqueness of schema/table signatures.
    if (
        selection_stats["selected_unique_schema_signatures"] != len(harvest_rows)
        or selection_stats["selected_unique_table_signatures"] != len(harvest_rows)
    ):
        raise RuntimeError("v2 harvest pool is not one-row-per-unique-schema/table")
    pool_path = root / "harvest_pool.jsonl"
    with pool_path.open("w", encoding="utf-8") as fh:
        for row in harvest_rows:
            fh.write(json.dumps(row, sort_keys=True, default=str) + "\n")
    manifest = {
        "schema": "onb.exp009_v2_harvest_pool.v1",
        "dataset": "gretelai/synthetic_text_to_sql",
        "seed": int(seed),
        "v1_splits_dir": str(v1_splits_dir),
        "v1_excluded": {
            "files": v1["files"],
            "excluded_unique_schema_signatures": v1[
                "excluded_unique_schema_signatures"
            ],
            "excluded_unique_table_signatures": v1[
                "excluded_unique_table_signatures"
            ],
        },
        "audit": audit_stats,
        "selection": selection_stats,
        "overlap_audit": overlap,
        "harvest_pool_jsonl": str(pool_path),
        "harvest_pool_sha256": _sha256(pool_path),
    }
    manifest_path = root / "harvest_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--v1-splits-dir",
        default="/home/vm/.cache/onb_text2sql_data",
    )
    parser.add_argument(
        "--out-dir",
        default="/home/vm/.cache/exp009_v2_harvest_dataset",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--target", type=int, default=DEFAULT_HARVEST_TARGET)
    parser.add_argument("--source", choices=["train", "test", "both"], default="both")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--progress-every", type=int, default=25_000)
    args = parser.parse_args(argv)
    manifest = prepare_harvest_pool(
        v1_splits_dir=args.v1_splits_dir,
        out_dir=args.out_dir,
        seed=args.seed,
        target=args.target,
        source=args.source,
        max_rows=args.max_rows,
        progress_every=args.progress_every,
    )
    print(
        json.dumps(
            {
                "harvest_rows": manifest["selection"]["selected_rows"],
                "unique_schemas": manifest["selection"][
                    "selected_unique_schema_signatures"
                ],
                "unique_tables": manifest["selection"][
                    "selected_unique_table_signatures"
                ],
                "overlap_zero": manifest["overlap_audit"]["zero_overlap"],
                "overlap_shared_schema": manifest["overlap_audit"][
                    "total_shared_schema_signatures"
                ],
                "overlap_shared_table": manifest["overlap_audit"][
                    "total_shared_table_signatures"
                ],
                "manifest": str(Path(args.out_dir) / "harvest_manifest.json"),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
