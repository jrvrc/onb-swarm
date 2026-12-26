#!/usr/bin/env python
"""CPU-only prototype audit for suspicious binary-predicate argument swaps.

Reads a local dev JSONL where each row has ``sentence``, ``ast`` or
``formula``, ``label``, and optionally ``mutation_type``.  Ground truth is
``mutation_type == "swapped_args"`` when that field is present; otherwise the
label is treated as positive for NO/false/0 rows.  Prints precision, recall,
false-alarm rate, and confusion counts.  No data is downloaded or committed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from onb_swarm.arg_order_check import evaluate_arg_order_rows  # noqa: E402


def _load_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            text = line.strip()
            if not text:
                continue
            try:
                value = json.loads(text)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            rows.append(value)
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--jsonl",
        default=None,
        help="Local dev JSONL with sentence, ast/formula, label, optional mutation_type.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the metrics summary as JSON instead of text.",
    )
    args = parser.parse_args(argv)

    if not args.jsonl:
        parser.print_usage(sys.stderr)
        print(
            "error: --jsonl <local-dev-path> is required; pass a local JSONL "
            "with sentence, ast/formula, label (and optional mutation_type). "
            "No FOLIO rows are bundled with this repository.",
            file=sys.stderr,
        )
        return 2

    path = Path(args.jsonl)
    if not path.is_file():
        print(f"error: JSONL file not found: {path}", file=sys.stderr)
        return 2
    try:
        rows = _load_rows(path)
    except (OSError, ValueError) as exc:
        print(f"error: could not read JSONL: {exc}", file=sys.stderr)
        return 2
    if not rows:
        print(f"error: no rows found in {path}", file=sys.stderr)
        return 2

    summary = evaluate_arg_order_rows(rows)
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(f"Argument-order audit: {path} ({summary['rows_scored']} scored rows)")
        print(f"  ground truth: {summary['ground_truth']}")
        print(
            f"  confusion: tp={summary['tp']} fp={summary['fp']} "
            f"fn={summary['fn']} tn={summary['tn']} "
            f"(flagged={summary['flagged']}, positives={summary['positives']})"
        )
        print(
            f"  precision={summary['precision']:.4f} "
            f"recall={summary['recall']:.4f} "
            f"false_alarm_rate={summary['false_alarm_rate']:.4f} "
            f"f1={summary['f1']:.4f}"
        )
        for err in summary.get("errors", [])[:5]:
            print(f"  warning: {err}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
