#!/usr/bin/env python
"""Render an ``onb.trace.v2`` JSON/JSONL trace or SQLite blackboard as a
self-contained static HTML replay viewer (zero external dependencies).

Usage:
    python scripts/replay_trace.py --sample --out /tmp/onb_replay_sample.html
    python scripts/replay_trace.py --input trace.jsonl --out replay.html
    python scripts/replay_trace.py --input blackboard.sqlite --out replay.html
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from onb_swarm.trace_replay import (  # noqa: E402
    events_from_sample,
    load_trace_file,
    render_replay_html,
    write_sample_trace,
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero-dependency HTML trace replay viewer for onb.trace.v2 / SQLite blackboards."
    )
    parser.add_argument(
        "--input",
        default=None,
        help="onb.trace.v2 JSON/JSONL file or SQLite blackboard DB. Omit to use the built-in sample.",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Use the built-in deterministic sample trace (works out of the box).",
    )
    parser.add_argument(
        "--out",
        default="/tmp/onb_replay_sample.html",
        help="Output self-contained HTML path (default /tmp/onb_replay_sample.html).",
    )
    parser.add_argument(
        "--write-sample",
        default=None,
        help="Optional path to also write the built-in sample trace as JSONL.",
    )
    parser.add_argument(
        "--title",
        default="onb-swarm Trace Replay Viewer",
        help="HTML page title.",
    )
    args = parser.parse_args(argv)

    if args.write_sample:
        sample_path = write_sample_trace(args.write_sample)
        print(f"sample trace written: {sample_path}")

    if args.sample or not args.input:
        events = events_from_sample()
    else:
        events = load_trace_file(args.input)

    html_text = render_replay_html(events, title=args.title)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_text, encoding="utf-8")
    items = sorted({str(e.get("turn_id", "")) for e in events})
    rounds = sorted({int(e.get("round", 0)) for e in events})
    print(
        f"wrote {out} ({len(html_text)} bytes, {len(events)} events, "
        f"{len(items)} items, rounds {min(rounds) if rounds else 0}..{max(rounds) if rounds else 0})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
