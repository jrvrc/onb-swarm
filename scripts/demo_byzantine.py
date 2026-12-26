#!/usr/bin/env python
"""Run the deterministic simulated CPU poisoned-peer demo.

4 simulated peers (3 healthy, 1 corrupted) side-by-side:
  LEFT  unguarded shared state -> corrupted peer flips facts -> collapse
  RIGHT onb-swarm             -> Ed25519 verify + sanity_gate + rollback
                                 quarantines poison -> target score preserved

Zero GPU, zero network, zero paid API calls.  Simulated CPU fault-tolerance
demo only, not a benchmark result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from onb_swarm.byzantine_demo import format_demo, run_demo  # noqa: E402


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=4, help="Number of simulated rounds.")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary instead of table.")
    args = parser.parse_args(argv)
    summary = run_demo(rounds=max(1, int(args.rounds)))
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    else:
        print(format_demo(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
