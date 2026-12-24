#!/usr/bin/env python
"""Compute exact McNemar significance for the ZebraLogic swarm benchmark.

Usage:
    python scripts/analyze_mcnemar.py \\
        --cases experiments/zebralogic_swarm/artifacts/swarm_zebralogic1000_modal.cases.jsonl \\
        --out experiments/zebralogic_swarm/artifacts/swarm_zebralogic1000_mcnemar.json
"""

from __future__ import annotations

from onb_swarm.mcnemar import main

if __name__ == "__main__":
    raise SystemExit(main())
