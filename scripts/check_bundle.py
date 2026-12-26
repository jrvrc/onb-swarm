#!/usr/bin/env python
"""Pre-upload release & license guard for an onb-swarm model bundle.

Usage:
    python scripts/check_bundle.py --bundle-dir <path> \
        [--require-adapter-only] [--check-hashes]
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

from onb_swarm.bundle_check import (  # noqa: E402
    DEFAULT_MAX_WEIGHT_MB,
    check_bundle,
    format_bundle_result,
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--bundle-dir", required=True, help="Directory to validate.")
    parser.add_argument(
        "--require-adapter-only",
        action="store_true",
        help="Reject full base-model shard names and oversized weight files.",
    )
    parser.add_argument(
        "--check-hashes",
        action="store_true",
        help="Verify SHA256 manifest entries when a manifest is present.",
    )
    parser.add_argument(
        "--max-weight-mb",
        type=float,
        default=DEFAULT_MAX_WEIGHT_MB,
        help=f"Adapter-only per-file weight size limit in MB (default {DEFAULT_MAX_WEIGHT_MB:g}).",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON result.")
    args = parser.parse_args(argv)
    result = check_bundle(
        args.bundle_dir,
        require_adapter_only=bool(args.require_adapter_only),
        check_hashes=bool(args.check_hashes),
        max_weight_bytes=int(max(0.001, float(args.max_weight_mb)) * 1024 * 1024),
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    else:
        print(format_bundle_result(result))
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
