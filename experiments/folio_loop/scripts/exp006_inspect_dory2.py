#!/usr/bin/env python
"""EXP-006 Step 3.1: inspect Dory2.0 lightweight metadata / modeling map (CPU).

Reads ONLY cached config/tokenizer metadata (never ``*.safetensors`` weights)
and records the exact 14-prelude / 24-core / 14-coda module map, cache slot
structure, and lightweight NeMo Automodel reference file hashes.  Writes
``experiments/folio_loop/exp006_dory2_inspection.json``; zero GPU/Modal spend.
"""

from __future__ import annotations

import glob
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

try:
    REPO_ROOT = Path(__file__).resolve().parents[3]
    if not (REPO_ROOT / "experiments").is_dir():
        raise IndexError
except (IndexError, OSError):
    REPO_ROOT = Path.cwd()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from onb_swarm.dory2_fork import (  # noqa: E402
    DORY2_CACHE_STRUCTURE,
    DORY2_MODEL_ID,
    DORY2_REFERENCE_MODELING_LICENSE,
    DORY2_WEIGHT_LICENSE,
    inspect_dory2_config,
)

EXP = REPO_ROOT / "experiments" / "folio_loop"
OUT = EXP / "exp006_dory2_inspection.json"
HF_SNAPSHOT_GLOB = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--nvidia--NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
    / "snapshots"
    / "*"
)
LOCAL_METADATA = (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "chat_template.jinja",
    "special_tokens_map.json",
)
REPO_URL = "https://github.com/NVIDIA-NeMo/Automodel/tree/main/nemo_automodel/components/models/dory2"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_meta(path: Path) -> Dict[str, Any]:
    resolved = path.resolve()
    return {
        "path": str(path),
        "resolved_path": str(resolved),
        "bytes": int(resolved.stat().st_size),
        "sha256": _sha256(resolved),
    }


def main() -> int:
    snapshots = sorted(glob.glob(str(HF_SNAPSHOT_GLOB)))
    if not snapshots:
        raise FileNotFoundError("Dory2 local metadata cache not found")
    snap = Path(snapshots[0])
    config = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    meta_files = []
    for name in LOCAL_METADATA:
        p = snap / name
        if p.is_file() or p.is_symlink():
            meta_files.append({"name": name, **_file_meta(p)})
    weights_present = sorted(
        [p.name for p in snap.iterdir() if p.name.endswith(".safetensors")]
    )
    inspection = inspect_dory2_config(SimpleNamespace(**config))
    inspection["inspection_schema"] = "onb.dory2_inspection.v1"
    inspection["source"] = {
        "local_hf_snapshot": str(snap),
        "local_metadata_files": meta_files,
        "local_safetensors_present": weights_present,
        "weights_downloaded_for_exp006": False,
        "hf_repo_modeling_py_files": [],
        "reference_modeling_repo": REPO_URL,
        "reference_modeling_license": DORY2_REFERENCE_MODELING_LICENSE,
    }
    ref_dir = Path("/tmp/opencode/dory2_ref")
    ref_files: List[Dict[str, Any]] = []
    if ref_dir.is_dir():
        for p in sorted(ref_dir.glob("*.py")):
            ref_files.append(
                {
                    "name": p.name,
                    "bytes": int(p.stat().st_size),
                    "sha256": _sha256(p),
                    "url": f"{REPO_URL}/{p.name}",
                }
            )
    inspection["source"]["reference_lightweight_modeling_files"] = ref_files
    inspection["source"]["reference_lightweight_bytes"] = sum(
        int(x["bytes"]) for x in ref_files
    )
    assert inspection["source"]["local_safetensors_present"] == []
    assert inspection["layout"]["n_input_layers"] == 14
    assert inspection["layout"]["n_recurrent_layers"] == 24
    assert inspection["layout"]["n_output_layers"] == 14
    inspection["cache_structure_verified"] = DORY2_CACHE_STRUCTURE
    OUT.write_text(
        json.dumps(inspection, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "written": str(OUT),
                "model_id": DORY2_MODEL_ID,
                "weight_license": DORY2_WEIGHT_LICENSE,
                "layout": inspection["layout"]["roles"],
                "module_paths": {
                    role: inspection["module_paths"][role]["range"]
                    for role in ("prelude", "core", "coda")
                },
                "cache_slots": {
                    key: inspection["cache_slots"][key]
                    for key in (
                        "prelude_slots",
                        "coda_attention_slots",
                        "coda_gdp_slots",
                    )
                },
                "local_metadata_bytes": sum(x["bytes"] for x in meta_files),
                "reference_lightweight_bytes": inspection["source"][
                    "reference_lightweight_bytes"
                ],
                "weights_downloaded": False,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
