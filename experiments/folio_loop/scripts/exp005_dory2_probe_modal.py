#!/usr/bin/env python
"""EXP-005 Dory2 Modal probe: build image, prewarm HF cache, check imports."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import modal

try:
    REPO_ROOT = Path(__file__).resolve().parents[3]
    if not (REPO_ROOT / "experiments").is_dir():
        raise IndexError
except (IndexError, OSError):
    REPO_ROOT = Path("/root/onb-swarm")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODEL = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"

HF_VOLUME = modal.Volume.from_name("onb-hf-cache", create_if_missing=True)
OUT_VOLUME = modal.Volume.from_name("onb-moe-out", create_if_missing=True)


def _ignore_build_path(path: Path) -> bool:
    skip = {
        ".git", ".venv", "__pycache__", "dist", "build", "kaggle_out",
        "kaggle_runner", "open_neural_bus.egg-info", ".pytest_cache",
        "demo_assets", "spaces", "zebralogic_swarm",
    }
    return bool(set(path.parts) & skip)


_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.8.0",
        "triton==3.4.0",
        "fla-core==0.6.2",
        "einops",
        "transformers>=4.57.0,<5",
        "accelerate==1.1.1",
        "peft>=0.13",
        "huggingface_hub>=0.34.0,<1",
        "safetensors>=0.4.5",
        "numpy<2.3",
        "pyyaml>=6.0",
        "xgrammar>=0.1.10",
        "z3-solver>=4.12",
    )
    .pip_install("git+https://github.com/jrvrc/open-neural-bus.git@v1.1.0")
    .add_local_dir(
        str(REPO_ROOT),
        remote_path="/root/onb-swarm",
        copy=True,
        ignore=_ignore_build_path,
    )
    .run_commands("pip install --no-deps -e /root/onb-swarm")
)

app = modal.App("onb-swarm-folio-exp005-dory2-probe")


@app.function(
    image=_IMAGE,
    cpu=4,
    memory=8192,
    timeout=1200,
    volumes={
        "/root/.cache/huggingface": HF_VOLUME,
        "/out": OUT_VOLUME,
    },
)
def probe() -> dict:
    import importlib
    import json
    import os
    import subprocess

    t0 = time.time()
    info = {}
    for mod in ("torch", "triton", "fla", "transformers", "xgrammar", "safetensors", "huggingface_hub"):
        try:
            m = importlib.import_module(mod)
            info[mod] = getattr(m, "__version__", "ok")
        except Exception as exc:
            info[mod] = f"ERROR:{type(exc).__name__}:{exc}"
    import torch

    info["cuda_available"] = torch.cuda.is_available()

    from huggingface_hub import snapshot_download

    patterns = [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
        "model.safetensors.index.json",
        "model-*.safetensors",
    ]
    local = snapshot_download(MODEL, allow_patterns=patterns)
    info["model_dir"] = local
    files = sorted(os.listdir(local))
    info["files"] = files
    info["total_bytes"] = sum(os.path.getsize(os.path.join(local, f)) for f in files)

    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast.from_pretrained(local, local_files_only=True)
    info["tokenizer_len"] = len(tok)
    info["tokenizer_eos"] = tok.eos_token_id
    info["hf_disk_usage"] = subprocess.check_output(["du", "-sh", "/root/.cache/huggingface"]).decode().strip()

    # Exercise our loader imports and FLA op imports without loading the 8B model.
    sys.path.insert(0, "/root/onb-swarm")
    import experiments.folio_loop.dory2_model as dm
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule

    info["dory2_model_import"] = True
    info["fla_chunk"] = getattr(chunk_gated_delta_rule, "__name__", "ok")
    info["fla_recurrent"] = getattr(fused_recurrent_gated_delta_rule, "__name__", "ok")
    try:
        HF_VOLUME.commit()
    except Exception as exc:
        info["hf_commit_error"] = str(exc)
    info["wall_sec"] = round(time.time() - t0, 2)
    print(json.dumps(info, indent=2), flush=True)
    return json.dumps(info)


@app.local_entrypoint()
def main():
    result = probe.remote()
    print("PROBE_RESULT_STR", result)
