#!/usr/bin/env python
"""Standalone Modal wrapper for the published ZebraLogic swarm benchmark.

Two functions:

* ``verify_published_artifacts`` (CPU) runs ``reproduce_metrics.py`` over the
  checked-in 1,000-puzzle artifacts and exact McNemar report.
* ``probe_gpu_adapter_contract`` (optional L4 smoke) loads
  ``Qwen/Qwen2.5-1.5B-Instruct`` and the checked-in unmerged ``r=8``
  Verifier/Parser-B adapters through the public ``onb.backends.lora`` API,
  verifying upper-layer scope (17..27), ``prefill_disabled_verified`` and
  zero idle drift. It does NOT run the full 1,000-puzzle evaluation.

The certified full run is preserved in
``artifacts/swarm_zebralogic1000_modal.{json,cases.jsonl,md}`` and was
evaluated on 2026-12-24 (`open-neural-bus` branch ``exp/logic-swarm`` commit
``2ff04d0``, Modal L4, $0.23993 successful eval). Use ``modal run`` only with
an explicit Modal budget check.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTERS = {
    "inverse_verifier": REPO_ROOT
    / "experiments/zebralogic_swarm/adapters/swarm_verifier_lora",
    "parser_b": REPO_ROOT
    / "experiments/zebralogic_swarm/adapters/swarm_parser_b_lora",
}

_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.57.0,<5",
        "accelerate==1.1.1",
        "safetensors>=0.4.5",
        "numpy<2.3",
        "pyyaml>=6.0",
    )
    .pip_install("git+https://github.com/jrvrc/open-neural-bus.git@v1.1.0")
    .add_local_dir(
        str(REPO_ROOT),
        remote_path="/root/onb-swarm",
        copy=True,
        ignore=lambda p: bool(
            {".git", ".venv", "__pycache__", "dist", "build"} & set(p.parts)
        ),
    )
    .run_commands("pip install --no-deps -e /root/onb-swarm")
)

app = modal.App("onb-swarm-zebralogic1000")


@app.function(image=_IMAGE, cpu=2, timeout=600)
def verify_published_artifacts() -> dict:
    proc = subprocess.run(
        [
            "python",
            "/root/onb-swarm/experiments/zebralogic_swarm/scripts/reproduce_metrics.py",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return {"stdout": proc.stdout, "returncode": proc.returncode}


@app.function(image=_IMAGE, gpu="L4", timeout=600)
def probe_gpu_adapter_contract() -> dict:
    """Mount both unmerged r=8 adapters on the frozen host (zero merge)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from onb.backends.lora import LoRABackend
    from onb.trace import TraceRecorder
    from onb_swarm import assert_idle_zero_drift, validate_swarm_fork_contract

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    backend = LoRABackend(
        model,
        suffixes=("q_proj", "v_proj"),
        layer_indices=list(range(17, 28)),
        upper_layer_start=17,
        kv_cache_policy="upper_layers_only",
    )
    for name, path in ADAPTERS.items():
        root = Path("/root/onb-swarm") / path.relative_to(REPO_ROOT)
        backend.load_peft_adapter(name, root)
    assert sorted(backend.registered) == sorted(ADAPTERS)
    assert backend.layer_indices() == list(range(17, 28))
    assert not any(w.merged for w in backend.wrappers)
    assert backend.prefill_disabled_verified is True

    # Frozen-host prefill (adapters off) then explicit decode activation.
    ids = tokenizer("Idle passthrough safety probe.", return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out = backend.prefill(
            model,
            input_ids=ids["input_ids"],
            attention_mask=ids["attention_mask"],
            use_cache=True,
        )
        decision = backend.activate("inverse_verifier", has_prefill_cache=True)
        backend.deactivate()
    drift = assert_idle_zero_drift([0.0, 0.5, -1.0])
    backend.disable_all()
    trace = TraceRecorder(schema="onb.trace.v2")
    trace.emit_span(
        "fork",
        turn_id="adapter-contract",
        data={
            "role": "inverse_verifier",
            "round": 0,
            "pheromone_delta": 0.0,
            "rollback": False,
        },
    )
    return {
        "model": MODEL,
        "registered_adapters": list(backend.registered),
        "layer_indices": backend.layer_indices(),
        "merged": any(bool(w.merged) for w in backend.wrappers),
        "prefill_disabled_verified": bool(backend.prefill_disabled_verified),
        "kv_cache_policy": decision.policy,
        "reuse_prefill": bool(decision.reuse_prefill),
        "prefill_logits_shape": list(out.logits.shape),
        "idle_drift_zero": drift["idle_drift_zero"],
        "fork_contract": validate_swarm_fork_contract(),
    }


@app.local_entrypoint()
def main() -> None:
    result = verify_published_artifacts.remote()
    print(result["stdout"])
    print(json.dumps({"artifact_verification_ok": result["returncode"] == 0}))
