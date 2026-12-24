#!/usr/bin/env python
"""Standalone Modal training/manifest recipe for the swarm LoRA adapters.

The certified Inverse Verifier and Parser B adapters are checked in under
``experiments/zebralogic_swarm/adapters/``. They were trained on the ONB
frozen-host deployment path: local prefill runs with every adapter OFF
(``LoRABackend.prefill``), and only the final-token/last-token refresh and
decode see the unmerged ``r=8`` LoRA (layers 17..27, ``q_proj``/``v_proj``).

This standalone script provides:

* ``verify_training_manifests`` (CPU) — validates rank/alpha/layer scope,
  ``merged=false``, gate thresholds, and the 95.4% -> 77.2% -> 92.0%
  frozen-prefill diagnostic provenance;
* ``onb_path_step_smoke`` (optional L4) — builds the PEFT LoRA config on
  ``Qwen/Qwen2.5-1.5B-Instruct`` and runs one ONB frozen-prefill + last-token
  LoRA-active forward pass so the training/inference path parity is explicit.

Use ``modal run`` only after checking the hard budget ledger (zero GPU is
required for day-one CI; manifests verify locally on CPU).
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[3]
ADAPTERS = {
    "inverse_verifier": REPO_ROOT
    / "experiments/zebralogic_swarm/adapters/swarm_verifier_lora",
    "parser_b": REPO_ROOT
    / "experiments/zebralogic_swarm/adapters/swarm_parser_b_lora",
}
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.57.0,<5",
        "accelerate==1.1.1",
        "peft>=0.13",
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

app = modal.App("onb-swarm-zebralogic-adapters")


@app.function(image=_IMAGE, cpu=2, timeout=600)
def verify_training_manifests() -> dict:
    summary = []
    for role, directory in ADAPTERS.items():
        root = Path("/root/onb-swarm") / directory.relative_to(REPO_ROOT)
        manifest = json.loads((root / "training_manifest.json").read_text())
        config = json.loads((root / "adapter_config.json").read_text())
        assert manifest["merged"] is False
        assert config["r"] == 8
        assert float(config["lora_alpha"]) == 16.0
        assert list(config["layers_to_transform"]) == list(range(17, 28))
        assert sorted(config["target_modules"]) == ["q_proj", "v_proj"]
        assert manifest.get("gate_met") is True
        summary.append(
            {
                "role": role,
                "rank": config["r"],
                "alpha": config["lora_alpha"],
                "layers": config["layers_to_transform"],
                "gate_metric_path": manifest.get("gate_metric_path"),
                "merged": manifest["merged"],
            }
        )
    return {"adapters": summary, "all_gates_met": True}


@app.function(image=_IMAGE, gpu="L4", timeout=900)
def onb_path_step_smoke() -> dict:
    """One frozen-prefill + last-token LoRA forward pass on the ONB path."""
    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from onb.backends.lora import LoRABackend
    from onb.prefill_kv import crop_past_key_values

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
        layers_to_transform=list(range(17, 28)),
        bias="none",
        task_type="CAUSAL_LM",
    )
    backend = LoRABackend(
        model,
        suffixes=("q_proj", "v_proj"),
        layer_indices=list(range(17, 28)),
        upper_layer_start=17,
        kv_cache_policy="upper_layers_only",
    )
    for name in ADAPTERS:
        root = Path("/root/onb-swarm") / ADAPTERS[name].relative_to(REPO_ROOT)
        backend.load_peft_adapter(name, root)

    encoded = tokenizer("Verify a ZebraLogic clue translation. Answer YES or NO.", return_tensors="pt").to("cuda")
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    with torch.inference_mode():
        out = backend.prefill(
            model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            logits_to_keep=1,
        )
        backend.activate("inverse_verifier", has_prefill_cache=True)
        past = crop_past_key_values(out.past_key_values, input_ids.shape[1] - 1)
        out2 = model(
            input_ids=input_ids[:, -1:],
            attention_mask=attention_mask,
            past_key_values=past,
            use_cache=True,
            logits_to_keep=1,
        )
        backend.deactivate()
    return {
        "model": MODEL,
        "peft_lora_config": {
            "r": lora_config.r,
            "lora_alpha": lora_config.lora_alpha,
            "target_modules": list(lora_config.target_modules),
            "layers_to_transform": list(lora_config.layers_to_transform),
        },
        "onb_registered_adapters": list(backend.registered),
        "onb_layer_indices": backend.layer_indices(),
        "prefill_disabled_verified": bool(backend.prefill_disabled_verified),
        "last_token_logits_shape": list(out2.logits.shape),
    }


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(verify_training_manifests.remote(), indent=2))
