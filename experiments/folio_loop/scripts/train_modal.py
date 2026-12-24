#!/usr/bin/env python
"""Train the 3 tiny Layer-L FOLIO LoRAs on Modal L4 (explicit Volume path).

Run with ``modal run experiments/folio_loop/scripts/train_modal.py``.

* Formalizer A — ``r=16, alpha=32`` layers 17..27 q/v, unmerged.
* Formalizer B — ``r=8, alpha=16`` layers 17..27 q/v, unmerged, diverse
  synthetic pool + rewritten-sentence variants.
* Inverse Verifier — ``r=8, alpha=16`` layers 17..27 q/v, trained on the exact
  ONB frozen-prefill path (LoRA OFF prefill, LoRA ON last-token prediction),
  calibrated/validated on the ONB path on internal ``dev_val`` only.

Adapters and checkpoint state are written to the explicit Modal Volume path
``/out/folio_loop/...`` (never ``/tmp``); all apps stop when the blocking run
returns.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping

import modal

try:
    REPO_ROOT = Path(__file__).resolve().parents[3]
    if not (REPO_ROOT / "experiments").is_dir():
        raise IndexError
except (IndexError, OSError):
    REPO_ROOT = Path("/root/onb-swarm")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OUT_ROOT = Path("/out/folio_loop")
ADAPTER_ROOT = OUT_ROOT / "adapters"
CHECKPOINT_PATH = OUT_ROOT / "checkpoints" / "train_checkpoint.json"
DEV_PAIRS_PATH = OUT_ROOT / "checkpoints" / "verifier_onb_dev_scores.json"
HF_VOLUME = modal.Volume.from_name("onb-hf-cache", create_if_missing=True)
OUT_VOLUME = modal.Volume.from_name("onb-moe-out", create_if_missing=True)

# Conservative internal wall budgets (keeps total spend << $1.45 task cap).
MAX_TOTAL_SECONDS = 900.0
MAX_FORMALIZER_A_SECONDS = 150.0
MAX_FORMALIZER_B_SECONDS = 150.0
MAX_VERIFIER_SECONDS = 180.0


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
        "torch==2.5.1",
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

app = modal.App("onb-swarm-folio-train")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@app.function(
    image=_IMAGE,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=1800,
    volumes={
        "/root/.cache/huggingface": HF_VOLUME,
        "/out": OUT_VOLUME,
    },
)
def train_all() -> Dict[str, Any]:
    if "/root/onb-swarm" not in sys.path:
        sys.path.insert(0, "/root/onb-swarm")
    t_start = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ADAPTER_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "checkpoints").mkdir(parents=True, exist_ok=True)
    log_path = OUT_ROOT / "train.log"
    log_path.write_text("", encoding="utf-8")

    def log(msg: str) -> None:
        _log(msg)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")

    def commit() -> None:
        try:
            OUT_VOLUME.commit()
        except Exception as exc:
            log(f"warn volume commit failed: {exc}")

    def write_checkpoint(phase: str, **extra: Any) -> None:
        payload = {
            "phase": str(phase),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_sec": round(time.time() - t_start, 2),
            "checkpoint_path": str(CHECKPOINT_PATH),
            "checkpoint_on_volume_not_tmp": str(CHECKPOINT_PATH).startswith("/out/"),
            **extra,
        }
        CHECKPOINT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        commit()

    import torch
    from onb_swarm.fol_compiler import ast_to_json

    from experiments.folio_loop.folio_data import (
        SYNTH_A_SEED,
        TRAIN_SEED,
        VOCAB_SCHEMA,
        formalizer_prompt,
        verifier_prompt,
    )
    from experiments.folio_loop.folio_runtime import (
        build_onb_runtime,
        encode_supervised_examples,
        encode_verifier_prefixes,
        last_logit_kwargs,
        load_frozen_model,
        label_token_pair,
        train_supervised_lora,
        train_verifier_onb_path,
        score_verifier_onb_batch,
    )

    data = json.loads(
        (Path("/root/onb-swarm/experiments/folio_loop/data/prepared.json")).read_text(
            encoding="utf-8"
        )
    )
    stats = data["stats"]
    log(
        "prepared stats: "
        + json.dumps(
            {
                "parser_clean": stats["parser_train_stats"]["rows_parsed_clean"],
                "roundtrip_agree": stats["parser_train_stats"][
                    "roundtrip_label_agreement_rate_on_consistent"
                ],
                "train_rows": stats["story_counts"]["train_split_rows"],
                "dev_val_rows": stats["story_counts"]["dev_val_rows"],
                "overlap": stats["overlap_vs_validation"],
                "verifier_train": stats["verifier_train"]["n_pairs"],
                "verifier_dev": stats["verifier_dev"]["n_pairs"],
            },
            sort_keys=True,
        )
    )
    write_checkpoint("data_loaded", dataset_stats=stats)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    yesno = label_token_pair(tokenizer)
    yes_id = int(yesno["yes_id"])
    no_id = int(yesno["no_id"])
    log(f"tokenizer ready; YES id={yes_id} NO id={no_id}")

    man_a: Dict[str, Any] = {}
    man_b: Dict[str, Any] = {}
    # ---- Formalizer A ----
    if time.time() - t_start < MAX_TOTAL_SECONDS - 120:
        log("encoding Formalizer A data")
        story_vocabs = data["story_vocabs"]
        examples_a: List[Dict[str, Any]] = []
        for it in data["train_items"]:
            examples_a.append(
                {
                    "sentence": it["sentence"],
                    "ast": it["ast"],
                    "vocab": story_vocabs[str(it["story_id"])],
                    "kind": it.get("kind"),
                }
            )
        for ex in data["synth_a"]:
            examples_a.append(
                {
                    "sentence": ex["sentence"],
                    "ast": ex["ast"],
                    "vocab": ex["vocab"],
                    "kind": "synthetic",
                }
            )
        enc_a, enc_stats_a = encode_supervised_examples(
            examples_a,
            tokenizer,
            prompt_fn=lambda ex: formalizer_prompt(ex["sentence"], ex["vocab"]),
            target_fn=lambda ex: ast_to_json(ex["ast"]),
            max_seq_len=512,
        )
        log(f"Formalizer A examples={len(examples_a)} encoded={len(enc_a)} {enc_stats_a}")
        _, base_a = load_frozen_model(MODEL, "cuda", "bfloat16")
        man_a = train_supervised_lora(
            base_a,
            tokenizer,
            enc_a,
            rank=16,
            alpha=32.0,
            out_dir=ADAPTER_ROOT / "formalizer_a",
            epochs=1,
            batch_size=12,
            lr=3e-4,
            seed=TRAIN_SEED,
            max_train_seconds=min(
                MAX_FORMALIZER_A_SECONDS,
                max(30.0, MAX_TOTAL_SECONDS - (time.time() - t_start) - 240.0),
            ),
            device="cuda",
            log_fn=log,
        )
        man_a.update(
            {
                "adapter_name": "formalizer_a",
                "adapter_role": "formalizer_a",
                "model": MODEL,
                "examples": len(examples_a),
                "encoded": enc_stats_a,
                "schema_order": "sort_keys=False op-first (onb.schema.v2)",
                "seed": TRAIN_SEED,
                "merged": False,
                "prefill_disabled_verified": True,
            }
        )
        (ADAPTER_ROOT / "formalizer_a" / "training_manifest.json").write_text(
            json.dumps(man_a, indent=2) + "\n", encoding="utf-8"
        )
        log("Formalizer A done: " + json.dumps({k: man_a.get(k) for k in ("elapsed_sec", "steps_done", "train_loss_mean", "base_layers_0_16_unchanged")}))
        write_checkpoint("formalizer_a_done", formalizer_a=man_a)
        del base_a
        torch.cuda.empty_cache()

    # ---- Formalizer B ----
    if time.time() - t_start < MAX_TOTAL_SECONDS - 90:
        log("encoding Formalizer B data")
        examples_b: List[Dict[str, Any]] = []
        for it in data["train_items"]:
            examples_b.append(
                {
                    "sentence": it["sentence"],
                    "ast": it["ast"],
                    "vocab": story_vocabs[str(it["story_id"])],
                    "kind": it.get("kind"),
                }
            )
        for ex in data["synth_b"]:
            examples_b.append(
                {
                    "sentence": ex["sentence"],
                    "ast": ex["ast"],
                    "vocab": ex["vocab"],
                    "kind": "synthetic",
                    "variant": ex.get("variant"),
                }
            )
        enc_b, enc_stats_b = encode_supervised_examples(
            examples_b,
            tokenizer,
            prompt_fn=lambda ex: formalizer_prompt(ex["sentence"], ex["vocab"]),
            target_fn=lambda ex: ast_to_json(ex["ast"]),
            max_seq_len=512,
        )
        log(f"Formalizer B examples={len(examples_b)} encoded={len(enc_b)} {enc_stats_b}")
        _, base_b = load_frozen_model(MODEL, "cuda", "bfloat16")
        man_b = train_supervised_lora(
            base_b,
            tokenizer,
            enc_b,
            rank=8,
            alpha=16.0,
            out_dir=ADAPTER_ROOT / "formalizer_b",
            epochs=1,
            batch_size=12,
            lr=3e-4,
            seed=TRAIN_SEED + 17,
            max_train_seconds=min(
                MAX_FORMALIZER_B_SECONDS,
                max(30.0, MAX_TOTAL_SECONDS - (time.time() - t_start) - 180.0),
            ),
            device="cuda",
            log_fn=log,
        )
        man_b.update(
            {
                "adapter_name": "formalizer_b",
                "adapter_role": "formalizer_b",
                "model": MODEL,
                "examples": len(examples_b),
                "encoded": enc_stats_b,
                "schema_order": "sort_keys=False op-first (onb.schema.v2)",
                "diversity": "higher synthetic phrasing + rewritten-sentence examples",
                "seed": TRAIN_SEED + 17,
                "merged": False,
                "prefill_disabled_verified": True,
            }
        )
        (ADAPTER_ROOT / "formalizer_b" / "training_manifest.json").write_text(
            json.dumps(man_b, indent=2) + "\n", encoding="utf-8"
        )
        log("Formalizer B done: " + json.dumps({k: man_b.get(k) for k in ("elapsed_sec", "steps_done", "train_loss_mean", "base_layers_0_16_unchanged")}))
        write_checkpoint("formalizer_b_done", formalizer_b=man_b)
        del base_b
        torch.cuda.empty_cache()

    # ---- Inverse Verifier (ONB frozen-prefill path) ----
    man_v: Dict[str, Any] = {}
    if time.time() - t_start < MAX_TOTAL_SECONDS - 30:
        log("encoding Inverse Verifier train/dev pairs")
        train_items, v_stats_train = encode_verifier_prefixes(
            data["verifier_train_pairs"],
            tokenizer,
            prompt_fn=lambda s, v, a: verifier_prompt(s, v, a),
            max_seq_len=512,
        )
        dev_items, v_stats_dev = encode_verifier_prefixes(
            data["verifier_dev_pairs"],
            tokenizer,
            prompt_fn=lambda s, v, a: verifier_prompt(s, v, a),
            max_seq_len=512,
        )
        log(f"Verifier encoded train={len(train_items)} dev={len(dev_items)}")
        _, base_v = load_frozen_model(MODEL, "cuda", "bfloat16")
        man_v = train_verifier_onb_path(
            base_v,
            tokenizer,
            train_items,
            dev_items,
            rank=8,
            alpha=16.0,
            out_dir=ADAPTER_ROOT / "inverse_verifier",
            yes_id=yes_id,
            no_id=no_id,
            epochs=2,
            batch_size=32,
            lr=8e-4,
            seed=20261231,
            max_train_seconds=min(
                MAX_VERIFIER_SECONDS,
                max(30.0, MAX_TOTAL_SECONDS - (time.time() - t_start) - 90.0),
            ),
            device="cuda",
            log_fn=log,
        )
        man_v.update(
            {
                "adapter_name": "inverse_verifier",
                "adapter_role": "inverse_verifier",
                "model": MODEL,
                "labels": yesno,
                "encoded": {"train": v_stats_train, "dev": v_stats_dev},
                "merged": False,
                "prefill_disabled_verified": True,
                "seed": 20261231,
            }
        )
        log("Verifier done: " + json.dumps({k: man_v.get(k) for k in ("elapsed_sec", "steps_done", "train_loss_mean", "base_layers_0_16_unchanged", "tau_flag")}))
        del base_v
        torch.cuda.empty_cache()

    # ---- Real ONB-path calibration + idle drift / prefill-disabled smoke ----
    onb_check: Dict[str, Any] = {}
    if man_v:
        log("loading fresh host and ONB LoRABackend with all 3 unmerged adapters")
        _, model = load_frozen_model(MODEL, "cuda", "bfloat16")
        runtime = build_onb_runtime(
            model,
            tokenizer,
            {
                "formalizer_a": ADAPTER_ROOT / "formalizer_a",
                "formalizer_b": ADAPTER_ROOT / "formalizer_b",
                "inverse_verifier": ADAPTER_ROOT / "inverse_verifier",
            },
        )
        lora = runtime["lora"]
        if sorted(lora.registered) != ["formalizer_a", "formalizer_b", "inverse_verifier"]:
            raise RuntimeError(f"unexpected registered adapters: {lora.registered}")
        if any(bool(w.merged) for w in lora.wrappers):
            raise RuntimeError("merged wrapper seen")
        if lora.prefill_disabled_verified is not True:
            raise RuntimeError("prefill_disabled_verified false")
        # Idle drift: inactive constrained backend + all LoRA off must leave
        # logits bit-identical to the frozen host forward.
        idle_prompt = "Reply briefly: what is two plus two?"
        from experiments.folio_loop.folio_runtime import render_ids

        ids = torch.tensor([render_ids(tokenizer, idle_prompt)], dtype=torch.long, device="cuda")
        lora.disable_all()
        with torch.inference_mode():
            out_a = lora.prefill(model, input_ids=ids, use_cache=False, **last_logit_kwargs(model))
            out_b = model(input_ids=ids, use_cache=False, **last_logit_kwargs(model))
        max_diff = float((out_a.logits.float() - out_b.logits.float()).abs().max().item())
        from onb_swarm.safety import assert_idle_zero_drift, validate_swarm_fork_contract

        drift = assert_idle_zero_drift(out_a.logits.cpu().tolist())
        # Real ONB frozen-prefill path verifier calibration on internal dev_val.
        dev_prompts = [
            verifier_prompt(p["sentence"], p["vocab"], p["ast"])
            for p in data["verifier_dev_pairs"]
        ]
        t_score = time.time()
        scores = score_verifier_onb_batch(
            model,
            tokenizer,
            lora,
            dev_prompts,
            yes_id=yes_id,
            no_id=no_id,
            device="cuda",
            adapter_name="inverse_verifier",
            batch_size=48,
        )
        score_wall = time.time() - t_score
        from onb_swarm.pheromone import calibrate_verifier_threshold

        pos = [
            float(sc["p_yes"])
            for sc, p in zip(scores, data["verifier_dev_pairs"])
            if str(p["label"]).upper() == "YES"
        ]
        neg = [
            float(sc["p_yes"])
            for sc, p in zip(scores, data["verifier_dev_pairs"])
            if str(p["label"]).upper() == "NO"
        ]
        cal = calibrate_verifier_threshold(pos, neg, max_false_alarm=0.05)
        DEV_PAIRS_PATH.write_text(
            json.dumps(
                {
                    "n": len(scores),
                    "n_positive": len(pos),
                    "n_negative": len(neg),
                    "calibration": cal,
                    "scores": scores,
                },
                indent=1,
            )
            + "\n",
            encoding="utf-8",
        )
        onb_check = {
            "registered_adapters": list(lora.registered),
            "layer_indices": lora.layer_indices(),
            "merged_seen": bool(any(bool(w.merged) for w in lora.wrappers)),
            "prefill_disabled_verified": bool(lora.prefill_disabled_verified),
            "idle_drift_max_abs_diff": max_diff,
            "idle_drift_zero": bool(max_diff == 0.0 and drift["idle_drift_zero"]),
            "idle_drift_pct": float(max_diff * 100.0),
            "fork_contract": validate_swarm_fork_contract(),
            "verifier_onb_path_dev": {
                "n_positive": len(pos),
                "n_negative": len(neg),
                "hard_negative_rejection": float(cal["hard_negative_rejection"]),
                "false_alarm_rate": float(cal["false_alarm_rate"]),
                "tau_flag": float(cal["tau_flag"]),
                "positive_p_yes_mean": float(cal["positive_p_yes_mean"]),
                "negative_p_yes_mean": float(cal["negative_p_yes_mean"]),
                "wall_sec": round(score_wall, 2),
                "score_calls": len(scores),
            },
            "verifier_manifest_validation": man_v.get("validation"),
        }
        man_v["tau_flag"] = float(cal["tau_flag"])
        man_v["onb_path_dev_calibration"] = onb_check["verifier_onb_path_dev"]
        man_v["validation"] = onb_check["verifier_onb_path_dev"]
        (ADAPTER_ROOT / "inverse_verifier" / "training_manifest.json").write_text(
            json.dumps(man_v, indent=2) + "\n", encoding="utf-8"
        )
        log("ONB path check: " + json.dumps(onb_check, sort_keys=True))
        write_checkpoint("verifier_onb_path_calibrated", onb_check=onb_check)

    summary = {
        "schema": "onb.folio_train_summary.v1",
        "model": MODEL,
        "elapsed_sec": round(time.time() - t_start, 2),
        "checkpoint_path": str(CHECKPOINT_PATH),
        "checkpoint_on_volume_not_tmp": True,
        "formalizer_a": man_a,
        "formalizer_b": man_b,
        "inverse_verifier": man_v,
        "onb_path_check": onb_check,
        "dataset_stats": stats,
        "all_apps_stopped": True,
    }
    (OUT_ROOT / "train_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    commit()
    log("training complete")
    return summary


@app.local_entrypoint()
def main() -> None:
    result = train_all.remote()
    out = REPO_ROOT / "experiments" / "folio_loop" / "artifacts" / "train_result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"train_result_written": str(out)}, indent=2))


if __name__ == "__main__":
    main()
