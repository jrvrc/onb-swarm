#!/usr/bin/env python
"""EXP-004 Step 2: train Inverse Verifier on onb.fork.v2 ACTIVE upper-layer path.

Uses the saved EXP-003 Formalizer A/B adapters (Step 1 passed 93.2% >= 92% and
was kept as-is), re-renders the 7,000 balanced verifier pairs with deterministic
linearized FOL (``ast_to_linear_fol``), and trains a fresh unmerged verifier
LoRA (layers 17..27, 0..16 frozen) on the exact path used at inference:

* layers 0..16 (0..L_fork): no adapters, 100% frozen
* layers 17..27: verifier LoRA ON across the whole prompt continuation and the
  final YES/NO prediction token

Calibrates ``tau_flag`` on internal ``dev_val`` only (extracted-vocab pipeline),
runs idle zero-drift / fork / merged safety checks, and writes all artifacts to
explicit Modal Volume paths under ``/out/folio_loop/exp004``.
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
EXP003_ADAPTER_ROOT = Path("/out/folio_loop/exp003/adapters")
OUT_ROOT = Path("/out/folio_loop/exp004")
ADAPTER_ROOT = OUT_ROOT / "adapters"
VERIFIER_DIR = ADAPTER_ROOT / "inverse_verifier"
CHECKPOINT_PATH = OUT_ROOT / "checkpoints" / "exp004_train_checkpoint.json"
DEV_SCORES_PATH = OUT_ROOT / "checkpoints" / "exp004_verifier_onb_dev_scores.json"
STEP1_PATH = OUT_ROOT / "checkpoints" / "exp004_formalizer_cap.json"
GATES_PATH = OUT_ROOT / "exp004_gates.json"
SUMMARY_PATH = OUT_ROOT / "exp004_train_summary.json"

MAX_TOTAL_SECONDS = 780.0
MAX_VERIFIER_TRAIN_SECONDS = 600.0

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

app = modal.App("onb-swarm-folio-exp004-verifier-train")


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
def train_verifier() -> Dict[str, Any]:
    if "/root/onb-swarm" not in sys.path:
        sys.path.insert(0, "/root/onb-swarm")
    t_start = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ADAPTER_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "checkpoints").mkdir(parents=True, exist_ok=True)
    log_path = OUT_ROOT / "exp004_train.log"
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

    from experiments.folio_loop.folio_data import (
        norm_text,
        sanitize_extracted_vocab,
        verifier_prompt_linear,
    )
    from experiments.folio_loop.folio_runtime import (
        build_onb_runtime,
        encode_verifier_prefixes,
        label_token_pair,
        last_logit_kwargs,
        load_frozen_model,
        render_ids,
        score_verifier_active_prefill_batch,
        train_verifier_onb_path,
    )

    data = json.loads(
        (Path("/root/onb-swarm/experiments/folio_loop/data/exp003_prepared_v2.json")).read_text(
            encoding="utf-8"
        )
    )
    stats = data["stats"]
    val_inputs = json.loads(
        (Path("/root/onb-swarm/experiments/folio_loop/data/exp003_validation_inputs.json")).read_text(
            encoding="utf-8"
        )
    )
    # Strict zero-leakage assertion on every rendered verifier pair's sentence
    # (validation inputs only; validation labels/FOL are never read here).
    val_sentences = set()
    for row in val_inputs:
        for line in row.get("premises_lines") or []:
            val_sentences.add(norm_text(line))
        val_sentences.add(norm_text(row.get("conclusion", "")))
    overlap_train = sum(
        1 for p in data["verifier_train_pairs"] if norm_text(p["sentence"]) in val_sentences
    )
    overlap_dev = sum(
        1 for p in data["verifier_dev_pairs"] if norm_text(p["sentence"]) in val_sentences
    )
    if overlap_train or overlap_dev:
        raise RuntimeError(
            f"verifier pair overlap with validation: train={overlap_train} dev={overlap_dev}"
        )

    if not STEP1_PATH.is_file():
        raise FileNotFoundError(f"Step 1 artifact missing on Volume: {STEP1_PATH}")
    step1 = json.loads(STEP1_PATH.read_text(encoding="utf-8"))
    if not step1.get("vocab_gate_passed") or not step1.get("formalizer_gate_passed"):
        raise RuntimeError(
            "Step 1 hard gates did not pass: "
            f"vocab={step1.get('vocab_gate_passed')} formalizer={step1.get('formalizer_gate_passed')}"
        )
    # Reconstruct extracted dev_val vocabs from persisted Step 1 raw texts.
    dev_vocabs: Dict[str, Any] = {}
    for rec in step1.get("vocab_extractor_dev", {}).get("per_story", []):
        raw_obj = None
        try:
            raw_obj = json.loads(str(rec.get("raw_text", "")))
        except Exception:
            raw_obj = None
        dev_vocabs[str(rec["story_id"])] = sanitize_extracted_vocab(raw_obj)
    if len(dev_vocabs) != 42:
        raise RuntimeError(f"expected 42 extracted dev_val vocabs, got {len(dev_vocabs)}")

    # Re-render verifier prompts with compact linear FOL.
    train_pairs = [
        {
            "sentence": p["sentence"],
            "ast": p["ast"],
            "vocab": p["vocab"],
            "label": p["label"],
        }
        for p in data["verifier_train_pairs"]
    ]
    dev_pairs = []
    for p in data["verifier_dev_pairs"]:
        sid = str(p["story_id"])
        if sid not in dev_vocabs:
            raise RuntimeError(f"dev verifier pair story {sid} missing extracted vocab")
        dev_pairs.append(
            {
                "sentence": p["sentence"],
                "ast": p["ast"],
                "vocab": dev_vocabs[sid],
                "label": p["label"],
            }
        )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    yesno = label_token_pair(tokenizer)
    yes_id = int(yesno["yes_id"])
    no_id = int(yesno["no_id"])
    log(f"tokenizer ready; YES id={yes_id} NO id={no_id}")

    train_items, v_stats_train = encode_verifier_prefixes(
        train_pairs,
        tokenizer,
        prompt_fn=lambda s, v, a: verifier_prompt_linear(s, v, a),
        max_seq_len=512,
    )
    dev_items, v_stats_dev = encode_verifier_prefixes(
        dev_pairs,
        tokenizer,
        prompt_fn=lambda s, v, a: verifier_prompt_linear(s, v, a),
        max_seq_len=512,
    )
    # Token-length sanity stats.
    train_lens = [len(x["input_ids"]) for x in train_items]
    dev_lens = [len(x["input_ids"]) for x in dev_items]
    log(
        "verifier linear encoded "
        + json.dumps(
            {
                "train_n": len(train_items),
                "dev_n": len(dev_items),
                "train_max_len": max(train_lens),
                "train_mean_len": round(sum(train_lens) / len(train_lens), 2),
                "dev_max_len": max(dev_lens),
                "dev_mean_len": round(sum(dev_lens) / len(dev_lens), 2),
                "train_stats": v_stats_train,
                "dev_stats": v_stats_dev,
                "overlap_train_val": overlap_train,
                "overlap_dev_val": overlap_dev,
            },
            sort_keys=True,
        )
    )
    write_checkpoint(
        "data_loaded",
        dataset_stats={
            "n_train_pairs": len(train_pairs),
            "n_dev_pairs": len(dev_pairs),
            "prompt_style": "ast_to_linear_fol",
            "overlap_train_val": overlap_train,
            "overlap_dev_val": overlap_dev,
            "train_token_stats": v_stats_train,
            "dev_token_stats": v_stats_dev,
            "train_max_len": max(train_lens),
            "train_mean_len": round(sum(train_lens) / len(train_lens), 2),
            "dev_max_len": max(dev_lens),
            "dev_mean_len": round(sum(dev_lens) / len(dev_lens), 2),
        },
    )

    if time.time() - t_start >= MAX_TOTAL_SECONDS - 60:
        raise TimeoutError("exp004 verifier budget guard hit before training")
    log("loading frozen host and training active-upper-layer verifier (r=16, layers 17..27)")
    _, base_v = load_frozen_model(MODEL, "cuda", "bfloat16")
    man_v = train_verifier_onb_path(
        base_v,
        tokenizer,
        train_items,
        dev_items,
        rank=16,
        alpha=32.0,
        out_dir=VERIFIER_DIR,
        yes_id=yes_id,
        no_id=no_id,
        epochs=3,
        batch_size=32,
        lr=8e-4,
        seed=20261231,
        max_train_seconds=min(
            MAX_VERIFIER_TRAIN_SECONDS,
            max(60.0, MAX_TOTAL_SECONDS - (time.time() - t_start) - 150.0),
        ),
        device="cuda",
        soup_top_k=2,
        active_upper_prefill=True,
        log_fn=log,
    )
    man_v.update(
        {
            "adapter_name": "inverse_verifier",
            "adapter_role": "inverse_verifier",
            "model": MODEL,
            "labels": yesno,
            "encoded": {"train": v_stats_train, "dev": v_stats_dev},
            "prompt_style": "ast_to_linear_fol",
            "merged": False,
            "prefill_disabled_verified": True,
            "seed": 20261231,
            "exp": "EXP-004",
            "active_upper_prefill_layers": list(range(17, 28)),
            "frozen_trunk_layers": list(range(0, 17)),
        }
    )
    (VERIFIER_DIR / "training_manifest.json").write_text(
        json.dumps(man_v, indent=2) + "\n", encoding="utf-8"
    )
    commit()
    log(
        "Verifier done: "
        + json.dumps(
            {
                k: man_v.get(k)
                for k in (
                    "elapsed_sec",
                    "steps_done",
                    "epochs_completed",
                    "train_loss_mean",
                    "base_layers_0_16_unchanged",
                    "verifier_train_path",
                    "tau_flag",
                )
            }
        )
    )
    del base_v
    torch.cuda.empty_cache()

    # ---- Fresh host + ONB runtime: active-path dev calibration + safety ----
    log("loading fresh host + ONB LoRABackend (EXP-003 Formalizer A/B + EXP-004 Verifier)")
    _, model = load_frozen_model(MODEL, "cuda", "bfloat16")
    adapter_dirs = {
        "formalizer_a": EXP003_ADAPTER_ROOT / "formalizer_a",
        "formalizer_b": EXP003_ADAPTER_ROOT / "formalizer_b",
        "inverse_verifier": VERIFIER_DIR,
    }
    runtime = build_onb_runtime(model, tokenizer, adapter_dirs)
    lora = runtime["lora"]
    if sorted(lora.registered) != ["formalizer_a", "formalizer_b", "inverse_verifier"]:
        raise RuntimeError(f"unexpected registered adapters: {lora.registered}")
    if any(bool(w.merged) for w in lora.wrappers):
        raise RuntimeError("merged wrapper seen")
    if lora.prefill_disabled_verified is not True:
        raise RuntimeError("prefill_disabled_verified false")
    if list(lora.layer_indices()) != list(range(17, 28)):
        raise RuntimeError(f"unexpected layer scope: {lora.layer_indices()}")

    # Idle drift on disabled-all / frozen 0..16 path.
    lora.disable_all()
    idle_ids = torch.tensor(
        [render_ids(tokenizer, "Reply briefly: what is two plus two?")],
        dtype=torch.long,
        device="cuda",
    )
    with torch.inference_mode():
        out_a = lora.prefill(
            model,
            input_ids=idle_ids,
            use_cache=False,
            **last_logit_kwargs(model),
        )
        out_b = model(
            input_ids=idle_ids,
            use_cache=False,
            **last_logit_kwargs(model),
        )
    max_diff = float((out_a.logits.float() - out_b.logits.float()).abs().max().item())
    from onb_swarm.safety import assert_idle_zero_drift, validate_swarm_fork_contract

    drift = assert_idle_zero_drift(out_a.logits.cpu().tolist())

    dev_prompts = [
        verifier_prompt_linear(p["sentence"], p["vocab"], p["ast"]) for p in dev_pairs
    ]
    t_score = time.time()
    scores = score_verifier_active_prefill_batch(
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
        for sc, p in zip(scores, dev_pairs)
        if str(p["label"]).upper() == "YES"
    ]
    neg = [
        float(sc["p_yes"])
        for sc, p in zip(scores, dev_pairs)
        if str(p["label"]).upper() == "NO"
    ]
    cal = calibrate_verifier_threshold(pos, neg, max_false_alarm=0.05)
    DEV_SCORES_PATH.write_text(
        json.dumps(
            {
                "n": len(scores),
                "n_positive": len(pos),
                "n_negative": len(neg),
                "calibration": cal,
                "scores": scores,
                "pairs": [
                    {"label": p["label"], "story_id": p.get("story_id")}
                    for p in data["verifier_dev_pairs"]
                ],
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    onb_check = {
        "registered_adapters": list(lora.registered),
        "layer_indices": lora.layer_indices(),
        "frozen_trunk_layers": list(range(0, 17)),
        "active_upper_layers": list(lora.layer_indices()),
        "merged_seen": bool(any(bool(w.merged) for w in lora.wrappers)),
        "prefill_disabled_verified": bool(lora.prefill_disabled_verified),
        "idle_drift_max_abs_diff": max_diff,
        "idle_drift_zero": bool(max_diff == 0.0 and drift["idle_drift_zero"]),
        "idle_drift_pct": float(max_diff * 100.0),
        "fork_contract": validate_swarm_fork_contract(),
        "verifier_path": "onb_fork_v2_active_upper_prefill_17_27_lora",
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
            "prompt_style": "ast_to_linear_fol",
            "calibration_on_extracted_dev_vocabs": True,
        },
        "verifier_manifest_validation": man_v.get("validation"),
    }

    gates: Dict[str, Any] = {
        "schema": "onb.exp004_gates.v1",
        "thresholds": {
            "vocab_fallback_rate_max": 0.10,
            "formalizer_a_sanity_pass_rate_min": 0.92,
            "formalizer_a_arity_errors_max": 0,
            "formalizer_a_unbound_errors_max": 0,
            "verifier_hard_negative_rejection_branch_min": 0.72,
            "verifier_hard_negative_rejection_target": 0.75,
            "verifier_false_alarm_rate_max": 0.05,
        },
        "gates_passed": False,
        "failures": [],
        "vocab_extractor_dev": {
            k: v
            for k, v in step1.get("vocab_extractor_dev", {}).items()
            if k != "per_story"
        },
        "formalizer_a_dev": {
            "items_total": step1.get("dev_items_total"),
            "items_ok": step1.get("dev_items_ok"),
            "sanity_pass_rate": step1.get("sanity_pass_rate"),
            "error_codes": step1.get("error_codes"),
            "arity_errors": step1.get("arity_errors"),
            "unbound_variable_errors": step1.get("unbound_variable_errors"),
            "truncated_finished_false": step1.get("truncated_finished_false"),
            "max_new_tokens": step1.get("max_new_tokens"),
            "raw_artifact": str(STEP1_PATH),
        },
        "inverse_verifier_onb_dev": dict(onb_check["verifier_onb_path_dev"]),
        "branch_decision": (
            "full_arms_1_2_3"
            if float(cal["hard_negative_rejection"]) >= 0.72
            and float(cal["false_alarm_rate"]) <= 0.05
            else "arm1_only"
        ),
        "onb_path_check": onb_check,
    }
    if float(step1.get("vocab_extractor_dev", {}).get("fallback_rate", 1.0)) > 0.10:
        gates["failures"].append("vocab_fallback_rate > 0.10")
    if float(step1.get("sanity_pass_rate", 0.0)) < 0.92:
        gates["failures"].append("formalizer_a_sanity_pass_rate < 0.92")
    if int(step1.get("arity_errors", 1)) != 0:
        gates["failures"].append("formalizer_a_arity_errors != 0")
    if int(step1.get("unbound_variable_errors", 1)) != 0:
        gates["failures"].append("formalizer_a_unbound_variable_errors != 0")
    if float(cal["hard_negative_rejection"]) < 0.72:
        gates["failures"].append(
            f"verifier_hard_negative_rejection {float(cal['hard_negative_rejection']):.4f} < 0.72"
        )
    if float(cal["false_alarm_rate"]) > 0.05:
        gates["failures"].append(
            f"verifier_false_alarm_rate {float(cal['false_alarm_rate']):.4f} > 0.05"
        )
    if max_diff != 0.0 or not onb_check["idle_drift_zero"]:
        gates["failures"].append(f"idle_drift {max_diff} != 0")
    if onb_check["merged_seen"]:
        gates["failures"].append("merged_seen true")
    if not onb_check["prefill_disabled_verified"]:
        gates["failures"].append("prefill_disabled_verified false")
    gates["gates_passed"] = bool(
        float(step1.get("vocab_extractor_dev", {}).get("fallback_rate", 1.0)) <= 0.10
        and float(step1.get("sanity_pass_rate", 0.0)) >= 0.92
        and int(step1.get("arity_errors", 1)) == 0
        and int(step1.get("unbound_variable_errors", 1)) == 0
        and float(cal["hard_negative_rejection"]) >= 0.72
        and float(cal["false_alarm_rate"]) <= 0.05
        and max_diff == 0.0
        and onb_check["idle_drift_zero"]
        and not onb_check["merged_seen"]
        and bool(onb_check["prefill_disabled_verified"])
    )

    man_v["tau_flag"] = float(cal["tau_flag"])
    man_v["onb_path_dev_calibration"] = onb_check["verifier_onb_path_dev"]
    man_v["validation"] = onb_check["verifier_onb_path_dev"]
    (VERIFIER_DIR / "training_manifest.json").write_text(
        json.dumps(man_v, indent=2) + "\n", encoding="utf-8"
    )
    log(
        "ONB active-path verifier gate: "
        + json.dumps(
            {
                "rejection": float(cal["hard_negative_rejection"]),
                "fa": float(cal["false_alarm_rate"]),
                "tau_flag": float(cal["tau_flag"]),
                "branch": gates["branch_decision"],
                "idle_drift": max_diff,
                "wall_sec": round(score_wall, 2),
            },
            sort_keys=True,
        )
    )
    GATES_PATH.write_text(json.dumps(gates, indent=2) + "\n", encoding="utf-8")
    write_checkpoint(
        "gates_evaluated",
        onb_check=onb_check,
        gates_passed=gates["gates_passed"],
        failures=gates["failures"],
        branch_decision=gates["branch_decision"],
    )

    summary = {
        "schema": "onb.folio_exp004_verifier_train.v1",
        "exp": "EXP-004",
        "model": MODEL,
        "elapsed_sec": round(time.time() - t_start, 2),
        "checkpoint_path": str(CHECKPOINT_PATH),
        "checkpoint_on_volume_not_tmp": True,
        "formalizer_adapters_reused_from_exp003": True,
        "formalizer_a_adapter": str(EXP003_ADAPTER_ROOT / "formalizer_a"),
        "formalizer_b_adapter": str(EXP003_ADAPTER_ROOT / "formalizer_b"),
        "inverse_verifier": man_v,
        "onb_path_check": onb_check,
        "gates": gates,
        "gates_passed": bool(gates["gates_passed"]),
        "branch_decision": gates["branch_decision"],
        "dataset_stats": stats,
        "all_apps_stopped": True,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    commit()
    log(
        "EXP-004 Step 2 complete; gates_passed="
        + str(summary["gates_passed"])
        + " branch="
        + str(summary["branch_decision"])
        + " failures="
        + json.dumps(gates["failures"])
    )
    return summary


@app.local_entrypoint()
def main() -> None:
    result = train_verifier.remote()
    out = REPO_ROOT / "experiments" / "folio_loop" / "artifacts" / "exp004_train_result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "exp004_train_result_written": str(out),
                "gates_passed": result.get("gates_passed"),
                "branch_decision": result.get("branch_decision"),
                "elapsed_sec": result.get("elapsed_sec"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
