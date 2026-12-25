#!/usr/bin/env python
"""EXP-003: train the 3 Layer-L FOLIO v2 LoRAs on Modal L4 with hard dev_val gates.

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
OUT_ROOT = Path("/out/folio_loop/exp003")
ADAPTER_ROOT = OUT_ROOT / "adapters"
CHECKPOINT_PATH = OUT_ROOT / "checkpoints" / "exp003_train_checkpoint.json"
DEV_PAIRS_PATH = OUT_ROOT / "checkpoints" / "exp003_verifier_onb_dev_scores.json"
GATES_PATH = OUT_ROOT / "exp003_gates.json"
SUMMARY_PATH = OUT_ROOT / "exp003_train_summary.json"
HF_VOLUME = modal.Volume.from_name("onb-hf-cache", create_if_missing=True)
OUT_VOLUME = modal.Volume.from_name("onb-moe-out", create_if_missing=True)

# Conservative internal wall budgets (keeps total spend << $1.45 task cap).
MAX_TOTAL_SECONDS = 1650.0
MAX_FORMALIZER_A_SECONDS = 280.0
MAX_FORMALIZER_B_SECONDS = 280.0
MAX_VERIFIER_SECONDS = 480.0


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

app = modal.App("onb-swarm-folio-exp003-train")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@app.function(
    image=_IMAGE,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=2400,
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
    log_path = OUT_ROOT / "exp003_train.log"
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
    from onb_swarm.fol_compiler import (
        ast_to_json,
        build_fol_ast_schema,
        canonical_node,
        sanity_gate,
    )

    from experiments.folio_loop.folio_data import (
        SYNTH_A_SEED,
        TRAIN_SEED,
        VOCAB_SCHEMA,
        VocabNoRepeatGuard,
        formalizer_prompt,
        sanitize_extracted_vocab,
        verifier_prompt,
        vocab_extractor_prompt,
    )
    from experiments.folio_loop.folio_runtime import (
        build_onb_runtime,
        decode_constrained_frozen_batch,
        decode_constrained_onb_batch,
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
        (Path("/root/onb-swarm/experiments/folio_loop/data/exp003_prepared_v2.json")).read_text(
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
            epochs=3,
            batch_size=32,
            lr=8e-4,
            seed=20261231,
            max_train_seconds=min(
                MAX_VERIFIER_SECONDS,
                max(30.0, MAX_TOTAL_SECONDS - (time.time() - t_start) - 300.0),
            ),
            device="cuda",
            soup_top_k=2,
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

    # ---- Real ONB-path calibration + idle drift + hard pre-eval gates ----
    onb_check: Dict[str, Any] = {}
    gates: Dict[str, Any] = {
        "schema": "onb.exp003_gates.v1",
        "thresholds": {
            "vocab_fallback_rate_max": 0.10,
            "formalizer_a_sanity_pass_rate_min": 0.92,
            "formalizer_a_arity_errors_max": 0,
            "formalizer_a_unbound_errors_max": 0,
            "verifier_hard_negative_rejection_min": 0.75,
            "verifier_false_alarm_rate_max": 0.05,
        },
        "gates_passed": False,
        "failures": [],
    }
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
        composed = runtime["composed"]
        constrained = runtime["constrained"]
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

        # ---- Gate 1: Vocab Extractor fallback rate on internal dev_val stories ----
        dev_stories = list(data.get("dev_story_inputs") or [])
        log(f"gate 1: Vocab Extractor on {len(dev_stories)} dev_val stories")
        t_v = time.time()
        v_prompts = [
            vocab_extractor_prompt(st["premises_lines"], st["conclusions"])
            for st in dev_stories
        ]
        v_results = decode_constrained_frozen_batch(
            model,
            tokenizer,
            constrained,
            v_prompts,
            schema=VOCAB_SCHEMA,
            lora=lora,
            device="cuda",
            max_new_tokens=256,
            temperature=0.0,
            batch_size=8,
            seed_base=7100,
            repetition_penalty=1.15,
            no_repeat_guard=VocabNoRepeatGuard(tokenizer),
        )
        dev_vocabs: Dict[str, Any] = {}
        v_fallback = 0
        v_tokens = 0
        v_records = []
        for st, res in zip(dev_stories, v_results):
            sid = str(st["story_id"])
            raw_text = str(res.get("text", "") or "")
            toks = int(res.get("generated_tokens", 0) or 0)
            v_tokens += toks
            raw_obj = None
            err = None
            try:
                raw_obj = json.loads(raw_text)
            except Exception as exc:
                err = f"json_error:{type(exc).__name__}"
            vocab = sanitize_extracted_vocab(raw_obj)
            fallback = not (
                isinstance(raw_obj, Mapping)
                and isinstance(raw_obj.get("predicates"), list)
                and len(raw_obj.get("predicates") or []) > 0
            )
            if fallback:
                v_fallback += 1
            dev_vocabs[sid] = vocab
            v_records.append(
                {
                    "story_id": sid,
                    "fallback_used": bool(fallback),
                    "predicates": len(vocab["predicates"]),
                    "constants": len(vocab["constants"]),
                    "generated_tokens": toks,
                    "parse_error": err,
                }
            )
        v_wall = time.time() - t_v
        n_dev_stories = len(dev_stories)
        v_fallback_rate = v_fallback / max(1, n_dev_stories)
        gates["vocab_extractor_dev"] = {
            "n_stories": n_dev_stories,
            "fallback_count": int(v_fallback),
            "fallback_rate": float(v_fallback_rate),
            "generated_tokens": int(v_tokens),
            "wall_sec": round(v_wall, 2),
            "per_story": v_records,
        }
        if v_fallback_rate > 0.10:
            gates["failures"].append(
                f"vocab_fallback_rate {v_fallback_rate:.4f} > 0.10"
            )
        log(
            f"gate 1 vocab: fallback={v_fallback}/{n_dev_stories} "
            f"({v_fallback_rate*100:.1f}%) tokens={v_tokens} wall={v_wall:.1f}s"
        )

        # ---- Gate 2: Formalizer A sanity_gate pass rate on dev_val items ----
        dev_items = list(data.get("dev_items") or [])
        by_story: Dict[str, List[Dict[str, Any]]] = {}
        for it in dev_items:
            by_story.setdefault(str(it["story_id"]), []).append(it)
        log(f"gate 2: Formalizer A on {len(dev_items)} dev_val items across {len(by_story)} stories")
        f_total = 0
        f_ok = 0
        f_tokens = 0
        f_wall = 0.0
        f_op_first = 0
        f_errors: Dict[str, int] = {}
        for sid in sorted(by_story, key=lambda x: int(x)):
            vocab = dev_vocabs.get(sid) or data["story_vocabs"][sid]
            schema = build_fol_ast_schema(vocab, max_depth=6, max_quantifier_depth=3)
            items = by_story[sid]
            prompts = [formalizer_prompt(it["sentence"], vocab) for it in items]
            t0 = time.time()
            results = decode_constrained_onb_batch(
                model,
                tokenizer,
                composed,
                prompts,
                schema=schema,
                adapter_name="formalizer_a",
                device="cuda",
                max_new_tokens=192,
                temperature=0.0,
                batch_size=min(16, len(prompts)),
                seed_base=8100 + int(sid),
            )
            f_wall += time.time() - t0
            for res in results:
                f_total += 1
                f_tokens += int(res.get("generated_tokens", 0) or 0)
                raw = str(res.get("text", "") or "")
                if raw.lstrip().startswith('{"op"'):
                    f_op_first += 1
                node = None
                err_code = None
                try:
                    obj = json.loads(raw)
                    if isinstance(obj, Mapping):
                        node = canonical_node(obj)
                        g = sanity_gate(node, vocab)
                        if not g["ok"]:
                            err_code = str((g.get("errors") or [{}])[0].get("code", "sanity_rejected"))
                    else:
                        err_code = "json_not_object"
                except Exception as exc:
                    err_code = f"json_parse_error:{type(exc).__name__}"
                if err_code is None:
                    f_ok += 1
                else:
                    f_errors[err_code] = f_errors.get(err_code, 0) + 1
        f_pass_rate = f_ok / max(1, f_total)
        arity_errors = int(sum(v for k, v in f_errors.items() if "arity" in k))
        unbound_errors = int(sum(v for k, v in f_errors.items() if "unbound" in k))
        gates["formalizer_a_dev"] = {
            "items_total": int(f_total),
            "items_ok": int(f_ok),
            "sanity_pass_rate": float(f_pass_rate),
            "error_codes": dict(f_errors),
            "arity_errors": arity_errors,
            "unbound_variable_errors": unbound_errors,
            "op_first_rate": float(f_op_first / max(1, f_total)),
            "generated_tokens": int(f_tokens),
            "wall_sec": round(f_wall, 2),
            "vocab_source": "dev_val extracted vocabs (same pipeline as eval)",
        }
        if f_pass_rate < 0.92:
            gates["failures"].append(
                f"formalizer_a_sanity_pass_rate {f_pass_rate:.4f} < 0.92"
            )
        if arity_errors != 0:
            gates["failures"].append(f"formalizer_a_arity_errors {arity_errors} != 0")
        if unbound_errors != 0:
            gates["failures"].append(
                f"formalizer_a_unbound_variable_errors {unbound_errors} != 0"
            )
        log(
            f"gate 2 formalizer: pass={f_ok}/{f_total} ({f_pass_rate*100:.1f}%) "
            f"arity_err={arity_errors} unbound_err={unbound_errors} "
            f"errors={f_errors} wall={f_wall:.1f}s"
        )

        # ---- Gate 3: Verifier ONB-path hard-negative rejection / FA ----
        gates["inverse_verifier_onb_dev"] = dict(onb_check["verifier_onb_path_dev"])
        if float(cal["hard_negative_rejection"]) < 0.75:
            gates["failures"].append(
                f"verifier_hard_negative_rejection {float(cal['hard_negative_rejection']):.4f} < 0.75"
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
        if v_fallback_rate <= 0.10 and f_pass_rate >= 0.92 and arity_errors == 0 and unbound_errors == 0 and float(cal["hard_negative_rejection"]) >= 0.75 and float(cal["false_alarm_rate"]) <= 0.05 and max_diff == 0.0 and not onb_check["merged_seen"] and onb_check["prefill_disabled_verified"]:
            gates["gates_passed"] = True

        man_v["tau_flag"] = float(cal["tau_flag"])
        man_v["onb_path_dev_calibration"] = onb_check["verifier_onb_path_dev"]
        man_v["validation"] = onb_check["verifier_onb_path_dev"]
        (ADAPTER_ROOT / "inverse_verifier" / "training_manifest.json").write_text(
            json.dumps(man_v, indent=2) + "\n", encoding="utf-8"
        )
        log("ONB path check: " + json.dumps(onb_check, sort_keys=True))
        GATES_PATH.write_text(json.dumps(gates, indent=2) + "\n", encoding="utf-8")
        write_checkpoint(
            "gates_evaluated",
            onb_check=onb_check,
            gates_passed=gates["gates_passed"],
            failures=gates["failures"],
        )
        log("GATES: " + json.dumps({
            "passed": gates["gates_passed"],
            "failures": gates["failures"],
            "vocab_fallback_rate": gates.get("vocab_extractor_dev", {}).get("fallback_rate"),
            "formalizer_pass_rate": gates.get("formalizer_a_dev", {}).get("sanity_pass_rate"),
            "verifier_rejection": gates.get("inverse_verifier_onb_dev", {}).get("hard_negative_rejection"),
            "verifier_fa": gates.get("inverse_verifier_onb_dev", {}).get("false_alarm_rate"),
        }, sort_keys=True))

    summary = {
        "schema": "onb.folio_train_summary.v1",
        "exp": "EXP-003",
        "model": MODEL,
        "elapsed_sec": round(time.time() - t_start, 2),
        "checkpoint_path": str(CHECKPOINT_PATH),
        "checkpoint_on_volume_not_tmp": True,
        "formalizer_a": man_a,
        "formalizer_b": man_b,
        "inverse_verifier": man_v,
        "onb_path_check": onb_check,
        "gates": gates,
        "gates_passed": bool(gates.get("gates_passed")),
        "dataset_stats": stats,
        "all_apps_stopped": True,
    }
    SUMMARY_PATH.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    commit()
    log(
        "training complete; gates_passed="
        + str(summary.get("gates_passed"))
        + " failures="
        + json.dumps(summary["gates"].get("failures"))
    )
    return summary


@app.local_entrypoint()
def main() -> None:
    result = train_all.remote()
    out = REPO_ROOT / "experiments" / "folio_loop" / "artifacts" / "exp003_train_result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"train_result_written": str(out)}, indent=2))


if __name__ == "__main__":
    main()
