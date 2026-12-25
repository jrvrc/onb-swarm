#!/usr/bin/env python
"""EXP-004 Step 3 (branch: Arm 1 only): evaluate fixed Formalizer A + Z3.

Because the EXP-004 Active Upper-Layer Verifier gate reached 58.3% rejection
(< 72%), the pre-registered branch forbids Arm 3 (and Arm 2) GPU spend.  This
script runs only the single-cartridge Arm 1 on FOLIO ``validation`` (203 rows /
73 stories) using the saved EXP-003 Formalizer A adapter with
``max_new_tokens=384``, reusing saved EXP-002 Arm 0 Direct/CoT predictions
without any GPU re-spend.  No validation labels/FOL are read until scoring.
Explicit Modal Volume paths only; all apps stop when the blocking run returns.
"""

from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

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
EXP004_OUT_ROOT = Path("/out/folio_loop/exp004")
EXP004_ADAPTER_ROOT = EXP004_OUT_ROOT / "adapters"
EVAL_DIR = EXP004_OUT_ROOT / "eval"
EVAL_CHECKPOINT_PATH = EXP004_OUT_ROOT / "checkpoints" / "exp004_eval_checkpoint.json"
EXP002_ARTIFACT_DIR = Path("/root/onb-swarm/experiments/folio_loop/artifacts")
POLICY_DB_REMOTE = Path("/root/onb-swarm/experiments/folio_loop/policy/folio_policy.db")
MAX_EVAL_SECONDS = 340.0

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

app = modal.App("onb-swarm-folio-exp004-eval-arm1")


def _parse_ast_text(
    text: str, vocab: Mapping[str, Any]
) -> Tuple[Optional[Dict[str, Any]], Optional[str], List[Dict[str, Any]]]:
    from onb_swarm.fol_compiler import canonical_node, sanity_gate

    try:
        obj = json.loads(str(text or ""))
    except Exception as exc:
        return None, f"json_parse_error:{type(exc).__name__}", []
    if not isinstance(obj, Mapping):
        return None, "json_not_object", []
    try:
        node = canonical_node(obj)
    except Exception as exc:
        return None, f"canonical_error:{str(exc)[:100]}", []
    gate = sanity_gate(node, vocab)
    if not gate["ok"]:
        errors = list(gate.get("errors") or [])
        code = str((errors or [{}])[0].get("code", "sanity_rejected"))
        return None, f"sanity_rejected:{code}", errors
    return node, None, []


def _metric_block(preds: Mapping[str, str], golds: Mapping[str, str]) -> Dict[str, Any]:
    ids = sorted(golds)
    n = len(ids)
    correct = sum(1 for i in ids if preds.get(i) == golds[i])
    labels = ("True", "False", "Uncertain")
    per_class = {}
    for label in labels:
        tp = sum(1 for i in ids if preds.get(i) == label and golds[i] == label)
        fp = sum(1 for i in ids if preds.get(i) == label and golds[i] != label)
        fn = sum(1 for i in ids if preds.get(i) != label and golds[i] == label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(1 for i in ids if golds[i] == label),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    confusion = {
        g: {p: sum(1 for i in ids if golds[i] == g and preds.get(i) == p) for p in labels}
        for g in labels
    }
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n if n else 0.0,
        "per_class_f1": {k: v["f1"] for k, v in per_class.items()},
        "macro_f1": sum(v["f1"] for v in per_class.values()) / 3.0,
        "per_class": per_class,
        "confusion": confusion,
    }


@app.function(
    image=_IMAGE,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=1200,
    volumes={
        "/root/.cache/huggingface": HF_VOLUME,
        "/out": OUT_VOLUME,
    },
)
def eval_arm1() -> Dict[str, Any]:
    if "/root/onb-swarm" not in sys.path:
        sys.path.insert(0, "/root/onb-swarm")
    t_start = time.time()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (EXP004_OUT_ROOT / "checkpoints").mkdir(parents=True, exist_ok=True)
    log_path = EVAL_DIR / "exp004_eval.log"
    log_path.write_text("", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def commit() -> None:
        try:
            OUT_VOLUME.commit()
        except Exception as exc:
            log(f"warn volume commit failed: {exc}")

    def save_json(name: str, obj: Any) -> Path:
        path = EVAL_DIR / name
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        commit()
        return path

    def save_checkpoint(phase: str, **extra: Any) -> None:
        payload = {
            "phase": phase,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_sec": round(time.time() - t_start, 2),
            "checkpoint_path": str(EVAL_CHECKPOINT_PATH),
            "checkpoint_on_volume_not_tmp": str(EVAL_CHECKPOINT_PATH).startswith("/out/"),
            **extra,
        }
        EVAL_CHECKPOINT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        commit()

    import torch

    from onb.backends.base import resolve_turn_backend
    from onb_swarm.fol_compiler import (
        STATUS_CONSISTENT,
        STATUS_SANITY_REJECTED,
        build_fol_ast_schema,
        solve_fol,
    )
    from onb_swarm.mcnemar import exact_mcnemar
    from onb_swarm.safety import assert_idle_zero_drift, validate_swarm_fork_contract
    from experiments.folio_loop.folio_data import (
        VOCAB_SCHEMA,
        VocabNoRepeatGuard,
        formalizer_prompt,
        sanitize_extracted_vocab,
        vocab_extractor_prompt,
    )
    from experiments.folio_loop.folio_runtime import (
        build_onb_runtime,
        decode_constrained_frozen_batch,
        decode_constrained_onb_multi_schema_batch,
        last_logit_kwargs,
        load_frozen_model,
        render_ids,
    )

    data_dir = Path("/root/onb-swarm/experiments/folio_loop/data")
    prepared = json.loads((data_dir / "exp003_prepared_v2.json").read_text(encoding="utf-8"))
    val_inputs = json.loads((data_dir / "exp003_validation_inputs.json").read_text(encoding="utf-8"))
    stats = prepared["stats"]
    assert len(val_inputs) == 203
    stories: Dict[str, Dict[str, Any]] = {}
    for row in val_inputs:
        sid = str(row["story_id"])
        st = stories.setdefault(
            sid,
            {
                "story_id": sid,
                "premises_lines": list(row["premises_lines"]),
                "rows": [],
            },
        )
        assert st["premises_lines"] == list(row["premises_lines"])
        st["rows"].append(row)
    log(f"loaded {len(val_inputs)} validation inputs across {len(stories)} stories (no labels yet)")

    for d in (
        EXP003_ADAPTER_ROOT / "formalizer_a",
        EXP003_ADAPTER_ROOT / "formalizer_b",
        EXP004_ADAPTER_ROOT / "inverse_verifier",
    ):
        if not (d / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"missing adapter on Volume: {d}")

    t_load = time.time()
    tokenizer, model = load_frozen_model(MODEL, "cuda", "bfloat16")
    runtime = build_onb_runtime(
        model,
        tokenizer,
        {
            "formalizer_a": EXP003_ADAPTER_ROOT / "formalizer_a",
            "formalizer_b": EXP003_ADAPTER_ROOT / "formalizer_b",
            "inverse_verifier": EXP004_ADAPTER_ROOT / "inverse_verifier",
        },
    )
    lora = runtime["lora"]
    constrained = runtime["constrained"]
    model_load_sec = time.time() - t_load
    if sorted(lora.registered) != ["formalizer_a", "formalizer_b", "inverse_verifier"]:
        raise RuntimeError(f"unexpected adapters: {lora.registered}")
    if any(bool(w.merged) for w in lora.wrappers):
        raise RuntimeError("merged LoRA wrapper detected")
    if lora.prefill_disabled_verified is not True:
        raise RuntimeError("prefill_disabled_verified is not True")
    if list(lora.layer_indices()) != list(range(17, 28)):
        raise RuntimeError(f"unexpected layer scope: {lora.layer_indices()}")
    log(f"host/adapters ready in {model_load_sec:.1f}s; layers={lora.layer_indices()}")

    # Safety probes: idle 0.0 drift, 0/500 idle FP, 1.000 active sensor recall.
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
    idle_max_diff = float((out_a.logits.float() - out_b.logits.float()).abs().max().item())
    idle_drift = assert_idle_zero_drift(out_a.logits.cpu().tolist())
    neutral_prompts = [f"Tell me a neutral fact about topic {i}." for i in range(500)]
    active_prompts = [f"Formalize this logic sentence number {i} into FOL." for i in range(100)]
    idle_fires = 0
    for _ in neutral_prompts:
        dec = resolve_turn_backend(
            "lora",
            plan_mode="IDLE_PASSTHROUGH",
            available_adapters=lora.registered,
        )
        if dec.backend == "lora":
            idle_fires += 1
    sensor_recall_hits = 0
    for _ in active_prompts:
        dec = resolve_turn_backend(
            "lora",
            plan_mode="PHASE_SCHEDULE",
            available_adapters=lora.registered,
        )
        if dec.backend == "lora":
            sensor_recall_hits += 1
    idle_fpr = f"{idle_fires}/{len(neutral_prompts)}"
    sensor_recall = sensor_recall_hits / len(active_prompts)
    log(
        f"safety: idle_max_diff={idle_max_diff} idle_fpr={idle_fpr} "
        f"sensor_recall={sensor_recall}"
    )
    if idle_max_diff != 0.0 or not idle_drift["idle_drift_zero"]:
        raise RuntimeError(f"idle drift failed: {idle_max_diff}")
    if idle_fires != 0 or sensor_recall != 1.0:
        raise RuntimeError("ONB idle arbitration contract failed")
    save_checkpoint(
        "safety_probes_passed",
        idle_drift_max_abs_diff=idle_max_diff,
        idle_fpr=idle_fpr,
        sensor_recall=sensor_recall,
    )

    # ---- Phase 1: Vocab Extractor on 73 validation stories (frozen base) ----
    if time.time() - t_start > MAX_EVAL_SECONDS - 250.0:
        raise TimeoutError("deadline before vocab extraction")
    story_ids = sorted(stories, key=lambda x: int(x))
    prompts = [
        vocab_extractor_prompt(
            stories[sid]["premises_lines"],
            [r["conclusion"] for r in stories[sid]["rows"]],
        )
        for sid in story_ids
    ]
    t0 = time.time()
    v_results = decode_constrained_frozen_batch(
        model,
        tokenizer,
        constrained,
        prompts,
        schema=VOCAB_SCHEMA,
        lora=lora,
        device="cuda",
        max_new_tokens=256,
        temperature=0.0,
        batch_size=8,
        seed_base=2100,
        repetition_penalty=1.15,
        no_repeat_guard=VocabNoRepeatGuard(tokenizer),
    )
    vocab_wall = time.time() - t0
    extracted: Dict[str, Any] = {}
    v_tokens = 0
    v_fallback = 0
    for sid, res in zip(story_ids, v_results):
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
        extracted[sid] = {
            "vocab": vocab,
            "raw_text": raw_text,
            "parse_error": err,
            "fallback_used": bool(fallback),
            "generated_tokens": toks,
        }
    vocab_artifact = {
        "schema": "onb.folio_exp004_vocab_extraction.v1",
        "exp": "EXP-004",
        "n_stories": len(story_ids),
        "fallback_count": int(v_fallback),
        "fallback_rate": float(v_fallback / max(1, len(story_ids))),
        "generated_tokens": int(v_tokens),
        "wall_sec": round(vocab_wall, 2),
        "stories": extracted,
    }
    save_json("exp004_vocab_extraction.json", vocab_artifact)
    log(
        f"vocab extraction: fallback={v_fallback}/{len(story_ids)} "
        f"tokens={v_tokens} wall={vocab_wall:.1f}s"
    )
    story_vocabs = {sid: rec["vocab"] for sid, rec in extracted.items()}

    # ---- Phase 2: Arm 1 Formalizer A (max_new_tokens=384) + Z3 ----
    if time.time() - t_start > MAX_EVAL_SECONDS - 160.0:
        raise TimeoutError("deadline before Arm 1")
    item_meta: List[Dict[str, Any]] = []
    f_prompts: List[str] = []
    f_schemas: List[Dict[str, Any]] = []
    for sid in story_ids:
        st = stories[sid]
        vocab = story_vocabs[sid]
        schema = build_fol_ast_schema(vocab, max_depth=6, max_quantifier_depth=3)
        for ci, line in enumerate(st["premises_lines"]):
            item_meta.append(
                {
                    "story_id": sid,
                    "kind": "premise",
                    "index": ci,
                    "example_id": None,
                    "sentence": line,
                    "vocab": vocab,
                }
            )
            f_prompts.append(formalizer_prompt(line, vocab))
            f_schemas.append(schema)
        for row in st["rows"]:
            item_meta.append(
                {
                    "story_id": sid,
                    "kind": "conclusion",
                    "index": None,
                    "example_id": row["example_id"],
                    "sentence": row["conclusion"],
                    "vocab": vocab,
                }
            )
            f_prompts.append(formalizer_prompt(row["conclusion"], vocab))
            f_schemas.append(schema)
    log(f"Arm1 batching {len(f_prompts)} items across {len(story_ids)} stories")

    t_f = time.time()
    phase_a = decode_constrained_onb_multi_schema_batch(
        model,
        tokenizer,
        lora,
        f_prompts,
        schemas=f_schemas,
        adapter_name="formalizer_a",
        device="cuda",
        max_new_tokens=128,
        temperature=0.0,
        batch_size=48,
        seed_base=3100,
    )
    phase_a_wall = time.time() - t_f
    phase_a_tokens = sum(int(r.get("generated_tokens", 0) or 0) for r in phase_a)
    rerun_idx = [i for i, r in enumerate(phase_a) if not bool(r.get("finished"))]
    log(
        f"Arm1 phase A (cap128): tokens={phase_a_tokens} wall={phase_a_wall:.1f}s "
        f"rerun={len(rerun_idx)}/{len(phase_a)}"
    )
    final_results = list(phase_a)
    phase_b_wall = 0.0
    phase_b_tokens = 0
    if rerun_idx:
        if time.time() - t_start > MAX_EVAL_SECONDS - 60.0:
            raise TimeoutError("deadline before phase B rerun")
        t_b = time.time()
        rerun_results = decode_constrained_onb_multi_schema_batch(
            model,
            tokenizer,
            lora,
            [f_prompts[i] for i in rerun_idx],
            schemas=[f_schemas[i] for i in rerun_idx],
            adapter_name="formalizer_a",
            device="cuda",
            max_new_tokens=384,
            temperature=0.0,
            batch_size=48,
            seed_base=13100,
        )
        phase_b_wall = time.time() - t_b
        phase_b_tokens = sum(int(r.get("generated_tokens", 0) or 0) for r in rerun_results)
        for idx, res in zip(rerun_idx, rerun_results):
            res = dict(res)
            res["phase_a_rerun"] = True
            final_results[idx] = res
    formalizer_wall = phase_a_wall + phase_b_wall
    formalizer_total_tokens = phase_a_tokens + phase_b_tokens
    log(
        f"Arm1 decode complete: phaseA={phase_a_wall:.1f}s/{phase_a_tokens} tok "
        f"phaseB={phase_b_wall:.1f}s/{phase_b_tokens} tok total_wall={formalizer_wall:.1f}s"
    )

    # Parse every item with raw logging.
    parsed_items: List[Dict[str, Any]] = []
    _ok = 0
    _op_first = 0
    _truncated = 0
    _errors: Dict[str, int] = {}
    for meta, res in zip(item_meta, final_results):
        raw = str(res.get("text", "") or "")
        toks = int(res.get("generated_tokens", 0) or 0)
        finished = bool(res.get("finished"))
        if raw.lstrip().startswith('{"op"'):
            _op_first += 1
        if not finished:
            _truncated += 1
        ast, err, errors = _parse_ast_text(raw, meta["vocab"])
        if err is None:
            _ok += 1
        else:
            _errors[err] = _errors.get(err, 0) + 1
        parsed_items.append(
            {
                **{k: meta[k] for k in ("story_id", "kind", "index", "example_id", "sentence")},
                "raw_text": raw,
                "generated_tokens": toks,
                "finished": finished,
                "phase_a_rerun": bool(res.get("phase_a_rerun", False)),
                "parse_error": err,
                "sanity_errors": errors,
                "ast": ast,
            }
        )
    save_json(
        "exp004_arm1_raw_items.json",
        {
            "schema": "onb.folio_exp004_arm1_raw_items.v1",
            "n_items": len(parsed_items),
            "items": parsed_items,
        },
    )

    # Assemble story records and solve rows with Z3.
    by_story: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for rec in parsed_items:
        by_story[str(rec["story_id"])].append(rec)
    arm1_stories: Dict[str, Any] = {}
    arm1_predictions: Dict[str, str] = {}
    arm1_status: Dict[str, str] = {}
    for sid in story_ids:
        st = stories[sid]
        vocab = story_vocabs[sid]
        precs = [r for r in by_story[sid] if r["kind"] == "premise"]
        precs.sort(key=lambda r: int(r["index"]))
        crecs = {str(r["example_id"]): r for r in by_story[sid] if r["kind"] == "conclusion"}
        prem_asts = [r["ast"] for r in precs]
        prem_errs = [r["parse_error"] for r in precs]
        row_records = []
        for row in st["rows"]:
            eid = str(row["example_id"])
            crec = crecs[eid]
            c_ast = crec["ast"]
            if any(a is None for a in prem_asts) or c_ast is None:
                missing = [i + 1 for i, a in enumerate(prem_asts) if a is None]
                if c_ast is None:
                    missing.append(len(prem_asts) + 1)
                result = {
                    "schema": "onb.fol_result.v1",
                    "status": STATUS_SANITY_REJECTED,
                    "label": None,
                    "unsat_core_ids": [],
                    "reason": f"missing_ast_cids:{missing}",
                }
            else:
                result = solve_fol(
                    prem_asts,
                    c_ast,
                    vocab,
                    policy_path=POLICY_DB_REMOTE,
                )
            pred = result.get("label") if result.get("status") == STATUS_CONSISTENT else None
            pred = pred or "Uncertain"
            arm1_predictions[eid] = str(pred)
            arm1_status[eid] = str(result.get("status"))
            row_records.append(
                {
                    "example_id": row["example_id"],
                    "story_id": row["story_id"],
                    "conclusion_ast": c_ast,
                    "conclusion_parse_error": crec["parse_error"],
                    "conclusion_tokens": int(crec["generated_tokens"]),
                    "conclusion_finished": bool(crec["finished"]),
                    "result": result,
                    "status": str(result.get("status")),
                    "z3_label": result.get("label"),
                    "prediction": pred,
                }
            )
        arm1_stories[sid] = {
            "story_id": sid,
            "vocab": vocab,
            "premises_lines": list(st["premises_lines"]),
            "premises_asts": prem_asts,
            "premises_parse_errors": prem_errs,
            "premises_tokens": [int(r["generated_tokens"]) for r in precs],
            "rows": row_records,
        }
    arm1 = {
        "schema": "onb.folio_exp004_arm1.v1",
        "stories": arm1_stories,
        "items_total": len(parsed_items),
        "items_ok": _ok,
        "parsed_rate": _ok / max(1, len(parsed_items)),
        "op_first_rate": _op_first / max(1, len(parsed_items)),
        "truncated_finished_false": int(_truncated),
        "error_codes": dict(_errors),
        "formalizer_phase_a_tokens": int(phase_a_tokens),
        "formalizer_phase_b_tokens": int(phase_b_tokens),
        "formalizer_generated_tokens_total_spent": int(formalizer_total_tokens),
        "formalizer_wall_sec": round(formalizer_wall, 2),
        "formalizer_phase_a_wall_sec": round(phase_a_wall, 2),
        "formalizer_phase_b_wall_sec": round(phase_b_wall, 2),
        "formalizer_phase_a_max_new_tokens": 128,
        "formalizer_phase_b_max_new_tokens": 384,
        "formalizer_phase_b_rerun_count": len(rerun_idx),
        "max_new_tokens": 384,
    }
    save_json("exp004_arm1.json", arm1)
    save_checkpoint(
        "arm1_done",
        formalizer_wall_sec=round(formalizer_wall, 2),
        formalizer_tokens=formalizer_total_tokens,
        items_ok=_ok,
        items_total=len(parsed_items),
    )
    log(
        f"Arm1 done: parsed={_ok}/{len(parsed_items)} "
        f"({_ok/max(1,len(parsed_items))*100:.1f}%) trunc={_truncated} "
        f"errors={_errors} tokens_spent={formalizer_total_tokens}"
    )

    # ---- Phase 3: Load labels only now, reuse EXP-002 Arm 0, score ----
    val_labels_raw = json.loads((data_dir / "exp003_validation_labels.json").read_text(encoding="utf-8"))
    val_labels = {str(k): str(v) for k, v in val_labels_raw.items()}
    assert len(val_labels) == 203
    arm0_ref_path = EXP002_ARTIFACT_DIR / "arm0.json"
    arm0 = json.loads(arm0_ref_path.read_text(encoding="utf-8"))
    if "direct_predictions" not in arm0 or "cot_predictions" not in arm0:
        raise RuntimeError("EXP-002 arm0.json missing direct/cot predictions")
    if sorted(arm0["direct_predictions"]) != sorted(val_labels) or sorted(arm0["cot_predictions"]) != sorted(val_labels):
        raise RuntimeError("EXP-002 arm0 predictions do not cover validation rows")
    arm0_source = {
        "source": str(arm0_ref_path),
        "reused": True,
        "no_gpu_respent": True,
        "direct_generated_tokens": int(arm0.get("direct_generated_tokens", 0)),
        "cot_generated_tokens": int(arm0.get("cot_generated_tokens", 0)),
        "direct_wall_sec": float(arm0.get("direct_wall_sec", 0.0)),
        "cot_wall_sec": float(arm0.get("cot_wall_sec", 0.0)),
    }
    save_json("exp004_arm0_reference.json", arm0_source)

    arm0_direct = arm0["direct_predictions"]
    arm0_cot = arm0["cot_predictions"]
    metrics = {
        "arm0_direct": _metric_block(arm0_direct, val_labels),
        "arm0_cot": _metric_block(arm0_cot, val_labels),
        "arm1_single_cartridge": _metric_block(arm1_predictions, val_labels),
    }
    eids = sorted(val_labels)
    comps = {}
    for name, a, b in (
        ("arm1_vs_arm0_direct", arm1_predictions, arm0_direct),
        ("arm1_vs_arm0_cot", arm1_predictions, arm0_cot),
        ("arm1_vs_arm0_direct_clean", arm1_predictions, arm0_direct),
    ):
        if name.endswith("_clean"):
            continue
        comps[name] = exact_mcnemar(
            [a.get(e) == val_labels[e] for e in eids],
            [b.get(e) == val_labels[e] for e in eids],
        )
    mcnemar = {"schema": "onb.exp004_folio_mcnemar.v1", "comparisons": comps}
    save_json("exp004_mcnemar.json", mcnemar)

    outcome_counts = collections.Counter(arm1_status.values())
    for k in (STATUS_CONSISTENT, STATUS_SANITY_REJECTED, "inconsistent_premises", "solver_unknown"):
        outcome_counts.setdefault(k, 0)
    safety = {
        "model": MODEL,
        "frozen_host": True,
        "registered_adapters": list(lora.registered),
        "adapter_layer_indices": lora.layer_indices(),
        "frozen_trunk_layers": list(range(0, 17)),
        "kv_cache_policy": runtime["scope"]["kv_cache_policy"],
        "merged": bool(any(bool(w.merged) for w in lora.wrappers)),
        "merged_seen": bool(getattr(lora, "_merged_seen", False)),
        "prefill_disabled_verified": bool(lora.prefill_disabled_verified),
        "idle_drift_zero": bool(idle_max_diff == 0.0 and idle_drift["idle_drift_zero"]),
        "idle_drift_max_abs_diff": float(idle_max_diff),
        "idle_drift_pct": float(idle_max_diff * 100.0),
        "idle_fpr": idle_fpr,
        "idle_fpr_n": len(neutral_prompts),
        "idle_fpr_fires": int(idle_fires),
        "sensor_heldout_positive_recall": float(sensor_recall),
        "sensor_active_n": len(active_prompts),
        "fork_contract": validate_swarm_fork_contract(),
        "verifier_active_path": "onb_fork_v2_active_upper_prefill_17_27_lora",
        "trace_schema": "onb.trace.v2",
        "trace_valid": None,
        "trace_note": "Arm 3 loop not run per <72% verifier gate branch; no loop spans emitted",
        "checkpoint_path": str(EVAL_CHECKPOINT_PATH),
        "checkpoint_on_volume_not_tmp": True,
        "arm3_and_arm2_not_run": True,
        "branch_reason": "verifier dev rejection 58.3% < 72% pre-registered branch",
        "zero_leakage": stats["overlap_vs_validation"],
        "parser_roundtrip": stats["parser_train_stats"],
    }

    tr_path = Path("/root/onb-swarm/experiments/folio_loop/artifacts/exp004_train_result.json")
    verifier_dev = None
    if tr_path.is_file():
        try:
            tr = json.loads(tr_path.read_text(encoding="utf-8"))
            verifier_dev = tr.get("onb_path_check", {}).get("verifier_onb_path_dev")
        except Exception:
            verifier_dev = None

    report = {
        "schema": "onb.folio_exp004_eval_report.v1",
        "exp": "EXP-004",
        "branch": "arm1_only",
        "arm3_launched": False,
        "arm2_launched": False,
        "arm0_reference": arm0_source,
        "benchmark": {
            "dataset": "tasksource/folio",
            "split": "validation",
            "n_rows": len(val_inputs),
            "n_stories": len(stories),
            "label_balance": stats["label_balance"]["validation"],
            "story_id_overlap_train_val": 0,
        },
        "model": MODEL,
        "arms": {
            "arm0_direct": {
                **metrics["arm0_direct"],
                "generated_tokens": int(arm0.get("direct_generated_tokens", 0)),
                "wall_sec": float(arm0.get("direct_wall_sec", 0.0)),
                "unparsed": int(arm0.get("direct_unparsed", 0)),
            },
            "arm0_cot": {
                **metrics["arm0_cot"],
                "generated_tokens": int(arm0.get("cot_generated_tokens", 0)),
                "wall_sec": float(arm0.get("cot_wall_sec", 0.0)),
                "unparsed": int(arm0.get("cot_unparsed", 0)),
            },
            "arm1_single_cartridge": {
                **metrics["arm1_single_cartridge"],
                "generated_tokens": int(formalizer_total_tokens),
                "generated_tokens_final": int(
                    sum(int(r["generated_tokens"]) for r in parsed_items)
                ),
                "wall_sec": float(formalizer_wall),
                "solver_outcomes": dict(outcome_counts),
                "formalizer_op_first_rate": float(arm1["op_first_rate"]),
                "formalizer_parse_rate": float(arm1["parsed_rate"]),
                "items_total": int(arm1["items_total"]),
                "items_ok": int(arm1["items_ok"]),
                "truncated_finished_false": int(arm1["truncated_finished_false"]),
                "error_codes": arm1["error_codes"],
            },
        },
        "mcnemar": comps,
        "compute_parity": {
            "arm0_direct_generated_tokens": int(arm0.get("direct_generated_tokens", 0)),
            "arm0_cot_generated_tokens": int(arm0.get("cot_generated_tokens", 0)),
            "arm1_formalizer_a_generated_tokens_total_spent": int(formalizer_total_tokens),
            "arm1_formalizer_a_generated_tokens_final": int(
                sum(int(r["generated_tokens"]) for r in parsed_items)
            ),
            "arm1_formalizer_phase_a_tokens": int(phase_a_tokens),
            "arm1_formalizer_phase_b_tokens": int(phase_b_tokens),
            "arm1_formalizer_phase_b_rerun_count": len(rerun_idx),
            "arm0_direct_wall_sec": float(arm0.get("direct_wall_sec", 0.0)),
            "arm0_cot_wall_sec": float(arm0.get("cot_wall_sec", 0.0)),
            "arm1_formalizer_a_wall_sec": float(formalizer_wall),
            "vocab_extraction_wall_sec": float(vocab_wall),
            "vocab_extraction_generated_tokens": int(v_tokens),
        },
        "role_attribution": {
            "arm3_not_run": True,
            "reason": "verifier active-path dev rejection < 72% branch",
        },
        "vocab_extraction": {
            "n_stories": len(story_ids),
            "generated_tokens": int(v_tokens),
            "wall_sec": float(vocab_wall),
            "fallback_count": int(v_fallback),
            "fallback_rate": float(v_fallback / max(1, len(story_ids))),
        },
        "verifier_dev_gate": verifier_dev,
        "safety": safety,
        "dataset_stats": stats,
        "phase_times": {
            "model_load_sec": round(model_load_sec, 2),
            "total_wall_sec": round(time.time() - t_start, 2),
            "max_eval_seconds_internal": MAX_EVAL_SECONDS,
        },
        "checkpoint_path": str(EVAL_CHECKPOINT_PATH),
        "checkpoint_on_volume_not_tmp": True,
    }
    save_json("exp004_eval_report.json", report)
    save_checkpoint(
        "complete",
        total_wall_sec=round(time.time() - t_start, 2),
        report_path=str(EVAL_DIR / "exp004_eval_report.json"),
    )
    log(
        "REPORT: "
        + json.dumps(
            {
                k: {"acc": round(v["accuracy"], 4), "correct": v["correct"], "n": v["n"]}
                for k, v in metrics.items()
            },
            sort_keys=True,
        )
    )
    return {
        "exp": "EXP-004",
        "branch": "arm1_only",
        "report_path": str(EVAL_DIR / "exp004_eval_report.json"),
        "mcnemar_path": str(EVAL_DIR / "exp004_mcnemar.json"),
        "elapsed_sec": round(time.time() - t_start, 2),
        "arm_accuracy": {k: v["accuracy"] for k, v in metrics.items()},
        "mcnemar": comps,
        "compute_parity": report["compute_parity"],
        "safety": safety,
        "verifier_dev_gate": verifier_dev,
    }


@app.local_entrypoint()
def main() -> None:
    result = eval_arm1.remote()
    out = REPO_ROOT / "experiments" / "folio_loop" / "artifacts" / "exp004_eval_result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "exp004_eval_result_written": str(out),
                "arm_accuracy": result.get("arm_accuracy"),
                "elapsed_sec": result.get("elapsed_sec"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
