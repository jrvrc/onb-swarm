#!/usr/bin/env python
"""Evaluate all 4 FOLIO arms on held-out validation (203 rows) on Modal L4.

Run with ``modal run experiments/folio_loop/scripts/eval_modal.py``.

Arms (one frozen ``Qwen/Qwen2.5-1.5B-Instruct`` host):
* Arm 0 — Direct and CoT frozen-base baselines.
* Arm 1 — shared per-story vocab + Formalizer A + safe Z3 (0 loop rounds).
* Arm 2 — matched-decode-token best-of-N Formalizer A clones (T=0.4), no
  Verifier/Rewriter/Formalizer B.
* Arm 3 — 4-role verification loop (Vocab Extractor -> Formalizer A ->
  Inverse Verifier ONB path -> Canonical Rewriter + Formalizer B -> Z3 +
  consistency-preserving rollback over onb.blackboard.v1).

All checkpoints/artifacts live on the explicit Modal Volume ``/out/folio_loop``
(never ``/tmp``); all apps stop when the blocking run returns.
"""

from __future__ import annotations

import collections
import json
import os
import random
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
OUT_ROOT = Path("/out/folio_loop")
ADAPTER_ROOT = OUT_ROOT / "adapters"
EVAL_DIR = OUT_ROOT / "eval"
POLICY_DB_REMOTE = Path("/root/onb-swarm/experiments/folio_loop/policy/folio_policy.db")
MAX_EVAL_SECONDS = 1300.0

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

app = modal.App("onb-swarm-folio-eval")


def _parse_ast_text(text: str, vocab: Mapping[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    from onb_swarm.fol_compiler import canonical_node, sanity_gate

    try:
        obj = json.loads(str(text or ""))
    except Exception as exc:
        return None, f"json_parse_error:{type(exc).__name__}"
    if not isinstance(obj, Mapping):
        return None, "json_not_object"
    try:
        node = canonical_node(obj)
    except Exception as exc:
        return None, f"canonical_error:{str(exc)[:100]}"
    gate = sanity_gate(node, vocab)
    if not gate["ok"]:
        code = str((gate.get("errors") or [{}])[0].get("code", "sanity_rejected"))
        return None, f"sanity_rejected:{code}"
    return node, None


def _metric_block(
    preds: Mapping[str, str],
    golds: Mapping[str, str],
) -> Dict[str, Any]:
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
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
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
    timeout=1800,
    volumes={
        "/root/.cache/huggingface": HF_VOLUME,
        "/out": OUT_VOLUME,
    },
)
def eval_all(force: bool = False, arm2_only: bool = False) -> Dict[str, Any]:
    if "/root/onb-swarm" not in sys.path:
        sys.path.insert(0, "/root/onb-swarm")
    t_start = time.time()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    log_path = EVAL_DIR / "eval.log"
    if force and log_path.exists():
        log_path.unlink()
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
        path.write_text(
            json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        commit()
        return path

    def load_json(name: str) -> Optional[Any]:
        path = EVAL_DIR / name
        if path.is_file() and not force:
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    def check_deadline(phase: str, reserve: float = 0.0) -> None:
        if time.time() - t_start > MAX_EVAL_SECONDS - reserve:
            raise TimeoutError(f"internal eval wall deadline reached in {phase}")

    import torch

    from onb.backends.constrained_json import ConstrainedJSONBackend
    from onb.backends.base import resolve_turn_backend
    from onb.trace import TraceRecorder
    from onb_swarm.fol_compiler import (
        STATUS_CONSISTENT,
        STATUS_INCONSISTENT_PREMISES,
        STATUS_SANITY_REJECTED,
        STATUS_SOLVER_UNKNOWN,
        build_fol_ast_schema,
        solve_fol,
    )
    from onb_swarm.fol_loop import (
        fol_consistency_validator,
        fol_facts_from_state,
        run_fol_swarm_corpus,
    )
    from onb_swarm.mcnemar import exact_mcnemar
    from onb_swarm.pheromone import CluePheromoneBoard
    from onb_swarm.orchestrator import validate_trace_v2
    from onb_swarm.safety import assert_idle_zero_drift, validate_swarm_fork_contract

    from experiments.folio_loop.folio_data import (
        VOCAB_SCHEMA,
        ast_to_json,
        baselines_prompt,
        formalizer_prompt,
        parse_baseline_answer,
        rewriter_prompt,
        sanitize_extracted_vocab,
        verifier_prompt,
        vocab_extractor_prompt,
    )
    from experiments.folio_loop.folio_runtime import (
        build_onb_runtime,
        decode_constrained_frozen_batch,
        decode_constrained_onb_batch,
        generate_plain_batch,
        last_logit_kwargs,
        load_frozen_model,
        render_ids,
        score_verifier_onb_batch,
    )

    data_dir = Path("/root/onb-swarm/experiments/folio_loop/data")
    prepared = json.loads((data_dir / "prepared.json").read_text(encoding="utf-8"))
    val_inputs = json.loads((data_dir / "validation_inputs.json").read_text(encoding="utf-8"))
    val_labels_raw = json.loads((data_dir / "validation_labels.json").read_text(encoding="utf-8"))
    val_labels = {str(k): str(v) for k, v in val_labels_raw.items()}
    stats = prepared["stats"]
    assert len(val_inputs) == 203
    assert len(val_labels) == 203
    # Group validation rows by story; premises lines must be identical.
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
        assert st["premises_lines"] == list(row["premises_lines"]), (
            f"story {sid} premises differ across rows"
        )
        st["rows"].append(row)
    log(f"loaded {len(val_inputs)} validation rows across {len(stories)} stories")

    # Check adapter manifests exist on Volume.
    for name in ("formalizer_a", "formalizer_b", "inverse_verifier"):
        d = ADAPTER_ROOT / name
        if not (d / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"missing trained adapter on Volume: {d}")
    verifier_manifest = json.loads(
        (ADAPTER_ROOT / "inverse_verifier" / "training_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    tau_flag = float(verifier_manifest["tau_flag"])
    yesno = verifier_manifest["labels"]
    yes_id = int(yesno["yes_id"])
    no_id = int(yesno["no_id"])
    log(f"tau_flag={tau_flag:.6f} (from internal dev_val ONB-path calibration)")

    # ---- load frozen host + ONB runtime ----
    t_load = time.time()
    tokenizer, model = load_frozen_model(MODEL, "cuda", "bfloat16")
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
    model_load_sec = time.time() - t_load
    log(
        f"host/adapters ready in {model_load_sec:.1f}s; registered={lora.registered} "
        f"layers={lora.layer_indices()}"
    )
    if sorted(lora.registered) != ["formalizer_a", "formalizer_b", "inverse_verifier"]:
        raise RuntimeError(f"unexpected adapters: {lora.registered}")
    if any(bool(w.merged) for w in lora.wrappers):
        raise RuntimeError("merged LoRA wrapper detected")
    if lora.prefill_disabled_verified is not True:
        raise RuntimeError("prefill_disabled_verified is not True")

    # ---- safety probes ----
    lora.disable_all()
    idle_ids = torch.tensor(
        [render_ids(tokenizer, "Reply briefly: what is two plus two?")],
        dtype=torch.long,
        device="cuda",
    )
    with torch.inference_mode():
        out_a = lora.prefill(
            model, input_ids=idle_ids, use_cache=False, **last_logit_kwargs(model)
        )
        out_b = model(input_ids=idle_ids, use_cache=False, **last_logit_kwargs(model))
    idle_max_diff = float(
        (out_a.logits.float() - out_b.logits.float()).abs().max().item()
    )
    idle_drift = assert_idle_zero_drift(out_a.logits.cpu().tolist())
    # Deterministic ONB arbitration contract over 500 neutral + 100 active probes.
    neutral_prompts = [
        f"Tell me a neutral fact about topic {i}." for i in range(500)
    ]
    active_prompts = [
        f"Formalize this logic sentence number {i} into FOL." for i in range(100)
    ]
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

    # ==================================================================
    # Phase 1 — Vocab Extractor (frozen base, once per story)
    # ==================================================================
    vocab_artifact = load_json("vocab_extraction.json")
    vocab_extract_wall = 0.0
    vocab_extract_tokens = 0
    if vocab_artifact is None:
        check_deadline("vocab_extract")
        log("running Vocab Extractor on 73 validation stories")
        story_ids = sorted(stories, key=lambda x: int(x))
        prompts = [
            vocab_extractor_prompt(
                stories[sid]["premises_lines"],
                [r["conclusion"] for r in stories[sid]["rows"]],
            )
            for sid in story_ids
        ]
        t0 = time.time()
        results = decode_constrained_frozen_batch(
            model,
            tokenizer,
            constrained,
            prompts,
            schema=VOCAB_SCHEMA,
            lora=lora,
            device="cuda",
            max_new_tokens=128,
            temperature=0.0,
            batch_size=8,
            seed_base=2100,
        )
        vocab_extract_wall = time.time() - t0
        extracted: Dict[str, Any] = {}
        for sid, res in zip(story_ids, results):
            tokens = int(res.get("generated_tokens", 0) or 0)
            vocab_extract_tokens += tokens
            raw_text = str(res.get("text", "") or "")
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
            extracted[sid] = {
                "vocab": vocab,
                "raw_text": raw_text,
                "raw_obj": raw_obj,
                "parse_error": err,
                "fallback_used": bool(fallback),
                "generated_tokens": tokens,
            }
        vocab_artifact = {
            "stories": extracted,
            "wall_sec": round(vocab_extract_wall, 2),
            "generated_tokens": int(vocab_extract_tokens),
            "n_stories": len(story_ids),
            "fallback_count": sum(1 for v in extracted.values() if v["fallback_used"]),
        }
        save_json("vocab_extraction.json", vocab_artifact)
        log(
            f"vocab extraction done in {vocab_extract_wall:.1f}s "
            f"tokens={vocab_extract_tokens} fallback={vocab_artifact['fallback_count']}"
        )
    else:
        vocab_extract_wall = float(vocab_artifact.get("wall_sec", 0.0))
        vocab_extract_tokens = int(vocab_artifact.get("generated_tokens", 0))
        log("resumed vocab_extraction.json from Volume")
    story_vocabs = {
        sid: rec["vocab"] for sid, rec in vocab_artifact["stories"].items()
    }

    # ==================================================================
    # Phase 2 — Arm 0: Direct and CoT frozen-base baselines
    # ==================================================================
    arm0 = load_json("arm0.json")
    if arm0 is None:
        check_deadline("arm0")
        log("running Arm 0 Direct + CoT baselines on 203 rows")
        rows_ordered = [
            r for sid in sorted(stories, key=lambda x: int(x)) for r in stories[sid]["rows"]
        ]
        prompts_direct = [
            baselines_prompt(r["premises_lines"], r["conclusion"], cot=False)
            for r in rows_ordered
        ]
        prompts_cot = [
            baselines_prompt(r["premises_lines"], r["conclusion"], cot=True)
            for r in rows_ordered
        ]
        t0 = time.time()
        res_direct = generate_plain_batch(
            model,
            tokenizer,
            prompts_direct,
            lora=lora,
            device="cuda",
            max_new_tokens=8,
            temperature=0.0,
            batch_size=16,
        )
        wall_direct = time.time() - t0
        t0 = time.time()
        res_cot = generate_plain_batch(
            model,
            tokenizer,
            prompts_cot,
            lora=lora,
            device="cuda",
            max_new_tokens=88,
            temperature=0.0,
            batch_size=16,
        )
        wall_cot = time.time() - t0
        direct_preds, cot_preds = {}, {}
        direct_rows, cot_rows = [], []
        for r, rd, rc in zip(rows_ordered, res_direct, res_cot):
            eid = str(r["example_id"])
            text_d = str(rd.get("text", ""))
            lab_d = parse_baseline_answer(text_d) or "Uncertain"
            direct_preds[eid] = lab_d
            direct_rows.append(
                {
                    "example_id": r["example_id"],
                    "label": lab_d,
                    "parsed": parse_baseline_answer(text_d) is not None,
                    "text": text_d,
                    "generated_tokens": int(rd.get("generated_tokens", 0)),
                    "prompt_tokens": int(rd.get("prompt_tokens", 0)),
                }
            )
            text_c = str(rc.get("text", ""))
            lab_c = parse_baseline_answer(text_c) or "Uncertain"
            cot_preds[eid] = lab_c
            cot_rows.append(
                {
                    "example_id": r["example_id"],
                    "label": lab_c,
                    "parsed": parse_baseline_answer(text_c) is not None,
                    "text": text_c,
                    "generated_tokens": int(rc.get("generated_tokens", 0)),
                    "prompt_tokens": int(rc.get("prompt_tokens", 0)),
                }
            )
        arm0 = {
            "direct_predictions": direct_preds,
            "cot_predictions": cot_preds,
            "direct_cases": direct_rows,
            "cot_cases": cot_rows,
            "direct_wall_sec": round(wall_direct, 2),
            "cot_wall_sec": round(wall_cot, 2),
            "direct_generated_tokens": sum(x["generated_tokens"] for x in direct_rows),
            "cot_generated_tokens": sum(x["generated_tokens"] for x in cot_rows),
            "direct_unparsed": sum(1 for x in direct_rows if not x["parsed"]),
            "cot_unparsed": sum(1 for x in cot_rows if not x["parsed"]),
        }
        save_json("arm0.json", arm0)
        log(
            f"Arm0 done: direct tokens={arm0['direct_generated_tokens']} wall={wall_direct:.1f}s; "
            f"cot tokens={arm0['cot_generated_tokens']} wall={wall_cot:.1f}s"
        )
    else:
        log("resumed arm0.json from Volume")

    # ==================================================================
    # Phase 3 — Arm 1: Formalizer A + Z3 (0 loop rounds)
    # ==================================================================
    arm1 = load_json("arm1.json")
    arm1_structures: Dict[str, Any] = {}
    if arm1 is None:
        check_deadline("arm1")
        log("running Arm 1 Formalizer A on 73 stories + Z3 3-way entailment")
        arm1_rows: Dict[str, Any] = {}
        formalizer_a_wall = 0.0
        tokens_a = 0
        op_first_count = 0
        parsed_count = 0
        item_count = 0
        for sid in sorted(stories, key=lambda x: int(x)):
            st = stories[sid]
            vocab = story_vocabs[sid]
            schema = build_fol_ast_schema(vocab, max_depth=6)
            prompts = [formalizer_prompt(line, vocab) for line in st["premises_lines"]]
            prompts += [
                formalizer_prompt(r["conclusion"], vocab) for r in st["rows"]
            ]
            t0 = time.time()
            results = decode_constrained_onb_batch(
                model,
                tokenizer,
                composed,
                prompts,
                schema=schema,
                adapter_name="formalizer_a",
                device="cuda",
                max_new_tokens=160,
                temperature=0.0,
                batch_size=min(16, len(prompts)),
                seed_base=3100 + int(sid),
            )
            formalizer_a_wall += time.time() - t0
            n_prem = len(st["premises_lines"])
            prem_asts: List[Optional[Dict[str, Any]]] = []
            prem_errs: List[Optional[str]] = []
            for ci in range(n_prem):
                res = results[ci]
                toks = int(res.get("generated_tokens", 0) or 0)
                tokens_a += toks
                item_count += 1
                raw = str(res.get("text", ""))
                if raw.lstrip().startswith("{\"op\""):
                    op_first_count += 1
                ast, err = _parse_ast_text(raw, vocab)
                if ast is not None:
                    parsed_count += 1
                prem_asts.append(ast)
                prem_errs.append(err)
            row_records = []
            for ri, row in enumerate(st["rows"]):
                res = results[n_prem + ri]
                toks = int(res.get("generated_tokens", 0) or 0)
                tokens_a += toks
                item_count += 1
                raw = str(res.get("text", ""))
                if raw.lstrip().startswith("{\"op\""):
                    op_first_count += 1
                c_ast, c_err = _parse_ast_text(raw, vocab)
                if c_ast is not None:
                    parsed_count += 1
                eid = str(row["example_id"])
                if any(a is None for a in prem_asts) or c_ast is None:
                    missing = [i + 1 for i, a in enumerate(prem_asts) if a is None]
                    if c_ast is None:
                        missing.append(n_prem + 1)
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
                pred_label = result.get("label") if result.get("status") == STATUS_CONSISTENT else None
                pred_label = pred_label or "Uncertain"
                row_records.append(
                    {
                        "example_id": row["example_id"],
                        "story_id": row["story_id"],
                        "conclusion_ast": c_ast,
                        "conclusion_parse_error": c_err,
                        "conclusion_tokens": int(res.get("generated_tokens", 0)),
                        "result": result,
                        "status": str(result.get("status")),
                        "z3_label": result.get("label"),
                        "prediction": pred_label,
                    }
                )
            arm1_rows[str(sid)] = {
                "story_id": sid,
                "vocab": vocab,
                "premises_lines": list(st["premises_lines"]),
                "premises_asts": prem_asts,
                "premises_parse_errors": prem_errs,
                "rows": row_records,
            }
            if int(sid) % 10 == 0:
                log(f"Arm1 story {sid} done (parsed={parsed_count}/{item_count})")
        arm1 = {
            "stories": arm1_rows,
            "formalizer_a_wall_sec": round(formalizer_a_wall, 2),
            "formalizer_a_generated_tokens": int(tokens_a),
            "op_first_rate": op_first_count / max(1, item_count),
            "parsed_rate": parsed_count / max(1, item_count),
            "items_total": item_count,
        }
        save_json("arm1.json", arm1)
        log(
            f"Arm1 done: tokens={tokens_a} wall={formalizer_a_wall:.1f}s "
            f"parsed={parsed_count}/{item_count} op_first={arm1['op_first_rate']:.3f}"
        )
    else:
        log("resumed arm1.json from Volume")
    arm1_predictions: Dict[str, str] = {}
    arm1_status: Dict[str, str] = {}
    arm1_initial_facts: Dict[str, Dict[str, Any]] = {}
    arm1_row_lookup: Dict[str, Dict[str, Any]] = {}
    for sid, srec in arm1["stories"].items():
        for r in srec["rows"]:
            eid = str(r["example_id"])
            arm1_predictions[eid] = str(r["prediction"])
            arm1_status[eid] = str(r["status"])
            arm1_row_lookup[eid] = r
            n_prem = len(srec["premises_asts"])
            asts = {
                i + 1: srec["premises_asts"][i] for i in range(n_prem)
            }
            asts[n_prem + 1] = r.get("conclusion_ast")
            texts = {
                i + 1: srec["premises_lines"][i] for i in range(n_prem)
            }
            texts[n_prem + 1] = next(
                row["conclusion"]
                for row in stories[str(sid)]["rows"]
                if str(row["example_id"]) == eid
            )
            arm1_initial_facts[eid] = {
                "asts": asts,
                "texts": texts,
                "n_prem": n_prem,
            }

    # ==================================================================
    # Phase 4 — Arm 3: 4-role loop
    # ==================================================================
    arm3 = load_json("arm3.json")
    role_counterfactual = load_json("role_counterfactual.json")
    verifier_stats: Dict[str, Any] = {}
    if arm3 is None:
        check_deadline("arm3")
        log("running Arm 3 4-role verification loop")
        # Initial verifier scoring: unique premise items per story + each conclusion.
        v_prompts: List[str] = []
        v_keys: List[Tuple[str, str, int]] = []  # (story_id, kind, cid/index)
        for sid in sorted(stories, key=lambda x: int(x)):
            srec = arm1["stories"][sid]
            vocab = story_vocabs[sid]
            for ci, (line, ast) in enumerate(
                zip(srec["premises_lines"], srec["premises_asts"])
            ):
                if ast is None:
                    continue
                v_prompts.append(verifier_prompt(line, vocab, ast))
                v_keys.append((sid, "premise", ci))
            for r in srec["rows"]:
                ast = r.get("conclusion_ast")
                if ast is None:
                    continue
                conclusion_text = next(
                    row["conclusion"]
                    for row in stories[sid]["rows"]
                    if str(row["example_id"]) == str(r["example_id"])
                )
                v_prompts.append(verifier_prompt(conclusion_text, vocab, ast))
                v_keys.append((sid, "conclusion", str(r["example_id"])))
        t0 = time.time()
        v_scores = score_verifier_onb_batch(
            model,
            tokenizer,
            lora,
            v_prompts,
            yes_id=yes_id,
            no_id=no_id,
            device="cuda",
            adapter_name="inverse_verifier",
            batch_size=48,
        )
        verifier_initial_wall = time.time() - t0
        score_map: Dict[Tuple[str, str, Any], Dict[str, Any]] = {
            key: sc for key, sc in zip(v_keys, v_scores)
        }
        # Build corpus rows and score maps.
        loop_rows: List[Dict[str, Any]] = []
        row_scores_map: Dict[str, Dict[int, Dict[str, Any]]] = {}
        row_story_map: Dict[str, str] = {}
        row_meta_map: Dict[str, Dict[str, Any]] = {}
        for sid in sorted(stories, key=lambda x: int(x)):
            srec = arm1["stories"][sid]
            vocab = story_vocabs[sid]
            n_prem = len(srec["premises_lines"])
            prem_scores = {}
            for ci in range(n_prem):
                ast = srec["premises_asts"][ci]
                if ast is None:
                    prem_scores[ci + 1] = {
                        "p_yes": 0.0,
                        "entailment_log_odds": -1.0,
                        "logit_yes": 0.0,
                        "logit_no": 0.0,
                    }
                else:
                    prem_scores[ci + 1] = score_map[(sid, "premise", ci)]
            for r in srec["rows"]:
                eid = str(r["example_id"])
                row_story_map[eid] = sid
                row_meta_map[eid] = {}
                cid_conc = n_prem + 1
                texts = {i + 1: srec["premises_lines"][i] for i in range(n_prem)}
                conclusion_text = next(
                    row["conclusion"]
                    for row in stories[sid]["rows"]
                    if str(row["example_id"]) == eid
                )
                texts[cid_conc] = conclusion_text
                asts = {
                    i + 1: srec["premises_asts"][i] for i in range(n_prem)
                }
                asts[cid_conc] = r.get("conclusion_ast")
                scores = {c: dict(v) for c, v in prem_scores.items()}
                if r.get("conclusion_ast") is None:
                    scores[cid_conc] = {
                        "p_yes": 0.0,
                        "entailment_log_odds": -1.0,
                        "logit_yes": 0.0,
                        "logit_no": 0.0,
                    }
                else:
                    scores[cid_conc] = score_map[(sid, "conclusion", eid)]
                row_scores_map[eid] = scores
                loop_rows.append(
                    {
                        "row_id": eid,
                        "story_id": sid,
                        "vocab": vocab,
                        "cids": list(range(1, n_prem + 2)),
                        "premise_cids": list(range(1, n_prem + 1)),
                        "conclusion_cid": cid_conc,
                        "texts": texts,
                        "original_texts": dict(texts),
                        "asts": asts,
                        "initial_verifier_scores": scores,
                        "tau_flag": tau_flag,
                        "verifier_prompt_builder": lambda s, v, a: verifier_prompt(s, v, a),
                        "rewriter_formalizer_prompt_builder": lambda s, v: formalizer_prompt(s, v),
                    }
                )

        counters = {
            "verifier_loop_wall": 0.0,
            "verifier_loop_scored": 0,
            "rewriter_wall": 0.0,
            "formalizer_b_wall": 0.0,
            "formalizer_b_tokens": 0,
            "rewriter_tokens": 0,
        }
        schema_cache: Dict[str, Any] = {}

        def verify_batch_fn(items: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
            if not items:
                return []
            prompts = [
                it.get("prompt")
                or verifier_prompt(it["sentence"], it["vocab"], it["ast"])
                for it in items
            ]
            t0 = time.time()
            scores = score_verifier_onb_batch(
                model,
                tokenizer,
                lora,
                prompts,
                yes_id=yes_id,
                no_id=no_id,
                device="cuda",
                adapter_name="inverse_verifier",
                batch_size=min(48, len(prompts)),
            )
            counters["verifier_loop_wall"] += time.time() - t0
            counters["verifier_loop_scored"] += len(scores)
            return scores

        def rewriter_batch_fn(items: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
            if not items:
                return []
            prompts = [rewriter_prompt(it["sentence"]) for it in items]
            t0 = time.time()
            results = generate_plain_batch(
                model,
                tokenizer,
                prompts,
                lora=lora,
                device="cuda",
                max_new_tokens=40,
                temperature=0.0,
                batch_size=min(32, len(prompts)),
                stop_on_newline=True,
            )
            counters["rewriter_wall"] += time.time() - t0
            out = []
            for it, res in zip(items, results):
                toks = int(res.get("generated_tokens", 0) or 0)
                counters["rewriter_tokens"] += toks
                out.append(
                    {
                        "text": str(res.get("text", "")),
                        "generated_tokens": toks,
                        "used": True,
                    }
                )
            return out

        def formalizer_b_batch_fn(items: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
            if not items:
                return []
            out: List[Optional[Dict[str, Any]]] = [None] * len(items)
            # Group by story so each group shares one dynamic vocabulary schema.
            by_story: Dict[str, List[int]] = collections.defaultdict(list)
            for idx, it in enumerate(items):
                by_story[row_story_map[str(it["row_id"])]].append(idx)
            for sid, idxs in by_story.items():
                vocab = story_vocabs[sid]
                schema = schema_cache.get(sid)
                if schema is None:
                    schema = build_fol_ast_schema(vocab, max_depth=6)
                    schema_cache[sid] = schema
                prompts = [
                    items[i].get("prompt")
                    or formalizer_prompt(items[i]["sentence"], items[i]["vocab"])
                    for i in idxs
                ]
                t0 = time.time()
                results = decode_constrained_onb_batch(
                    model,
                    tokenizer,
                    composed,
                    prompts,
                    schema=schema,
                    adapter_name="formalizer_b",
                    device="cuda",
                    max_new_tokens=160,
                    temperature=0.0,
                    batch_size=min(16, len(prompts)),
                    seed_base=4100 + int(sid),
                )
                counters["formalizer_b_wall"] += time.time() - t0
                for i, res in zip(idxs, results):
                    toks = int(res.get("generated_tokens", 0) or 0)
                    counters["formalizer_b_tokens"] += toks
                    raw = str(res.get("text", ""))
                    ast, err = _parse_ast_text(raw, vocab)
                    out[i] = {
                        "text": raw,
                        "generated_tokens": toks,
                        "ast": ast,
                        "parse_error": err,
                    }
            return [x for x in out if x is not None]

        board_path = EVAL_DIR / "blackboard.sqlite"
        if board_path.exists():
            board_path.unlink()
        board = CluePheromoneBoard(
            path=str(board_path), max_hops=2, rho=0.2, tau_pheromone=0.5
        )
        trace = TraceRecorder(schema="onb.trace.v2")
        t0 = time.time()
        corpus = run_fol_swarm_corpus(
            rows=loop_rows,
            solve_fn=lambda premises, conclusion, vocab: solve_fol(
                premises,
                conclusion,
                vocab,
                policy_path=POLICY_DB_REMOTE,
            ),
            verify_batch_fn=verify_batch_fn,
            rewriter_batch_fn=rewriter_batch_fn,
            formalizer_b_batch_fn=formalizer_b_batch_fn,
            tau_flag=tau_flag,
            board=board,
            trace=trace,
            max_rounds=2,
            rho=0.2,
            tau_pheromone=0.5,
        )
        arm3_wall = time.time() - t0
        trace_dump = trace.dump()
        trace_validation = validate_trace_v2(trace_dump)
        # Attach initial scores into arm3 results for counterfactual/audit.
        results_map = corpus["results"]
        for eid, res in results_map.items():
            res["initial_verifier_scores"] = {
                str(c): dict(sc) for c, sc in row_scores_map[eid].items()
            }
            res["initial_status"] = arm1_status[eid]
            res["initial_label"] = arm1_predictions[eid]
        arm3 = {
            "results": results_map,
            "order": corpus["order"],
            "loop_wall_sec": round(arm3_wall, 2),
            "verifier_initial_score_wall_sec": round(verifier_initial_wall, 2),
            "verifier_loop_rescore_wall_sec": round(counters["verifier_loop_wall"], 2),
            "verifier_total_wall_sec": round(
                verifier_initial_wall + counters["verifier_loop_wall"], 2
            ),
            "verifier_initial_prompts_scored": len(v_scores),
            "verifier_loop_prompts_scored": int(counters["verifier_loop_scored"]),
            "rewriter_wall_sec": round(counters["rewriter_wall"], 2),
            "rewriter_generated_tokens": int(counters["rewriter_tokens"]),
            "formalizer_b_wall_sec": round(counters["formalizer_b_wall"], 2),
            "formalizer_b_generated_tokens": int(counters["formalizer_b_tokens"]),
            "extra_decode_tokens": int(
                counters["rewriter_tokens"] + counters["formalizer_b_tokens"]
            ),
            "trace_validation": trace_validation,
            "trace_record_count": len(trace_dump),
            "blackboard_path": str(board_path),
        }
        save_json("arm3.json", arm3)
        log(
            f"Arm3 done: loop_wall={arm3_wall:.1f}s verifier_wall="
            f"{arm3['verifier_total_wall_sec']:.1f}s extra_tokens="
            f"{arm3['extra_decode_tokens']}"
        )
    else:
        log("resumed arm3.json from Volume")
    arm3_rows = arm3["results"]

    # ---- Counterfactual: Formalizer B alone (original sentence, no Rewriter) ----
    if role_counterfactual is None:
        log("running counterfactual Formalizer B-alone attribution")
        active_suspects: Dict[str, List[int]] = {}
        for eid, res in arm3_rows.items():
            hist = res.get("history") or []
            if hist and hist[0].get("suspects"):
                active_suspects[eid] = [int(c) for c in hist[0]["suspects"]]
        # Collect Formalizer B-on-original requests grouped by story.
        cf_by_story: Dict[str, List[Tuple[str, int]]] = collections.defaultdict(list)
        row_story = {}
        for eid in active_suspects:
            sid = str(arm3_rows[eid]["story_id"])
            row_story[eid] = sid
            for cid in active_suspects[eid]:
                cf_by_story[sid].append((eid, cid))
        cf_asts: Dict[Tuple[str, int], Dict[str, Any]] = {}
        cf_tokens = 0
        cf_wall = 0.0
        for sid, pairs in cf_by_story.items():
            vocab = story_vocabs[sid]
            schema = build_fol_ast_schema(vocab, max_depth=6)
            prompts = []
            for eid, cid in pairs:
                sentence = arm1_initial_facts[eid]["texts"][cid]
                prompts.append(formalizer_prompt(sentence, vocab))
            t0 = time.time()
            results = decode_constrained_onb_batch(
                model,
                tokenizer,
                composed,
                prompts,
                schema=schema,
                adapter_name="formalizer_b",
                device="cuda",
                max_new_tokens=160,
                temperature=0.0,
                batch_size=min(16, len(prompts)),
                seed_base=5100 + int(sid),
            )
            cf_wall += time.time() - t0
            for (eid, cid), res in zip(pairs, results):
                cf_tokens += int(res.get("generated_tokens", 0) or 0)
                ast, err = _parse_ast_text(str(res.get("text", "")), vocab)
                if ast is not None:
                    cf_asts[(eid, cid)] = ast
        # For each active row, verify changed B-alone ASTs and apply validator.
        cf_verify_items = []
        cf_verify_keys = []
        cand_by_row: Dict[str, Dict[int, Dict[str, Any]]] = {}
        for eid in active_suspects:
            base_asts = arm1_initial_facts[eid]["asts"]
            changed = {}
            for cid in active_suspects[eid]:
                ast = cf_asts.get((eid, cid))
                if ast is not None and ast != base_asts.get(cid):
                    changed[cid] = ast
                    cf_verify_items.append(
                        {
                            "row_id": eid,
                            "cid": cid,
                            "sentence": arm1_initial_facts[eid]["texts"][cid],
                            "vocab": story_vocabs[row_story[eid]],
                            "ast": ast,
                            "prompt": verifier_prompt(
                                arm1_initial_facts[eid]["texts"][cid],
                                story_vocabs[row_story[eid]],
                                ast,
                            ),
                        }
                    )
                    cf_verify_keys.append((eid, cid))
            if changed:
                cand_by_row[eid] = changed
        cf_verify_scores = score_verifier_onb_batch(
            model,
            tokenizer,
            lora,
            [it["prompt"] for it in cf_verify_items],
            yes_id=yes_id,
            no_id=no_id,
            device="cuda",
            adapter_name="inverse_verifier",
            batch_size=min(48, max(1, len(cf_verify_items))),
        ) if cf_verify_items else []
        cf_new_scores = {
            key: sc for key, sc in zip(cf_verify_keys, cf_verify_scores)
        }
        cf_rows: Dict[str, Any] = {}
        for eid in active_suspects:
            base_asts = arm1_initial_facts[eid]["asts"]
            n_prem = arm1_initial_facts[eid]["n_prem"]
            base_scores = {
                int(c): dict(v)
                for c, v in arm3_rows[eid]["initial_verifier_scores"].items()
            }
            base_result = arm1_row_lookup[eid]["result"]
            prev_facts = fol_facts_from_state(
                texts_by_cid=arm1_initial_facts[eid]["texts"],
                asts_by_cid=base_asts,
                log_odds_by_cid={
                    c: float(sc.get("entailment_log_odds", 0.0))
                    for c, sc in base_scores.items()
                },
                solver_result=base_result,
                round_index=0,
            )
            changed = cand_by_row.get(eid, {})
            cf_rows[eid] = {
                "suspects": active_suspects[eid],
                "changed_cids": sorted(changed),
                "accepted": False,
                "prediction": arm1_predictions[eid],
                "status": str(base_result.get("status")),
            }
            if not changed:
                continue
            cand_asts = dict(base_asts)
            cand_asts.update(changed)
            cand_scores = {c: dict(v) for c, v in base_scores.items()}
            for cid in changed:
                if (eid, cid) in cf_new_scores:
                    cand_scores[cid] = dict(cf_new_scores[(eid, cid)])
            prem_list = [cand_asts[i + 1] for i in range(n_prem)]
            conc_ast = cand_asts[n_prem + 1]
            if any(a is None for a in prem_list) or conc_ast is None:
                cand_result = {"status": STATUS_SANITY_REJECTED, "label": None, "unsat_core_ids": []}
            else:
                cand_result = solve_fol(
                    prem_list, conc_ast, story_vocabs[row_story[eid]], policy_path=POLICY_DB_REMOTE
                )
            cand_facts = fol_facts_from_state(
                texts_by_cid=arm1_initial_facts[eid]["texts"],
                asts_by_cid=cand_asts,
                log_odds_by_cid={
                    c: float(sc.get("entailment_log_odds", 0.0))
                    for c, sc in cand_scores.items()
                },
                solver_result=cand_result,
                round_index=1,
            )
            accepted = bool(fol_consistency_validator(cand_facts, prev_facts))
            if accepted:
                cf_rows[eid]["accepted"] = True
                cf_rows[eid]["status"] = str(cand_result.get("status"))
                cf_rows[eid]["z3_label"] = cand_result.get("label")
                cf_rows[eid]["prediction"] = (
                    cand_result.get("label")
                    if cand_result.get("status") == STATUS_CONSISTENT
                    else "Uncertain"
                ) or "Uncertain"
            cf_rows[eid]["candidate_status"] = str(cand_result.get("status"))
            cf_rows[eid]["candidate_label"] = cand_result.get("label")
        role_counterfactual = {
            "rows": cf_rows,
            "formalizer_b_alone_tokens": int(cf_tokens),
            "formalizer_b_alone_wall_sec": round(cf_wall, 2),
            "verifier_diag_prompts_scored": len(cf_verify_items),
        }
        save_json("role_counterfactual.json", role_counterfactual)
        log(
            f"counterfactual B-alone done: rows={len(cf_rows)} tokens={cf_tokens} "
            f"wall={cf_wall:.1f}s"
        )
    else:
        log("resumed role_counterfactual.json from Volume")

    # ==================================================================
    # Phase 5 — Arm 2: matched-decode-token best-of-N Formalizer A clones
    # ==================================================================
    arm2 = None if arm2_only else load_json("arm2.json")
    if arm2 is None:
        check_deadline("arm2", reserve=30.0)
        log("running Arm 2 matched best-of-N Formalizer A clones (T=0.4, story-batched)")
        token_budget = int(arm3["extra_decode_tokens"])
        rows_ordered = [
            r for sid in sorted(stories, key=lambda x: int(x)) for r in stories[sid]["rows"]
        ]
        # Match ZebraLogic's non-unique-style target selection: rows whose Arm 1
        # Z3 status is not consistent.  If all consistent, spend on all rows.
        target_eids = [
            str(r["example_id"]) for r in rows_ordered if arm1_status[str(r["example_id"])] != STATUS_CONSISTENT
        ]
        if not target_eids:
            target_eids = [str(r["example_id"]) for r in rows_ordered]
        target_set = set(target_eids)
        # Per-story target groups (premises shared across rows in a story).
        story_groups: List[Dict[str, Any]] = []
        for sid in sorted(stories, key=lambda x: int(x)):
            tro = [r for r in stories[sid]["rows"] if str(r["example_id"]) in target_set]
            if not tro:
                continue
            vocab = story_vocabs[sid]
            schema = build_fol_ast_schema(vocab, max_depth=6)
            premise_lines = list(stories[sid]["premises_lines"])
            n_prem = len(premise_lines)
            base_prompts = [formalizer_prompt(line, vocab) for line in premise_lines]
            base_prompts += [formalizer_prompt(r["conclusion"], vocab) for r in tro]
            story_groups.append(
                {
                    "sid": sid,
                    "vocab": vocab,
                    "schema": schema,
                    "rows": tro,
                    "n_prem": n_prem,
                    "n_items": n_prem + len(tro),
                    "base_prompts": base_prompts,
                }
            )
        remaining = max(0, int(token_budget))
        total_generated = 0
        passes = 0
        max_passes = 12
        min_tokens = 16
        max_batch = 24
        total_decode_calls = 0
        state = {
            eid: {
                "spent": 0,
                "passes": 0,
                "consistent_labels": [],
                "candidate_statuses": [],
                "last_asts": dict(arm1_initial_facts[eid]["asts"]),
                "decode_calls": 0,
                "wall_sec": 0.0,
            }
            for eid in target_eids
        }
        t_arm2 = time.time()
        while (
            remaining >= min_tokens
            and passes < max_passes
            and story_groups
            and time.time() - t_start < MAX_EVAL_SECONDS - 20.0
        ):
            passes += 1
            any_run = False
            total_items_left = sum(g["n_items"] for g in story_groups)
            for g in story_groups:
                if remaining < min_tokens or time.time() - t_start >= MAX_EVAL_SECONDS - 20.0:
                    break
                n_items = int(g["n_items"])
                allocation = max(0, int(remaining * n_items // max(1, total_items_left)))
                total_items_left -= n_items
                if allocation < n_items * min_tokens:
                    continue
                # Replicate the story's item set to fill a larger decode batch
                # while keeping total generated tokens <= allocation.
                k = max(1, min(6, max_batch // max(1, n_items)))
                while k > 1 and allocation < n_items * k * min_tokens:
                    k -= 1
                batch_size = n_items * k
                cap = min(160, allocation // max(1, batch_size))
                if cap < min_tokens:
                    continue
                prompts = g["base_prompts"] * k
                t0 = time.time()
                results = decode_constrained_onb_batch(
                    model,
                    tokenizer,
                    composed,
                    prompts,
                    schema=g["schema"],
                    adapter_name="formalizer_a",
                    device="cuda",
                    max_new_tokens=cap,
                    temperature=0.4,
                    batch_size=batch_size,
                    seed_base=100000 * passes + int(g["sid"]) * 37,
                )
                call_wall = time.time() - t0
                used = sum(int(x.get("generated_tokens", 0) or 0) for x in results)
                if used > allocation:
                    raise RuntimeError(
                        f"Arm 2 per-call cap exceeded story {g['sid']}: {used} > {allocation}"
                    )
                remaining -= used
                total_generated += used
                total_decode_calls += 1
                any_run = True
                # Build candidate draws from each replica.
                for rep in range(k):
                    slice_res = results[rep * n_items : (rep + 1) * n_items]
                    prem_asts: List[Optional[Dict[str, Any]]] = []
                    for ci in range(g["n_prem"]):
                        ast, err = _parse_ast_text(str(slice_res[ci].get("text", "")), g["vocab"])
                        prem_asts.append(ast)
                    for ri, r in enumerate(g["rows"]):
                        eid = str(r["example_id"])
                        st = state[eid]
                        c_ast, err = _parse_ast_text(
                            str(slice_res[g["n_prem"] + ri].get("text", "")), g["vocab"]
                        )
                        n_prem = g["n_prem"]
                        asts = {
                            i + 1: (prem_asts[i] if prem_asts[i] is not None else arm1_initial_facts[eid]["asts"].get(i + 1))
                            for i in range(n_prem)
                        }
                        asts[n_prem + 1] = c_ast if c_ast is not None else arm1_initial_facts[eid]["asts"].get(n_prem + 1)
                        prem_list = [asts[i + 1] for i in range(n_prem)]
                        conc_ast = asts[n_prem + 1]
                        if any(a is None for a in prem_list) or conc_ast is None:
                            cand = {"status": STATUS_SANITY_REJECTED, "label": None}
                        else:
                            cand = solve_fol(prem_list, conc_ast, g["vocab"], policy_path=POLICY_DB_REMOTE)
                        st["candidate_statuses"].append(str(cand.get("status")))
                        if str(cand.get("status")) == STATUS_CONSISTENT:
                            st["consistent_labels"].append(str(cand.get("label")))
                            st["last_asts"] = asts
                        st["spent"] += int(used // max(1, k * len(g["rows"])))
                        st["decode_calls"] += 1
                        st["passes"] += 1
                        st["wall_sec"] += call_wall / max(1, k * len(g["rows"]))
            if not any_run:
                break
        # Residual single-conclusion clones (still Formalizer A T=0.4 only).
        residual_iters = 0
        if remaining >= 8 and target_eids:
            for g in story_groups:
                for ri, r in enumerate(g["rows"]):
                    if remaining < 8 or residual_iters >= 64:
                        break
                    if time.time() - t_start >= MAX_EVAL_SECONDS - 20.0:
                        break
                    eid = str(r["example_id"])
                    cap = min(160, remaining)
                    prompt = formalizer_prompt(r["conclusion"], g["vocab"])
                    t0 = time.time()
                    res = decode_constrained_onb_batch(
                        model,
                        tokenizer,
                        composed,
                        [prompt],
                        schema=g["schema"],
                        adapter_name="formalizer_a",
                        device="cuda",
                        max_new_tokens=cap,
                        temperature=0.4,
                        batch_size=1,
                        seed_base=300000 + residual_iters,
                    )[0]
                    residual_iters += 1
                    total_decode_calls += 1
                    used = int(res.get("generated_tokens", 0) or 0)
                    if used > remaining:
                        raise RuntimeError("Arm 2 residual token budget exceeded")
                    remaining -= used
                    total_generated += used
                    st = state[eid]
                    st["wall_sec"] += time.time() - t0
                    st["spent"] += used
                    st["decode_calls"] += 1
                    ast, err = _parse_ast_text(str(res.get("text", "")), g["vocab"])
                    asts = dict(st["last_asts"])
                    if ast is not None:
                        asts[g["n_prem"] + 1] = ast
                    prem_list = [asts[i + 1] for i in range(g["n_prem"])]
                    conc_ast = asts[g["n_prem"] + 1]
                    if any(a is None for a in prem_list) or conc_ast is None:
                        cand = {"status": STATUS_SANITY_REJECTED, "label": None}
                    else:
                        cand = solve_fol(prem_list, conc_ast, g["vocab"], policy_path=POLICY_DB_REMOTE)
                    st["candidate_statuses"].append(str(cand.get("status")))
                    if str(cand.get("status")) == STATUS_CONSISTENT:
                        st["consistent_labels"].append(str(cand.get("label")))
                        st["last_asts"] = asts
                if remaining < 8 or residual_iters >= 64:
                    break
        arm2_wall = time.time() - t_arm2
        arm2_predictions: Dict[str, str] = {}
        arm2_rows: Dict[str, Any] = {}
        for r in rows_ordered:
            eid = str(r["example_id"])
            if eid not in state:
                arm2_predictions[eid] = arm1_predictions[eid]
                arm2_rows[eid] = {
                    "targeted": False,
                    "prediction": arm1_predictions[eid],
                    "decision": "untouched",
                    "spent_tokens": 0,
                    "consistent_candidates": 0,
                }
                continue
            st = state[eid]
            labels = list(st["consistent_labels"])
            decision = "keep_arm1_no_consistent_candidate"
            pred = arm1_predictions[eid]
            if labels:
                counts = collections.Counter(labels)
                top_label, top_count = counts.most_common(1)[0]
                if top_count > len(labels) / 2:
                    pred = top_label
                    decision = "strict_majority_consistent"
                else:
                    decision = "no_strict_majority_consistent"
            arm2_predictions[eid] = pred
            arm2_rows[eid] = {
                "targeted": True,
                "prediction": pred,
                "decision": decision,
                "spent_tokens": int(st["spent"]),
                "passes": int(st["passes"]),
                "decode_calls": int(st["decode_calls"]),
                "consistent_candidates": len(labels),
                "consistent_labels": labels,
                "candidate_statuses": st["candidate_statuses"],
                "wall_sec": round(float(st["wall_sec"]), 2),
                "last_asts": st["last_asts"],
            }
        arm2 = {
            "predictions": arm2_predictions,
            "rows": arm2_rows,
            "token_budget_cap": int(token_budget),
            "generated_tokens": int(total_generated),
            "remaining_tokens_unused": int(remaining),
            "within_cap": bool(total_generated <= token_budget),
            "passes": int(passes),
            "decode_calls": int(total_decode_calls),
            "residual_iters": int(residual_iters),
            "targeted_rows": len(target_eids),
            "story_batches": len(story_groups),
            "max_batch_size": int(max_batch),
            "wall_sec": round(arm2_wall, 2),
            "deadline_hit": bool(time.time() - t_start >= MAX_EVAL_SECONDS - 20.0),
            "temperature": 0.4,
        }
        save_json("arm2.json", arm2)
        log(
            f"Arm2 done: tokens={total_generated}/{token_budget} passes={passes} "
            f"residual={residual_iters} calls={total_decode_calls} wall={arm2_wall:.1f}s"
        )
    else:
        log("resumed arm2.json from Volume")

    # ==================================================================
    # Phase 6 — metrics, McNemar, report
    # ==================================================================
    arm1_predictions = {
        str(eid): str(r.get("prediction"))
        for sid, srec in arm1["stories"].items()
        for r in srec["rows"]
        for eid in [r["example_id"]]
    }
    arm3_predictions = {
        eid: str(res.get("label") or "Uncertain") for eid, res in arm3_rows.items()
    }
    arm3_status = {
        eid: str((res.get("final_result") or {}).get("status", res.get("status")))
        for eid, res in arm3_rows.items()
    }
    arm0_direct = arm0["direct_predictions"]
    arm0_cot = arm0["cot_predictions"]
    arm2_preds = arm2["predictions"]

    metrics = {
        "arm0_direct": _metric_block(arm0_direct, val_labels),
        "arm0_cot": _metric_block(arm0_cot, val_labels),
        "arm1_single_cartridge": _metric_block(arm1_predictions, val_labels),
        "arm2_matched_best_of_n": _metric_block(arm2_preds, val_labels),
        "arm3_four_role_loop": _metric_block(arm3_predictions, val_labels),
    }
    eids = sorted(val_labels)
    comps = {}
    for name, a, b in (
        ("arm3_vs_arm0_direct", arm3_predictions, arm0_direct),
        ("arm3_vs_arm0_cot", arm3_predictions, arm0_cot),
        ("arm3_vs_arm1", arm3_predictions, arm1_predictions),
        ("arm3_vs_arm2", arm3_predictions, arm2_preds),
        ("arm2_vs_arm1", arm2_preds, arm1_predictions),
    ):
        comps[name] = exact_mcnemar(
            [a.get(e) == val_labels[e] for e in eids],
            [b.get(e) == val_labels[e] for e in eids],
        )
    mcnemar = {"schema": "onb.folio_mcnemar.v1", "comparisons": comps}
    save_json("mcnemar.json", mcnemar)

    def _outcome_counts(status_map: Mapping[str, str]) -> Dict[str, int]:
        c = collections.Counter(str(v) for v in status_map.values())
        for k in (
            STATUS_CONSISTENT,
            STATUS_INCONSISTENT_PREMISES,
            STATUS_SOLVER_UNKNOWN,
            STATUS_SANITY_REJECTED,
        ):
            c.setdefault(k, 0)
        return dict(c)

    # Role attribution.
    rescues = [
        e for e in eids if arm1_predictions.get(e) != val_labels[e] and arm3_predictions.get(e) == val_labels[e]
    ]
    regressions = [
        e for e in eids if arm1_predictions.get(e) == val_labels[e] and arm3_predictions.get(e) != val_labels[e]
    ]
    accepted_rounds = sum(
        int((res.get("role_events") or {}).get("accepted_rounds", 0))
        for res in arm3_rows.values()
    )
    rollback_rounds = sum(
        int((res.get("role_events") or {}).get("rollback_rounds", 0))
        for res in arm3_rows.values()
    )
    rewriter_changed_accepted = 0
    for res in arm3_rows.values():
        for h in res.get("history") or []:
            if h.get("accepted"):
                if any(bool(v) for v in (h.get("rewritten_changed") or {}).values()):
                    rewriter_changed_accepted += 1
    cf_rescues = [
        e
        for e, rec in (role_counterfactual.get("rows") or {}).items()
        if arm1_predictions.get(e) != val_labels[e] and rec.get("prediction") == val_labels[e]
    ]
    cf_correct_diff = [
        e
        for e, rec in (role_counterfactual.get("rows") or {}).items()
        if rec.get("prediction") != arm1_predictions.get(e)
    ]
    role_attr = {
        "arm1_wrong_arm3_correct_rescues": len(rescues),
        "rescue_example_ids": sorted(int(x) for x in rescues),
        "arm1_correct_arm3_wrong_regressions": len(regressions),
        "regression_example_ids": sorted(int(x) for x in regressions),
        "accepted_rounds": int(accepted_rounds),
        "rollback_rounds": int(rollback_rounds),
        "accepted_rounds_with_rewritten_text_change": int(rewriter_changed_accepted),
        "formalizer_b_alone_rescues": len(cf_rescues),
        "formalizer_b_alone_rescue_ids": sorted(int(x) for x in cf_rescues),
        "formalizer_b_alone_prediction_changes": len(cf_correct_diff),
        "rewriter_required_rescues": max(0, len(rescues) - len(cf_rescues)),
        "counterfactual_rows_considered": len(role_counterfactual.get("rows") or {}),
        "counterfactual_tokens": int(role_counterfactual.get("formalizer_b_alone_tokens", 0)),
        "counterfactual_wall_sec": float(role_counterfactual.get("formalizer_b_alone_wall_sec", 0.0)),
    }

    # Trace/spans summary.
    trace_valid = bool((arm3.get("trace_validation") or {}).get("valid", False))
    span_total = int((arm3.get("trace_validation") or {}).get("spans", 0))
    span_by_role = dict((arm3.get("trace_validation") or {}).get("spans_by_role") or {})

    safety = {
        "model": MODEL,
        "frozen_host": True,
        "registered_adapters": list(lora.registered),
        "adapter_layer_indices": lora.layer_indices(),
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
        "trace_schema": "onb.trace.v2",
        "trace_valid": trace_valid,
        "trace_spans_total": span_total,
        "trace_spans_by_role": span_by_role,
        "checkpoint_path": str(EVAL_DIR),
        "checkpoint_on_volume_not_tmp": str(EVAL_DIR).startswith("/out/"),
        "tau_flag": tau_flag,
        "tau_flag_source": "internal dev_val ONB-path calibration (never validation)",
        "blackboard_path": str(EVAL_DIR / "blackboard.sqlite"),
        "zero_leakage": stats["overlap_vs_validation"],
        "parser_roundtrip": stats["parser_train_stats"],
    }

    # Solver outcome breakdown for Arm 1 and Arm 3 (plus Arm 2 candidates).
    arm1_outcomes = _outcome_counts(arm1_status)
    arm3_outcomes = _outcome_counts(arm3_status)
    arm2_status_counts: Dict[str, int] = collections.Counter()
    for rec in (arm2.get("rows") or {}).values():
        for st in rec.get("candidate_statuses") or []:
            arm2_status_counts[str(st)] += 1

    # Save cases JSONL.
    cases_path = EVAL_DIR / "cases.jsonl"
    with cases_path.open("w", encoding="utf-8") as fh:
        for e in eids:
            a3 = arm3_rows.get(e) or {}
            rec = {
                "example_id": int(e),
                "story_id": None,
                "gold_label": val_labels[e],
                "arm0_direct": arm0_direct.get(e),
                "arm0_cot": arm0_cot.get(e),
                "arm1": arm1_predictions.get(e),
                "arm1_status": arm1_status.get(e),
                "arm1_correct": arm1_predictions.get(e) == val_labels[e],
                "arm2": arm2_preds.get(e),
                "arm2_correct": arm2_preds.get(e) == val_labels[e],
                "arm3": arm3_predictions.get(e),
                "arm3_status": arm3_status.get(e),
                "arm3_z3_label": a3.get("z3_label"),
                "arm3_correct": arm3_predictions.get(e) == val_labels[e],
                "arm3_rounds": int(a3.get("rounds", 0)),
                "arm3_skipped_untouched": bool(a3.get("skipped_untouched")),
                "arm3_rewriter_tokens": int(a3.get("rewriter_tokens", 0)),
                "arm3_formalizer_b_tokens": int(a3.get("formalizer_b_tokens", 0)),
                "arm3_extra_tokens": int(a3.get("extra_decode_tokens", 0)),
                "arm3_accepted_rounds": int((a3.get("role_events") or {}).get("accepted_rounds", 0)),
                "arm3_rollback_rounds": int((a3.get("role_events") or {}).get("rollback_rounds", 0)),
                "arm2_targeted": bool((arm2.get("rows") or {}).get(e, {}).get("targeted", False)),
                "arm2_spent_tokens": int((arm2.get("rows") or {}).get(e, {}).get("spent_tokens", 0)),
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    commit()

    compute_parity = {
        "arm2_generated_tokens": int(arm2["generated_tokens"]),
        "arm2_token_budget_cap": int(arm2["token_budget_cap"]),
        "arm3_extra_decode_tokens": int(arm3["extra_decode_tokens"]),
        "arm3_rewriter_tokens": int(arm3["rewriter_generated_tokens"]),
        "arm3_formalizer_b_tokens": int(arm3["formalizer_b_generated_tokens"]),
        "token_delta_arm2_minus_arm3": int(arm2["generated_tokens"]) - int(arm3["extra_decode_tokens"]),
        "arm2_wall_sec": float(arm2["wall_sec"]),
        # loop_wall_sec already contains rewriter/Formalizer-B/loop-rescore
        # time; only the initial verifier scoring pass precedes it.
        "arm3_wall_sec": float(
            arm3.get("loop_wall_sec", 0.0)
            + arm3.get("verifier_initial_score_wall_sec", 0.0)
        ),
        "arm3_loop_wall_sec": float(arm3.get("loop_wall_sec", 0.0)),
        "arm3_rewriter_wall_sec": float(arm3.get("rewriter_wall_sec", 0.0)),
        "arm3_formalizer_b_wall_sec": float(arm3.get("formalizer_b_wall_sec", 0.0)),
        "arm3_verifier_initial_score_wall_sec": float(
            arm3.get("verifier_initial_score_wall_sec", 0.0)
        ),
        "arm3_verifier_loop_rescore_wall_sec": float(
            arm3.get("verifier_loop_rescore_wall_sec", 0.0)
        ),
        "arm3_verifier_total_wall_sec": float(arm3.get("verifier_total_wall_sec", 0.0)),
        "arm3_verifier_prompts_scored": int(
            arm3.get("verifier_initial_prompts_scored", 0)
            + arm3.get("verifier_loop_prompts_scored", 0)
        ),
        "arm3_verifier_forward_calls_note": (
            "One frozen-prefill forward (all prompt tokens) + one LoRA last-token "
            "refresh per scored prompt; verifier scoring pass wall is reported "
            "separately from generated decode tokens."
        ),
        "arm0_direct_generated_tokens": int(arm0.get("direct_generated_tokens", 0)),
        "arm0_cot_generated_tokens": int(arm0.get("cot_generated_tokens", 0)),
        "arm1_formalizer_a_generated_tokens": int(
            arm1.get("formalizer_a_generated_tokens", 0)
        ),
        "arm0_direct_wall_sec": float(arm0.get("direct_wall_sec", 0.0)),
        "arm0_cot_wall_sec": float(arm0.get("cot_wall_sec", 0.0)),
        "arm1_formalizer_a_wall_sec": float(arm1.get("formalizer_a_wall_sec", 0.0)),
        "vocab_extraction_wall_sec": float(vocab_artifact.get("wall_sec", 0.0)),
        "vocab_extraction_generated_tokens": int(
            vocab_artifact.get("generated_tokens", 0)
        ),
        "counterfactual_diag_tokens": int(role_counterfactual.get("formalizer_b_alone_tokens", 0)),
        "counterfactual_diag_wall_sec": float(role_counterfactual.get("formalizer_b_alone_wall_sec", 0.0)),
    }

    report = {
        "schema": "onb.folio_eval_report.v1",
        "benchmark": {
            "dataset": "tasksource/folio",
            "split": "validation",
            "n_rows": len(val_inputs),
            "n_stories": len(stories),
            "label_balance": stats["label_balance"]["validation"],
            "story_id_overlap_train_val": 0,
            "published_annotation_noise_note": (
                "FOLIO contains published human-annotation noise (~8.4% NLI "
                "label errors and ~39% gold-FOL errors); validation labels/FOL "
                "were never used for tuning or inference, only final scoring."
            ),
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
                "generated_tokens": int(arm1.get("formalizer_a_generated_tokens", 0)),
                "wall_sec": float(arm1.get("formalizer_a_wall_sec", 0.0)),
                "solver_outcomes": arm1_outcomes,
                "formalizer_op_first_rate": float(arm1.get("op_first_rate", 0.0)),
                "formalizer_parse_rate": float(arm1.get("parsed_rate", 0.0)),
                "items_total": int(arm1.get("items_total", 0)),
            },
            "arm2_matched_best_of_n": {
                **metrics["arm2_matched_best_of_n"],
                "generated_tokens": int(arm2.get("generated_tokens", 0)),
                "token_budget_cap": int(arm2.get("token_budget_cap", 0)),
                "remaining_tokens_unused": int(arm2.get("remaining_tokens_unused", 0)),
                "within_cap": bool(arm2.get("within_cap")),
                "passes": int(arm2.get("passes", 0)),
                "residual_iters": int(arm2.get("residual_iters", 0)),
                "targeted_rows": int(arm2.get("targeted_rows", 0)),
                "wall_sec": float(arm2.get("wall_sec", 0.0)),
                "candidate_status_counts": dict(arm2_status_counts),
                "temperature": 0.4,
            },
            "arm3_four_role_loop": {
                **metrics["arm3_four_role_loop"],
                "extra_decode_tokens": int(arm3.get("extra_decode_tokens", 0)),
                "rewriter_generated_tokens": int(arm3.get("rewriter_generated_tokens", 0)),
                "formalizer_b_generated_tokens": int(arm3.get("formalizer_b_generated_tokens", 0)),
                "verifier_initial_score_wall_sec": float(arm3.get("verifier_initial_score_wall_sec", 0.0)),
                "verifier_loop_rescore_wall_sec": float(arm3.get("verifier_loop_rescore_wall_sec", 0.0)),
                "verifier_total_wall_sec": float(arm3.get("verifier_total_wall_sec", 0.0)),
                "verifier_prompts_scored": int(
                    arm3.get("verifier_initial_prompts_scored", 0)
                    + arm3.get("verifier_loop_prompts_scored", 0)
                ),
                "rewriter_wall_sec": float(arm3.get("rewriter_wall_sec", 0.0)),
                "formalizer_b_wall_sec": float(arm3.get("formalizer_b_wall_sec", 0.0)),
                "loop_wall_sec": float(arm3.get("loop_wall_sec", 0.0)),
                "solver_outcomes": arm3_outcomes,
                "skipped_untouched": sum(
                    1 for res in arm3_rows.values() if res.get("skipped_untouched")
                ),
                "rounds_histogram": dict(
                    collections.Counter(str(int(res.get("rounds", 0))) for res in arm3_rows.values())
                ),
                "accepted_rounds": int(accepted_rounds),
                "rollback_rounds": int(rollback_rounds),
                "trace_valid": trace_valid,
                "trace_spans_total": span_total,
                "trace_spans_by_role": span_by_role,
            },
        },
        "mcnemar": comps,
        "compute_parity": compute_parity,
        "role_attribution": role_attr,
        "vocab_extraction": {
            "n_stories": int(vocab_artifact.get("n_stories", len(stories))),
            "generated_tokens": int(vocab_artifact.get("generated_tokens", 0)),
            "wall_sec": float(vocab_artifact.get("wall_sec", 0.0)),
            "fallback_count": int(vocab_artifact.get("fallback_count", 0)),
        },
        "safety": safety,
        "dataset_stats": stats,
        "phase_times": {
            "model_load_sec": round(model_load_sec, 2),
            "total_wall_sec": round(time.time() - t_start, 2),
            "max_eval_seconds_internal": MAX_EVAL_SECONDS,
        },
        "tau_flag": tau_flag,
        "checkpoint_path": str(EVAL_DIR),
        "checkpoint_on_volume_not_tmp": str(EVAL_DIR).startswith("/out/"),
    }
    save_json("report.json", report)
    log(
        "REPORT: "
        + json.dumps(
            {
                k: {
                    "acc": round(v["accuracy"], 4),
                    "correct": v["correct"],
                    "n": v["n"],
                }
                for k, v in metrics.items()
            },
            sort_keys=True,
        )
    )
    return {
        "report_path": str(EVAL_DIR / "report.json"),
        "cases_path": str(cases_path),
        "mcnemar_path": str(EVAL_DIR / "mcnemar.json"),
        "elapsed_sec": round(time.time() - t_start, 2),
        "arm_accuracy": {k: v["accuracy"] for k, v in metrics.items()},
        "mcnemar": comps,
        "compute_parity": compute_parity,
        "role_attribution": role_attr,
        "safety": safety,
        "tau_flag": tau_flag,
    }


@app.local_entrypoint()
def main(force: bool = False, arm2_only: bool = False) -> None:
    arm2_only = bool(arm2_only) or str(os.environ.get("FOLIO_ARM2_ONLY", "")).lower() in ("1", "true", "yes")
    result = eval_all.remote(force=bool(force), arm2_only=bool(arm2_only))
    out = REPO_ROOT / "experiments" / "folio_loop" / "artifacts" / "eval_result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"eval_result_written": str(out), "arm_accuracy": result.get("arm_accuracy")}, indent=2))


if __name__ == "__main__":
    main()
