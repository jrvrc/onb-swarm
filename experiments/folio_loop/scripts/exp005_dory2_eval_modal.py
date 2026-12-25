#!/usr/bin/env python
"""EXP-005 Step 2: full zero-shot FOLIO evaluation of Dory2.0-4B-BF16.

One all-in-one Modal L4 app with explicit ``/out/folio_loop/exp005/...``
Volume checkpointing and fresh Dory2 caches:

  * Vocab Extractor for all 73 validation stories at k=2 and k=4
    (``enable_thinking=False``, batched constrained decode).
  * Direct zero-shot baseline on all 203 rows at k=2 and k=4
    (``enable_thinking=False``).
  * Zero-shot Formalizer + per-story arity-split/quantifier-scoped XGrammar +
    Z3 3-way entailment on all 580 premise/conclusion items (203 rows) at
    k=2 and k=4; fresh cache per batch, between loop-count switches, and
    between every model call.
  * Thinking/CoT on either all 203 rows (only when the conservative projected
    total spend stays <= $0.35 and the wall cap fits) or the deterministic
    50-row label-stratified subset; k=4 first (required) and k=2 when the
    remaining projected budget permits.

Validation labels are not read until all Vocab/Direct/Formalizer generation is
complete; they are then read to select the deterministic CoT subset (if the
fallback branch is active) and to score every arm.  No LoRA training is used.
"""

from __future__ import annotations

import collections
import gc
import json
import logging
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

MODEL = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
OUT_ROOT = Path("/out/folio_loop/exp005")
EVAL_DIR = OUT_ROOT / "eval"
CHECKPOINT_PATH = OUT_ROOT / "checkpoints" / "exp005_eval_checkpoint.json"
POLICY_PATH = Path("/root/onb-swarm/experiments/folio_loop/policy/folio_policy.db")

MAX_EVAL_SECONDS = 840.0
BATCH_VOCAB = 37
BATCH_FORMALIZER = 48
BATCH_DIRECT = 48
BATCH_COT = 50
VOCAB_MAX_NEW_TOKENS = 128
FORMALIZER_MAX_NEW_TOKENS = 96
DIRECT_MAX_NEW_TOKENS = 8
COT_MAX_NEW_TOKENS = 88
COT_SUBSET_N = 50
COT_SUBSET_SEED = 20261225
# Actual Modal billing for the EXP-005 probe (both probe apps) and 5-row smoke
# before this evaluation app was started (billing report 2026-12-25).
PRIOR_EXP005_SPEND_USD = 0.07888919
# Conservative ceiling for cpu=4, memory=16384, L4 (actual smoke-derived rate
# for cpu=8, memory=24576 was ~$0.000387/s; smaller CPU/RAM is ~$0.000299/s).
PROJECTION_RATE_USD_PER_SEC = 0.00034
TOTAL_CAP_USD = 0.35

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

app = modal.App("onb-swarm-folio-exp005-dory2-eval")


@app.function(
    image=_IMAGE,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=1500,
    volumes={
        "/root/.cache/huggingface": HF_VOLUME,
        "/out": OUT_VOLUME,
    },
)
def evaluate() -> Dict[str, Any]:
    if "/root/onb-swarm" not in sys.path:
        sys.path.insert(0, "/root/onb-swarm")
    t_start = time.time()
    deadline = t_start + MAX_EVAL_SECONDS
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    log_path = EVAL_DIR / "exp005_eval.log"
    log_path.write_text("", encoding="utf-8")
    logs: List[str] = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        logs.append(line)
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def commit() -> None:
        try:
            OUT_VOLUME.commit()
        except Exception as exc:  # pragma: no cover - volume transport only
            log(f"warn volume commit failed: {exc}")

    def save_json(name: str, obj: Any) -> Path:
        path = EVAL_DIR / name
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return path

    def save_jsonl(name: str, rows: Sequence[Mapping[str, Any]]) -> Path:
        path = EVAL_DIR / name
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        return path

    def checkpoint(phase: str, **extra: Any) -> None:
        payload = {
            "phase": phase,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_sec": round(time.time() - t_start, 2),
            "checkpoint_path": str(CHECKPOINT_PATH),
            "checkpoint_on_volume_not_tmp": str(CHECKPOINT_PATH).startswith("/out/"),
            **extra,
        }
        CHECKPOINT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        commit()

    def guard_phase(name: str, reserve_sec: float = 10.0) -> None:
        if time.time() > deadline - reserve_sec:
            raise TimeoutError(f"internal eval deadline before {name}")

    import torch

    from experiments.folio_loop import dory2_eval as de
    from experiments.folio_loop.dory2_folio import (
        metric_block,
        parse_ast_text,
        stratefied_subset_ids,
        z3_precision,
    )
    from experiments.folio_loop.dory2_model import load_dory2_model
    from experiments.folio_loop.folio_data import (
        VOCAB_SCHEMA,
        VocabNoRepeatGuard,
        baselines_prompt,
        formalizer_prompt,
        parse_baseline_answer,
        sanitize_extracted_vocab,
        vocab_extractor_prompt,
    )
    from onb_swarm.fol_compiler import (
        STATUS_CONSISTENT,
        STATUS_INCONSISTENT_PREMISES,
        STATUS_SANITY_REJECTED,
        STATUS_SOLVER_UNKNOWN,
        build_fol_ast_schema,
        solve_fol,
    )
    from onb_swarm.mcnemar import exact_mcnemar

    log(
        f"cuda={torch.cuda.is_available()} device="
        f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'} "
        f"torch={torch.__version__}"
    )
    if not torch.cuda.is_available():
        raise RuntimeError("EXP-005 eval requires a GPU")
    device_name = str(torch.cuda.get_device_name(0))

    data_dir = Path("/root/onb-swarm/experiments/folio_loop/data")
    val_inputs = json.loads((data_dir / "exp003_validation_inputs.json").read_text(encoding="utf-8"))
    prepared = json.loads((data_dir / "exp003_prepared_v2.json").read_text(encoding="utf-8"))
    stats = prepared["stats"]
    stories: Dict[str, Dict[str, Any]] = {}
    for row in val_inputs:
        sid = str(row["story_id"])
        st = stories.setdefault(
            sid,
            {"story_id": sid, "premises_lines": list(row["premises_lines"]), "rows": []},
        )
        if st["premises_lines"] != list(row["premises_lines"]):
            raise RuntimeError(f"inconsistent premises within story {sid}")
        st["rows"].append(row)
    story_ids = sorted(stories, key=lambda x: int(x))
    rows_ordered = [row for sid in story_ids for row in stories[sid]["rows"]]
    rows_by_id = {str(row["example_id"]): row for row in rows_ordered}
    assert len(val_inputs) == 203
    assert len(stories) == 73
    assert len(rows_by_id) == 203
    assert len(set(rows_by_id)) == 203
    log(f"loaded {len(val_inputs)} validation inputs / {len(stories)} stories (labels held out)")

    t_load = time.time()
    tokenizer, model = load_dory2_model(
        MODEL,
        "cuda",
        torch.bfloat16,
        kernel="fla",
        local_files_only=True,
    )
    torch.cuda.synchronize()
    load_sec = time.time() - t_load
    cfg = model.config
    config_summary = {
        "architectures": getattr(cfg, "architectures", ["Dory2ForCausalLM"]),
        "model_type": getattr(cfg, "model_type", "dory2"),
        "vocab_size": int(cfg.vocab_size),
        "hidden_size": int(cfg.hidden_size),
        "num_hidden_layers": int(cfg.num_hidden_layers),
        "n_input_layers": int(cfg.n_input_layers),
        "n_recurrent_layers": int(cfg.n_recurrent_layers),
        "n_output_layers": int(cfg.n_output_layers),
        "n_recurrent_loops_default": int(cfg.n_recurrent_loops),
        "linear_num_householder": int(cfg.linear_num_householder),
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
    }
    mem_after_load = {
        "allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
        "reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 1),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
    }
    log(f"model loaded in {load_sec:.2f}s config={config_summary} mem={mem_after_load}")
    checkpoint(
        "model_loaded",
        model_load_sec=round(load_sec, 2),
        cuda_mem_after_load=mem_after_load,
        config=config_summary,
    )

    def cleanup_cuda() -> None:
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    vocab_by_loop: Dict[str, Dict[str, Any]] = {}
    vocab_guard = VocabNoRepeatGuard(tokenizer)
    for k in (2, 4):
        guard_phase(f"vocab_k{k}")
        prompts = [
            vocab_extractor_prompt(
                stories[sid]["premises_lines"],
                [r["conclusion"] for r in stories[sid]["rows"]],
            )
            for sid in story_ids
        ]
        torch.cuda.synchronize()
        t0 = time.time()
        results = de.decode_dory2_constrained_batch(
            model,
            tokenizer,
            prompts,
            schema=VOCAB_SCHEMA,
            enable_thinking=False,
            max_new_tokens=VOCAB_MAX_NEW_TOKENS,
            batch_size=BATCH_VOCAB,
            num_loops=k,
            device="cuda",
            temperature=0.0,
            seed_base=2100 + k,
            max_seq_len=768,
            repetition_penalty=1.15,
            no_repeat_guard=vocab_guard,
            deadline=deadline,
        )
        torch.cuda.synchronize()
        wall = time.time() - t0
        per_story: Dict[str, Any] = {}
        fallback = 0
        total_tokens = 0
        total_prompt_tokens = 0
        finished_false = 0
        for sid, res in zip(story_ids, results):
            raw = str(res.get("text", "") or "")
            toks = int(res.get("generated_tokens", 0) or 0)
            ptoks = int(res.get("prompt_tokens", 0) or 0)
            finished = bool(res.get("finished"))
            total_tokens += toks
            total_prompt_tokens += ptoks
            if not finished:
                finished_false += 1
            try:
                obj = json.loads(raw)
                parse_err = None
            except Exception as exc:
                obj = None
                parse_err = f"json_error:{type(exc).__name__}"
            vocab = sanitize_extracted_vocab(obj)
            fb = not (
                isinstance(obj, Mapping)
                and isinstance(obj.get("predicates"), list)
                and len(obj.get("predicates") or []) > 0
            )
            if fb:
                fallback += 1
            per_story[sid] = {
                "story_id": sid,
                "example_id": stories[sid]["rows"][0]["example_id"],
                "vocab": vocab,
                "raw_text": raw,
                "parse_error": parse_err,
                "fallback_used": bool(fb),
                "generated_tokens": toks,
                "prompt_tokens": ptoks,
                "finished": finished,
            }
        vocab_by_loop[str(k)] = {
            "loop_count": k,
            "enable_thinking": False,
            "n_stories": len(story_ids),
            "fallback_count": fallback,
            "fallback_rate": fallback / max(1, len(story_ids)),
            "generated_tokens": total_tokens,
            "prompt_tokens": total_prompt_tokens,
            "finished_false": finished_false,
            "wall_sec": round(wall, 3),
            "max_new_tokens": VOCAB_MAX_NEW_TOKENS,
            "batch_size": BATCH_VOCAB,
            "per_story": per_story,
        }
        log(
            f"vocab k={k}: stories={len(story_ids)} tokens={total_tokens} "
            f"fallback={fallback}/{len(story_ids)} wall={wall:.2f}s "
            f"max_alloc={torch.cuda.max_memory_allocated()/2**20:.0f}MB"
        )
        save_json(f"exp005_dory2_vocab_k{k}.json", vocab_by_loop[str(k)])
        commit()
        checkpoint(
            f"vocab_k{k}_done",
            vocab_tokens=total_tokens,
            vocab_fallback=fallback,
            vocab_wall_sec=round(wall, 2),
        )
        del results
        cleanup_cuda()

    direct_by_loop: Dict[str, Dict[str, Any]] = {}
    direct_prompts = [
        baselines_prompt(row["premises_lines"], row["conclusion"], cot=False)
        for row in rows_ordered
    ]
    for k in (2, 4):
        guard_phase(f"direct_k{k}")
        torch.cuda.synchronize()
        t0 = time.time()
        results = de.generate_dory2_plain_batch(
            model,
            tokenizer,
            direct_prompts,
            enable_thinking=False,
            max_new_tokens=DIRECT_MAX_NEW_TOKENS,
            batch_size=BATCH_DIRECT,
            num_loops=k,
            device="cuda",
            temperature=0.0,
            max_seq_len=512,
            deadline=deadline,
        )
        torch.cuda.synchronize()
        wall = time.time() - t0
        rows_out: List[Dict[str, Any]] = []
        preds: Dict[str, str] = {}
        total_tokens = total_prompt_tokens = unparsed = finished_false = 0
        for row, res in zip(rows_ordered, results):
            eid = str(row["example_id"])
            raw = str(res.get("text", "") or "")
            parsed = parse_baseline_answer(raw)
            pred = parsed or "Uncertain"
            preds[eid] = str(pred)
            toks = int(res.get("generated_tokens", 0) or 0)
            ptoks = int(res.get("prompt_tokens", 0) or 0)
            finished = bool(res.get("finished"))
            total_tokens += toks
            total_prompt_tokens += ptoks
            if parsed is None:
                unparsed += 1
            if not finished:
                finished_false += 1
            rows_out.append(
                {
                    "example_id": eid,
                    "story_id": str(row["story_id"]),
                    "text": raw,
                    "prediction": str(pred),
                    "parsed": parsed is not None,
                    "generated_tokens": toks,
                    "prompt_tokens": ptoks,
                    "finished": finished,
                }
            )
        direct_by_loop[str(k)] = {
            "loop_count": k,
            "enable_thinking": False,
            "n_rows": len(rows_out),
            "generated_tokens": total_tokens,
            "prompt_tokens": total_prompt_tokens,
            "unparsed": unparsed,
            "finished_false": finished_false,
            "wall_sec": round(wall, 3),
            "max_new_tokens": DIRECT_MAX_NEW_TOKENS,
            "batch_size": BATCH_DIRECT,
            "predictions": preds,
            "rows": rows_out,
        }
        log(
            f"direct k={k}: rows={len(rows_out)} tokens={total_tokens} "
            f"unparsed={unparsed} wall={wall:.2f}s"
        )
        save_json(f"exp005_dory2_direct_k{k}.json", direct_by_loop[str(k)])
        commit()
        checkpoint(
            f"direct_k{k}_done",
            direct_tokens=total_tokens,
            direct_unparsed=unparsed,
            direct_wall_sec=round(wall, 2),
        )
        del results
        cleanup_cuda()

    formalizer_by_loop: Dict[str, Dict[str, Any]] = {}
    for k in (2, 4):
        guard_phase(f"formalizer_k{k}")
        vocab_map = {
            sid: vocab_by_loop[str(k)]["per_story"][sid]["vocab"] for sid in story_ids
        }
        schema_cache: Dict[str, Dict[str, Any]] = {}
        item_meta: List[Dict[str, Any]] = []
        f_prompts: List[str] = []
        f_schemas: List[Mapping[str, Any]] = []
        for sid in story_ids:
            vocab = vocab_map[sid]
            if sid not in schema_cache:
                schema_cache[sid] = build_fol_ast_schema(
                    vocab, max_depth=6, max_quantifier_depth=3
                )
            schema = schema_cache[sid]
            st = stories[sid]
            for ci, line in enumerate(st["premises_lines"]):
                item_meta.append(
                    {
                        "story_id": sid,
                        "kind": "premise",
                        "index": int(ci),
                        "example_id": None,
                        "sentence": str(line),
                    }
                )
                f_prompts.append(formalizer_prompt(line, vocab))
                f_schemas.append(schema)
            for row in st["rows"]:
                eid = str(row["example_id"])
                item_meta.append(
                    {
                        "story_id": sid,
                        "kind": "conclusion",
                        "index": None,
                        "example_id": eid,
                        "sentence": str(row["conclusion"]),
                    }
                )
                f_prompts.append(formalizer_prompt(row["conclusion"], vocab))
                f_schemas.append(schema)
        log(f"formalizer k={k}: batching {len(f_prompts)} items across {len(story_ids)} stories")
        torch.cuda.synchronize()
        t0 = time.time()
        f_results = de.decode_dory2_constrained_batch(
            model,
            tokenizer,
            f_prompts,
            schemas=f_schemas,
            enable_thinking=False,
            max_new_tokens=FORMALIZER_MAX_NEW_TOKENS,
            batch_size=BATCH_FORMALIZER,
            num_loops=k,
            device="cuda",
            temperature=0.0,
            seed_base=3100 + k,
            max_seq_len=768,
            deadline=deadline,
        )
        torch.cuda.synchronize()
        wall = time.time() - t0
        items: List[Dict[str, Any]] = []
        parsed_ok = 0
        total_tokens = total_prompt_tokens = finished_false = 0
        error_codes: Dict[str, int] = {}
        for meta_i, res in zip(item_meta, f_results):
            raw = str(res.get("text", "") or "")
            toks = int(res.get("generated_tokens", 0) or 0)
            ptoks = int(res.get("prompt_tokens", 0) or 0)
            finished = bool(res.get("finished"))
            total_tokens += toks
            total_prompt_tokens += ptoks
            if not finished:
                finished_false += 1
            ast, err, errors = parse_ast_text(raw, vocab_map[meta_i["story_id"]])
            if err is None:
                parsed_ok += 1
            else:
                error_codes[str(err)] = error_codes.get(str(err), 0) + 1
            items.append(
                {
                    **meta_i,
                    "raw_text": raw,
                    "generated_tokens": toks,
                    "prompt_tokens": ptoks,
                    "finished": finished,
                    "parse_error": err,
                    "sanity_errors": errors,
                    "ast": ast,
                }
            )
        # Parse succeeded/failed already; solve all 203 rows with Z3.
        t_solve = time.time()
        by_story: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for it in items:
            by_story[str(it["story_id"])].append(it)
        row_predictions: Dict[str, Dict[str, Any]] = {}
        for sid in story_ids:
            st = stories[sid]
            vocab = vocab_map[sid]
            precs = sorted(
                [it for it in by_story[sid] if it["kind"] == "premise"],
                key=lambda it: int(it["index"]),
            )
            crecs = {
                str(it["example_id"]): it
                for it in by_story[sid]
                if it["kind"] == "conclusion"
            }
            prem_asts = [it["ast"] for it in precs]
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
                        policy_path=POLICY_PATH,
                    )
                status = str(result.get("status"))
                pred = result.get("label") if status == STATUS_CONSISTENT else None
                pred = pred or "Uncertain"
                row_predictions[eid] = {
                    "example_id": row["example_id"],
                    "story_id": row["story_id"],
                    "status": status,
                    "z3_label": result.get("label"),
                    "prediction": str(pred),
                    "conclusion_parse_error": crec.get("parse_error"),
                    "conclusion_tokens": int(crec.get("generated_tokens", 0) or 0),
                    "conclusion_finished": bool(crec.get("finished")),
                    "result": result,
                }
        solve_wall = time.time() - t_solve
        outcome_counts = collections.Counter(
            str(rec["status"]) for rec in row_predictions.values()
        )
        for key in (
            STATUS_CONSISTENT,
            STATUS_SANITY_REJECTED,
            STATUS_INCONSISTENT_PREMISES,
            STATUS_SOLVER_UNKNOWN,
        ):
            outcome_counts.setdefault(key, 0)
        summary = {
            "loop_count": k,
            "enable_thinking": False,
            "n_rows": len(row_predictions),
            "n_items": len(items),
            "items_total": len(items),
            "items_parsed_sanity_ok": parsed_ok,
            "parsed_rate": parsed_ok / max(1, len(items)),
            "parse_error_count": len(items) - parsed_ok,
            "error_codes": error_codes,
            "truncated_finished_false": finished_false,
            "generated_tokens": total_tokens,
            "prompt_tokens": total_prompt_tokens,
            "wall_sec": round(wall, 3),
            "solve_wall_sec": round(solve_wall, 3),
            "max_new_tokens": FORMALIZER_MAX_NEW_TOKENS,
            "batch_size": BATCH_FORMALIZER,
            "solver_outcomes": dict(outcome_counts),
            "row_predictions": row_predictions,
            "items": items,
        }
        formalizer_by_loop[str(k)] = summary
        log(
            f"formalizer k={k}: items={len(items)} parsed={parsed_ok}/{len(items)} "
            f"trunc={finished_false} tokens={total_tokens} wall={wall:.2f}s "
            f"solve={solve_wall:.2f}s outcomes={dict(outcome_counts)} "
            f"max_alloc={torch.cuda.max_memory_allocated()/2**20:.0f}MB"
        )
        save_jsonl(f"exp005_dory2_formalizer_items_k{k}.jsonl", items)
        save_json(
            f"exp005_dory2_formalizer_rows_k{k}.json",
            {
                "loop_count": k,
                "n_rows": len(row_predictions),
                "row_predictions": row_predictions,
            },
        )
        commit()
        checkpoint(
            f"formalizer_k{k}_done",
            formalizer_items=len(items),
            formalizer_parsed=parsed_ok,
            formalizer_tokens=total_tokens,
            formalizer_wall_sec=round(wall, 2),
            formalizer_solve_wall_sec=round(solve_wall, 2),
            solver_outcomes=dict(outcome_counts),
        )
        del f_results, items, item_meta, f_prompts, f_schemas, schema_cache
        cleanup_cuda()

    # ---- Labels are loaded only now: after all Vocab/Direct/Formalizer decode ----
    val_labels_raw = json.loads(
        (data_dir / "exp003_validation_labels.json").read_text(encoding="utf-8")
    )
    val_labels = {str(k): str(v) for k, v in val_labels_raw.items()}
    assert len(val_labels) == 203
    assert sorted(val_labels) == sorted(rows_by_id)
    labels_read_elapsed = time.time() - t_start
    log(f"labels loaded after main decode at elapsed={labels_read_elapsed:.2f}s")

    # ---- CoT scope decision: full 203 only if conservative projection <= cap ----
    elapsed_now = time.time() - t_start
    f4 = formalizer_by_loop["4"]
    f4_rate = float(f4["generated_tokens"]) / max(1e-6, float(f4["wall_sec"]))
    worst_cot_tokens_full = len(rows_ordered) * COT_MAX_NEW_TOKENS
    projected_cot_k4_full_sec = (worst_cot_tokens_full / max(1.0, f4_rate)) * 1.25 + 5.0
    projected_full_total_usd = PRIOR_EXP005_SPEND_USD + (
        elapsed_now + projected_cot_k4_full_sec
    ) * PROJECTION_RATE_USD_PER_SEC
    full_wall_ok = (elapsed_now + projected_cot_k4_full_sec) <= (MAX_EVAL_SECONDS - 15.0)
    full_budget_ok = projected_full_total_usd <= TOTAL_CAP_USD
    use_full_cot = bool(full_budget_ok and full_wall_ok)
    if use_full_cot:
        cot_scope = "full_203"
        cot_ids = sorted(val_labels, key=lambda x: int(x))
        cot_selection_reason = (
            "conservative projected full CoT k=4 total spend <= $0.35 and wall cap fits"
        )
    else:
        cot_scope = "deterministic_stratified_subset_50"
        cot_ids = stratefied_subset_ids(
            val_labels, COT_SUBSET_N, COT_SUBSET_SEED
        )
        cot_selection_reason = (
            "conservative projected full CoT k=4 spend exceeded $0.35 or wall cap; "
            "deterministic label-stratified 50-row subset used"
        )
    cot_rows = [rows_by_id[eid] for eid in cot_ids]
    cot_label_counts = dict(collections.Counter(val_labels[eid] for eid in cot_ids))
    cot_projection = {
        "formalizer_k4_tokens_per_sec": f4_rate,
        "worst_case_full_cot_tokens": worst_cot_tokens_full,
        "projected_cot_k4_full_sec": round(projected_cot_k4_full_sec, 2),
        "projected_full_total_usd": round(projected_full_total_usd, 6),
        "prior_exp005_spend_usd": PRIOR_EXP005_SPEND_USD,
        "projection_rate_usd_per_sec": PROJECTION_RATE_USD_PER_SEC,
        "total_cap_usd": TOTAL_CAP_USD,
        "full_budget_ok": bool(full_budget_ok),
        "full_wall_ok": bool(full_wall_ok),
        "scope_selected": cot_scope,
        "subset_n": COT_SUBSET_N,
        "subset_seed": COT_SUBSET_SEED,
        "subset_label_counts": cot_label_counts,
    }
    log(f"CoT scope decision: {json.dumps(cot_projection)}")
    checkpoint(
        "cot_scope_decided",
        cot_projection=cot_projection,
        cot_scope=cot_scope,
        cot_subset_ids=cot_ids if cot_scope != "full_203" else None,
    )

    cot_by_loop: Dict[str, Dict[str, Any]] = {}
    cot_prompts = [
        baselines_prompt(row["premises_lines"], row["conclusion"], cot=True)
        for row in cot_rows
    ]

    def run_cot(k: int) -> Dict[str, Any]:
        guard_phase(f"cot_k{k}")
        cot_batch = 50 if len(cot_rows) <= 50 else 52
        torch.cuda.synchronize()
        t0 = time.time()
        results = de.generate_dory2_plain_batch(
            model,
            tokenizer,
            cot_prompts,
            enable_thinking=True,
            max_new_tokens=COT_MAX_NEW_TOKENS,
            batch_size=cot_batch,
            num_loops=k,
            device="cuda",
            temperature=0.0,
            max_seq_len=512,
            early_stop_final_answer=True,
            deadline=deadline,
        )
        torch.cuda.synchronize()
        wall = time.time() - t0
        rows_out: List[Dict[str, Any]] = []
        preds: Dict[str, str] = {}
        total_tokens = total_prompt_tokens = unparsed = finished_false = 0
        for row, res in zip(cot_rows, results):
            eid = str(row["example_id"])
            raw = str(res.get("text", "") or "")
            parsed = parse_baseline_answer(raw)
            pred = parsed or "Uncertain"
            preds[eid] = str(pred)
            toks = int(res.get("generated_tokens", 0) or 0)
            ptoks = int(res.get("prompt_tokens", 0) or 0)
            finished = bool(res.get("finished"))
            total_tokens += toks
            total_prompt_tokens += ptoks
            if parsed is None:
                unparsed += 1
            if not finished:
                finished_false += 1
            rows_out.append(
                {
                    "example_id": eid,
                    "story_id": str(row["story_id"]),
                    "text": raw,
                    "prediction": str(pred),
                    "parsed": parsed is not None,
                    "generated_tokens": toks,
                    "prompt_tokens": ptoks,
                    "finished": finished,
                    "early_stop_final_answer": True,
                }
            )
        out = {
            "loop_count": k,
            "enable_thinking": True,
            "scope": cot_scope,
            "n_rows": len(rows_out),
            "generated_tokens": total_tokens,
            "prompt_tokens": total_prompt_tokens,
            "unparsed": unparsed,
            "finished_false": finished_false,
            "wall_sec": round(wall, 3),
            "max_new_tokens": COT_MAX_NEW_TOKENS,
            "batch_size": cot_batch,
            "predictions": preds,
            "rows": rows_out,
        }
        log(
            f"cot k={k} scope={cot_scope}: rows={len(rows_out)} tokens={total_tokens} "
            f"unparsed={unparsed} wall={wall:.2f}s"
        )
        return out

    # Required CoT k=4 first; then k=2 on the same scope only if projected budget fits.
    cot_k4 = run_cot(4)
    cot_by_loop["4"] = cot_k4
    save_json("exp005_dory2_cot_k4.json", cot_k4)
    commit()
    checkpoint(
        "cot_k4_done",
        cot_scope=cot_scope,
        cot_k4_tokens=cot_k4["generated_tokens"],
        cot_k4_wall_sec=cot_k4["wall_sec"],
    )
    cleanup_cuda()

    elapsed_after_cot4 = time.time() - t_start
    projected_cot_k2_sec = float(cot_k4["wall_sec"]) * 0.80 + 2.0
    projected_k2_total_usd = PRIOR_EXP005_SPEND_USD + (
        elapsed_after_cot4 + projected_cot_k2_sec
    ) * PROJECTION_RATE_USD_PER_SEC
    cot_k2_ok = bool(
        projected_k2_total_usd <= TOTAL_CAP_USD
        and (elapsed_after_cot4 + projected_cot_k2_sec) <= (MAX_EVAL_SECONDS - 12.0)
    )
    cot_k2_decision = {
        "projected_cot_k2_sec": round(projected_cot_k2_sec, 2),
        "projected_total_usd_after_k2": round(projected_k2_total_usd, 6),
        "budget_and_wall_ok": cot_k2_ok,
        "run": cot_k2_ok,
        "scope": cot_scope,
    }
    if cot_k2_ok:
        cot_k2 = run_cot(2)
        cot_by_loop["2"] = cot_k2
        save_json("exp005_dory2_cot_k2.json", cot_k2)
        commit()
        checkpoint(
            "cot_k2_done",
            cot_scope=cot_scope,
            cot_k2_tokens=cot_k2["generated_tokens"],
            cot_k2_wall_sec=cot_k2["wall_sec"],
        )
        cleanup_cuda()
    else:
        cot_k2_decision["skip_reason"] = (
            "conservative projected total spend or remaining wall cap exceeded"
        )
        log(f"cot k=2 skipped: {json.dumps(cot_k2_decision)}")

    # ---- Score all arms ----
    log("scoring arms with validation labels")
    direct_metrics: Dict[str, Any] = {}
    for k in (2, 4):
        block = direct_by_loop[str(k)]
        direct_metrics[str(k)] = {
            **metric_block(block["predictions"], val_labels),
            "generated_tokens": block["generated_tokens"],
            "prompt_tokens": block["prompt_tokens"],
            "wall_sec": block["wall_sec"],
            "unparsed": block["unparsed"],
        }
    formalizer_metrics: Dict[str, Any] = {}
    for k in (2, 4):
        block = formalizer_by_loop[str(k)]
        preds = {
            eid: str(rec["prediction"]) for eid, rec in block["row_predictions"].items()
        }
        statuses = {
            eid: str(rec["status"]) for eid, rec in block["row_predictions"].items()
        }
        formalizer_metrics[str(k)] = {
            **metric_block(preds, val_labels),
            "z3_true_false_precision": z3_precision(preds, val_labels, statuses),
            "generated_tokens": block["generated_tokens"],
            "prompt_tokens": block["prompt_tokens"],
            "wall_sec": block["wall_sec"],
            "solve_wall_sec": block["solve_wall_sec"],
            "items_total": block["items_total"],
            "items_parsed_sanity_ok": block["items_parsed_sanity_ok"],
            "parsed_rate": block["parsed_rate"],
            "sanity_gate_pass_count": block["items_parsed_sanity_ok"],
            "sanity_gate_pass_rate": block["parsed_rate"],
            "truncated_finished_false": block["truncated_finished_false"],
            "error_codes": block["error_codes"],
            "solver_outcomes": block["solver_outcomes"],
        }

    cot_subset_labels = {eid: val_labels[eid] for eid in cot_ids}
    cot_metrics: Dict[str, Any] = {}
    for k in sorted(cot_by_loop, key=lambda x: int(x)):
        block = cot_by_loop[str(k)]
        cot_metrics[str(k)] = {
            **metric_block(block["predictions"], cot_subset_labels),
            "generated_tokens": block["generated_tokens"],
            "prompt_tokens": block["prompt_tokens"],
            "wall_sec": block["wall_sec"],
            "unparsed": block["unparsed"],
            "finished_false": block["finished_false"],
            "scope": cot_scope,
        }

    # Reference baselines (EXP-002/EXP-004 Qwen2.5-1.5B predictions)
    art_dir = Path("/root/onb-swarm/experiments/folio_loop/artifacts")
    arm0 = json.loads((art_dir / "arm0.json").read_text(encoding="utf-8"))
    arm1_ref = json.loads((art_dir / "exp004_arm1.json").read_text(encoding="utf-8"))
    qwen_direct = {str(k): str(v) for k, v in arm0["direct_predictions"].items()}
    qwen_cot = {str(k): str(v) for k, v in arm0["cot_predictions"].items()}
    qwen_arm1_preds: Dict[str, str] = {}
    for st in arm1_ref["stories"].values():
        for row in st["rows"]:
            qwen_arm1_preds[str(row["example_id"])] = str(row["prediction"])
    all_ids = sorted(val_labels, key=lambda x: int(x))

    def cmp_pair(a_preds: Mapping[str, str], b_preds: Mapping[str, str], ids: Sequence[str]) -> Dict[str, Any]:
        return exact_mcnemar(
            [a_preds.get(e) == val_labels[e] for e in ids],
            [b_preds.get(e) == val_labels[e] for e in ids],
        )

    direct_preds = {str(k): direct_by_loop[str(k)]["predictions"] for k in (2, 4)}
    formalizer_preds = {
        str(k): {
            eid: str(rec["prediction"])
            for eid, rec in formalizer_by_loop[str(k)]["row_predictions"].items()
        }
        for k in (2, 4)
    }
    cot_preds = {str(k): cot_by_loop[str(k)]["predictions"] for k in cot_by_loop}
    mcnemar_comparisons: Dict[str, Any] = {
        "direct_k2_vs_direct_k4": cmp_pair(direct_preds["2"], direct_preds["4"], all_ids),
        "direct_k4_vs_qwen25_1_5b_direct": cmp_pair(direct_preds["4"], qwen_direct, all_ids),
        "direct_k2_vs_qwen25_1_5b_direct": cmp_pair(direct_preds["2"], qwen_direct, all_ids),
        "formalizer_k2_vs_formalizer_k4": cmp_pair(
            formalizer_preds["2"], formalizer_preds["4"], all_ids
        ),
        "formalizer_k4_vs_qwen25_1_5b_arm1": cmp_pair(
            formalizer_preds["4"], qwen_arm1_preds, all_ids
        ),
        "formalizer_k2_vs_qwen25_1_5b_arm1": cmp_pair(
            formalizer_preds["2"], qwen_arm1_preds, all_ids
        ),
        "formalizer_k4_vs_direct_k4": cmp_pair(
            formalizer_preds["4"], direct_preds["4"], all_ids
        ),
        "cot_k4_vs_qwen25_1_5b_cot_same_scope": cmp_pair(
            cot_preds["4"], qwen_cot, cot_ids
        ),
        "cot_k4_vs_direct_k4_same_scope": cmp_pair(
            cot_preds["4"], direct_preds["4"], cot_ids
        ),
    }
    if "2" in cot_preds:
        mcnemar_comparisons["cot_k2_vs_cot_k4_same_scope"] = cmp_pair(
            cot_preds["2"], cot_preds["4"], cot_ids
        )
        mcnemar_comparisons["cot_k2_vs_qwen25_1_5b_cot_same_scope"] = cmp_pair(
            cot_preds["2"], qwen_cot, cot_ids
        )

    elapsed = time.time() - t_start
    projection_summary = {
        "prior_exp005_spend_usd": PRIOR_EXP005_SPEND_USD,
        "projection_rate_usd_per_sec": PROJECTION_RATE_USD_PER_SEC,
        "projected_this_eval_spend_usd": round(elapsed * PROJECTION_RATE_USD_PER_SEC, 6),
        "projected_total_spend_usd": round(
            PRIOR_EXP005_SPEND_USD + elapsed * PROJECTION_RATE_USD_PER_SEC, 6
        ),
        "total_cap_usd": TOTAL_CAP_USD,
        "max_eval_seconds_internal": MAX_EVAL_SECONDS,
        "cot_scope_decision": cot_projection,
        "cot_k2_decision": cot_k2_decision,
        "note": "Actual Modal billing is audited after the run; projection uses a conservative rate.",
    }

    summary: Dict[str, Any] = {
        "schema": "onb.folio_exp005_dory2_eval.v1",
        "exp": "EXP-005",
        "step": "step2_full_eval",
        "model": MODEL,
        "license_note": (
            "Dory2.0 model weights: OpenMDW-1.1; this repository core: Apache-2.0/MIT; "
            "standalone wrapper adapted from NVIDIA NeMo Automodel (Apache-2.0)"
        ),
        "kernel": "fla",
        "dtype": "bfloat16",
        "device": device_name,
        "config": config_summary,
        "benchmark": {
            "dataset": "tasksource/folio",
            "split": "validation",
            "n_rows": len(val_inputs),
            "n_stories": len(stories),
            "label_balance": stats["label_balance"]["validation"],
            "story_id_overlap_train_val": 0,
            "labels_read_after_main_decode": True,
            "labels_read_elapsed_sec": round(labels_read_elapsed, 2),
        },
        "batch_policy": {
            "vocab_batch_size": BATCH_VOCAB,
            "formalizer_batch_size": BATCH_FORMALIZER,
            "direct_batch_size": BATCH_DIRECT,
            "cot_batch_size": "50 for subset / 52 for full 203",
            "fresh_cache_per_batch": True,
            "fresh_cache_between_loop_switches": True,
            "vocab_max_new_tokens": VOCAB_MAX_NEW_TOKENS,
            "formalizer_max_new_tokens": FORMALIZER_MAX_NEW_TOKENS,
            "direct_max_new_tokens": DIRECT_MAX_NEW_TOKENS,
            "cot_max_new_tokens": COT_MAX_NEW_TOKENS,
            "cot_early_stop_final_answer": True,
            "enable_thinking": {
                "vocab": False,
                "formalizer": False,
                "direct": False,
                "cot": True,
            },
        },
        "phase_times": {
            "model_load_sec": round(load_sec, 3),
            "labels_read_elapsed_sec": round(labels_read_elapsed, 3),
            "total_wall_sec": round(elapsed, 3),
            "max_eval_seconds_internal": MAX_EVAL_SECONDS,
        },
        "cuda_memory_after_load": mem_after_load,
        "vocab": {
            "by_loop": {
                k: {kk: vv for kk, vv in block.items() if kk != "per_story"}
                for k, block in vocab_by_loop.items()
            }
        },
        "direct": {
            "by_loop": {
                k: {
                    **direct_metrics[k],
                    "enable_thinking": False,
                    "max_new_tokens": DIRECT_MAX_NEW_TOKENS,
                    "batch_size": BATCH_DIRECT,
                    "n_rows": direct_by_loop[k]["n_rows"],
                    "finished_false": direct_by_loop[k]["finished_false"],
                    "predictions": direct_by_loop[k]["predictions"],
                }
                for k in ("2", "4")
            }
        },
        "formalizer": {
            "by_loop": {
                k: {
                    **formalizer_metrics[k],
                    "enable_thinking": False,
                    "max_new_tokens": FORMALIZER_MAX_NEW_TOKENS,
                    "batch_size": BATCH_FORMALIZER,
                    "n_rows": formalizer_by_loop[k]["n_rows"],
                    "n_items": formalizer_by_loop[k]["n_items"],
                    "predictions": formalizer_preds[k],
                    "statuses": {
                        eid: str(rec["status"])
                        for eid, rec in formalizer_by_loop[k]["row_predictions"].items()
                    },
                    "row_predictions": formalizer_by_loop[k]["row_predictions"],
                }
                for k in ("2", "4")
            }
        },
        "cot": {
            "scope": cot_scope,
            "n": len(cot_ids),
            "ids": cot_ids,
            "subset_n": COT_SUBSET_N,
            "subset_seed": COT_SUBSET_SEED,
            "subset_label_counts": cot_label_counts,
            "full_203_run": bool(cot_scope == "full_203"),
            "selection_reason": cot_selection_reason,
            "projection": cot_projection,
            "k2_decision": cot_k2_decision,
            "by_loop": {
                k: {
                    **cot_metrics[k],
                    "enable_thinking": True,
                    "max_new_tokens": COT_MAX_NEW_TOKENS,
                    "early_stop_final_answer": True,
                    "batch_size": cot_by_loop[k]["batch_size"],
                    "n_rows": cot_by_loop[k]["n_rows"],
                    "predictions": cot_by_loop[k]["predictions"],
                }
                for k in cot_by_loop
            },
        },
        "mcnemar": {
            "schema": "onb.exp005_folio_mcnemar.v1",
            "source": "onb_swarm.mcnemar.exact_mcnemar",
            "comparisons": mcnemar_comparisons,
        },
        "projection": projection_summary,
        "raw_artifacts": {
            "vocab": [f"exp005_dory2_vocab_k{k}.json" for k in (2, 4)],
            "direct": [f"exp005_dory2_direct_k{k}.json" for k in (2, 4)],
            "formalizer_items": [
                f"exp005_dory2_formalizer_items_k{k}.jsonl" for k in (2, 4)
            ],
            "formalizer_rows": [
                f"exp005_dory2_formalizer_rows_k{k}.json" for k in (2, 4)
            ],
            "cot": [f"exp005_dory2_cot_k{k}.json" for k in sorted(cot_by_loop)],
        },
        "checkpoint_path": str(CHECKPOINT_PATH),
        "checkpoint_on_volume_not_tmp": True,
        "zero_lora_training": True,
    }

    # Write the complete structured payload (including raw items) on Volume.
    full_payload = {
        **summary,
        "raw": {
            "vocab_by_loop": vocab_by_loop,
            "direct_by_loop": direct_by_loop,
            "formalizer_by_loop": formalizer_by_loop,
            "cot_by_loop": cot_by_loop,
        },
        "logs": logs,
    }
    save_json("exp005_dory2_eval_summary.json", summary)
    save_json("exp005_dory2_eval_full.json", full_payload)
    commit()
    checkpoint(
        "complete",
        total_wall_sec=round(elapsed, 2),
        summary_path=str(EVAL_DIR / "exp005_dory2_eval_summary.json"),
        cot_scope=cot_scope,
        direct_k4_acc=direct_metrics["4"]["accuracy"],
        formalizer_k4_acc=formalizer_metrics["4"]["accuracy"],
        cot_k4_acc=cot_metrics["4"]["accuracy"],
    )
    log(
        "COMPLETE "
        + json.dumps(
            {
                "elapsed_sec": round(elapsed, 2),
                "direct": {k: {"acc": direct_metrics[k]["accuracy"], "correct": direct_metrics[k]["correct"]} for k in ("2", "4")},
                "formalizer": {k: {"acc": formalizer_metrics[k]["accuracy"], "correct": formalizer_metrics[k]["correct"]} for k in ("2", "4")},
                "cot": {k: {"acc": cot_metrics[k]["accuracy"], "correct": cot_metrics[k]["correct"]} for k in cot_metrics},
                "cot_scope": cot_scope,
                "projected_total_usd": projection_summary["projected_total_spend_usd"],
            },
            sort_keys=True,
        )
    )
    return full_payload


@app.local_entrypoint()
def main() -> None:
    payload = evaluate.remote()
    out_dir = REPO_ROOT / "experiments" / "folio_loop"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = payload.get("raw", {})
    # Summary (without giant raw item arrays)
    summary = {k: v for k, v in payload.items() if k not in ("raw", "logs")}
    (out_dir / "exp005_dory2_eval.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    (out_dir / "exp005_dory2_eval.log").write_text(
        "\n".join(payload.get("logs", [])) + "\n", encoding="utf-8"
    )
    for k in ("2", "4"):
        vocab = raw.get("vocab_by_loop", {}).get(k)
        if vocab:
            (out_dir / f"exp005_dory2_vocab_k{k}.json").write_text(
                json.dumps(vocab, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
            )
        direct = raw.get("direct_by_loop", {}).get(k)
        if direct:
            (out_dir / f"exp005_dory2_direct_k{k}.json").write_text(
                json.dumps(direct, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
            )
        formalizer = raw.get("formalizer_by_loop", {}).get(k)
        if formalizer:
            items = formalizer.get("items", [])
            with (out_dir / f"exp005_dory2_formalizer_items_k{k}.jsonl").open(
                "w", encoding="utf-8"
            ) as fh:
                for item in items:
                    fh.write(
                        json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n"
                    )
            rows_payload = {
                "loop_count": formalizer["loop_count"],
                "n_rows": formalizer["n_rows"],
                "row_predictions": formalizer["row_predictions"],
            }
            (out_dir / f"exp005_dory2_formalizer_rows_k{k}.json").write_text(
                json.dumps(rows_payload, ensure_ascii=False, indent=1) + "\n",
                encoding="utf-8",
            )
    for k, cot in raw.get("cot_by_loop", {}).items():
        (out_dir / f"exp005_dory2_cot_k{k}.json").write_text(
            json.dumps(cot, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    print(
        json.dumps(
            {
                "exp005_dory2_eval_saved": str(out_dir / "exp005_dory2_eval.json"),
                "elapsed_sec": summary.get("phase_times", {}).get("total_wall_sec"),
                "cot_scope": summary.get("cot", {}).get("scope"),
                "projected_total_spend_usd": summary.get("projection", {}).get(
                    "projected_total_spend_usd"
                ),
                "direct_k2_acc": summary["direct"]["by_loop"]["2"]["accuracy"],
                "direct_k4_acc": summary["direct"]["by_loop"]["4"]["accuracy"],
                "formalizer_k2_acc": summary["formalizer"]["by_loop"]["2"]["accuracy"],
                "formalizer_k4_acc": summary["formalizer"]["by_loop"]["4"]["accuracy"],
                "cot_k4_acc": summary["cot"]["by_loop"]["4"]["accuracy"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
