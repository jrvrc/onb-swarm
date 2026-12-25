#!/usr/bin/env python
"""EXP-005 Step 1: 5-row zero-shot smoke for Dory2.0-4B-BF16 on FOLIO.

Loads the official checkpoint once into a native bf16 FLA-backed forward,
verifies GPU kernel/cache parity on a tiny random model, then runs:
  * Direct (k=4) plain greedy decode,
  * Formalizer+XGrammar+Z3 (k=2 and k=4) with fresh caches per loop switch,
  * 5-story Vocab Extractor at each k (enable_thinking=False),
  * batch=1 vs batch=4 verification on 2 rows (Direct k=4 and constrained
    Formalizer k=2 prefix) with cache clearing between k switches.
No validation labels are read in this script.
"""

from __future__ import annotations

import collections
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Sequence, Tuple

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
SMOKE_DIR = OUT_ROOT / "smoke"
CHECKPOINT_PATH = OUT_ROOT / "checkpoints" / "exp005_smoke_checkpoint.json"
POLICY_PATH = Path("/root/onb-swarm/experiments/folio_loop/policy/folio_policy.db")
MAX_SMOKE_SECONDS = 180.0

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

app = modal.App("onb-swarm-folio-exp005-dory2-smoke")


def tiny_config() -> SimpleNamespace:
    lt = [
        "linear_attention", "full_attention",
        "linear_attention", "full_attention",
        "linear_attention", "mlp",
    ]
    return SimpleNamespace(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        rms_norm_eps=1e-5,
        max_position_embeddings=4096,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        num_hidden_layers=len(lt),
        n_input_layers=2,
        n_recurrent_layers=2,
        n_output_layers=2,
        n_recurrent_loops=4,
        layer_types=lt,
        layer_types_extra=None,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_value_heads=4,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        loop_conditioning_hidden_size=32,
        loop_conditioning_max_loops=4,
        loop_adapter_rank=16,
        loop_input_mixing=True,
        tie_word_embeddings=False,
    )


def _tiny_gpu_parity() -> Dict[str, Any]:
    import torch
    from experiments.folio_loop.dory2_model import Dory2Cache, Dory2ForCausalLM

    torch.manual_seed(17)
    cfg = tiny_config()
    m_torch = Dory2ForCausalLM(cfg, kernel="torch").to("cuda", dtype=torch.bfloat16)
    m_fla = Dory2ForCausalLM(cfg, kernel="fla").to("cuda", dtype=torch.bfloat16)
    m_fla.load_state_dict(m_torch.state_dict())
    m_torch.eval()
    m_fla.eval()
    pad = 0
    # 70-token rows cross the kernel's 64-token chunk boundary and exercise left padding.
    prev = 2
    row0 = [pad, pad] + list(range(3, 71))
    row1 = list(range(10, 80))
    rows = [row0, row1]
    input_ids = torch.tensor(rows, dtype=torch.long, device="cuda")
    attention_mask = torch.tensor(
        [[0 if tok == pad else 1 for tok in row] for row in rows],
        dtype=torch.long,
        device="cuda",
    )
    assert prev == 2
    positions = (attention_mask.cumsum(-1) - 1).clamp_min(0)
    next_tok = torch.tensor([[81], [82]], dtype=torch.long, device="cuda")
    full_ids = torch.cat([input_ids, next_tok], dim=1)
    full_mask = torch.cat([attention_mask, torch.ones_like(next_tok)], dim=1)
    full_positions = (full_mask.cumsum(-1) - 1).clamp_min(0)
    out: Dict[str, Any] = {}
    last_logits: Dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        for name, model in (("torch", m_torch), ("fla", m_fla)):
            prefill = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=positions,
                use_cache=True,
                num_loops=2,
                logits_to_keep=1,
            )
            cache = prefill.past_key_values
            inc = model(
                input_ids=next_tok,
                attention_mask=full_mask,
                position_ids=(full_mask.sum(-1, keepdim=True)),
                past_key_values=cache,
                use_cache=True,
                num_loops=2,
                logits_to_keep=1,
            )
            full = model(
                input_ids=full_ids,
                attention_mask=full_mask,
                position_ids=full_positions,
                use_cache=False,
                num_loops=2,
                logits_to_keep=1,
            )
            inc_logits = inc.logits[:, -1, :].float()
            full_logits = full.logits[:, -1, :].float()
            out[f"{name}_prefill_vs_incremental_max_abs"] = float(
                (inc_logits - full_logits).abs().max().item()
            )
            out[f"{name}_logits_finite"] = bool(torch.isfinite(inc.logits).all().item())
            out[f"{name}_inc_argmax"] = inc.logits[:, -1, :].argmax(-1).tolist()
            last_logits[name] = inc_logits
        out["fla_vs_torch_inc_max_abs"] = float(
            (last_logits["fla"] - last_logits["torch"]).abs().max().item()
        )
        out["fla_vs_torch_argmax_match"] = bool(
            torch.equal(
                last_logits["fla"].argmax(-1),
                last_logits["torch"].argmax(-1),
            )
        )
        # Cache loop-count guard: a k=2 cache must not be reused for k=4.
        cache = Dory2Cache()
        m_torch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=positions,
            past_key_values=cache,
            use_cache=True,
            num_loops=2,
            logits_to_keep=1,
        )
        try:
            m_torch(
                input_ids=next_tok,
                attention_mask=full_mask,
                position_ids=(full_mask.sum(-1, keepdim=True)),
                past_key_values=cache,
                use_cache=True,
                num_loops=4,
                logits_to_keep=1,
            )
            out["cache_loop_mismatch_guard"] = False
        except ValueError as exc:
            out["cache_loop_mismatch_guard"] = True
            out["cache_loop_mismatch_error"] = str(exc)
    return out


@app.function(
    image=_IMAGE,
    gpu="L4",
    cpu=8,
    memory=24576,
    timeout=600,
    volumes={
        "/root/.cache/huggingface": HF_VOLUME,
        "/out": OUT_VOLUME,
    },
)
def smoke() -> str:
    if "/root/onb-swarm" not in sys.path:
        sys.path.insert(0, "/root/onb-swarm")
    t_start = time.time()
    deadline = t_start + MAX_SMOKE_SECONDS
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    log_path = SMOKE_DIR / "exp005_smoke.log"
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
        path = SMOKE_DIR / name
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        commit()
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

    import torch

    log(f"cuda={torch.cuda.is_available()} device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    if not torch.cuda.is_available():
        raise RuntimeError("smoke requires a GPU")

    # Tiny GPU parity/kernel check before loading the 8.2 GB checkpoint.
    t_tiny = time.time()
    tiny = _tiny_gpu_parity()
    tiny["wall_sec"] = round(time.time() - t_tiny, 2)
    log(f"tiny GPU parity: {json.dumps(tiny)}")
    if not tiny.get("fla_logits_finite"):
        raise RuntimeError(f"tiny FLA parity failed: {tiny}")
    if tiny["torch_prefill_vs_incremental_max_abs"] > 0.1 or tiny["fla_prefill_vs_incremental_max_abs"] > 0.1:
        raise RuntimeError(f"cache parity failure: {tiny}")
    checkpoint("tiny_gpu_parity_ok", tiny_parity=tiny)

    from experiments.folio_loop import dory2_eval as de
    from experiments.folio_loop.dory2_folio import parse_ast_text
    from experiments.folio_loop.dory2_model import Dory2Cache, load_dory2_model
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
        build_fol_ast_schema,
        solve_fol,
    )

    data_dir = Path("/root/onb-swarm/experiments/folio_loop/data")
    val_inputs = json.loads((data_dir / "exp003_validation_inputs.json").read_text(encoding="utf-8"))
    # Deterministic label-free smoke selection: first row from each of 5 distinct
    # stories with the fewest premises lines.
    by_story: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for row in val_inputs:
        by_story[str(row["story_id"])].append(row)
    story_order = sorted(by_story, key=lambda sid: (len(by_story[sid][0]["premises_lines"]), int(sid)))
    smoke_story_ids: List[str] = []
    for sid in story_order:
        if len(by_story[sid][0]["premises_lines"]) >= 2:
            smoke_story_ids.append(sid)
        if len(smoke_story_ids) == 5:
            break
    smoke_rows = [by_story[sid][0] for sid in smoke_story_ids]
    smoke_eids = [str(r["example_id"]) for r in smoke_rows]
    log(f"smoke stories={smoke_story_ids} rows={smoke_eids}")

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
    mem_after_load = {
        "allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
        "reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 1),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
    }
    log(f"model loaded in {load_sec:.1f}s mem={mem_after_load}")
    checkpoint("model_loaded", model_load_sec=round(load_sec, 2), cuda_mem_after_load=mem_after_load)

    if time.time() > deadline - 15.0:
        raise TimeoutError("smoke deadline after model load")

    # Explicit cache clear/loop-switch validation using the loaded model.
    cache_check_prompt = de.render_dory2_ids(tokenizer, "Answer yes.", enable_thinking=False)
    p_ids = torch.tensor([cache_check_prompt], dtype=torch.long, device="cuda")
    p_mask = torch.ones_like(p_ids)
    with torch.inference_mode():
        cache = Dory2Cache()
        model(
            input_ids=p_ids,
            attention_mask=p_mask,
            past_key_values=cache,
            use_cache=True,
            num_loops=2,
            logits_to_keep=1,
        )
        try:
            model(
                input_ids=p_ids[:, -1:],
                attention_mask=torch.ones((1, p_ids.shape[1] + 1), dtype=torch.long, device="cuda"),
                past_key_values=cache,
                use_cache=True,
                num_loops=4,
                logits_to_keep=1,
            )
            real_cache_guard = False
        except ValueError:
            real_cache_guard = True
    log(f"loaded-model cache loop guard={real_cache_guard}")

    # ---- Main smoke: 5 rows, three arms ----
    arm_results: Dict[str, Any] = {}
    vocab_by_loop: Dict[int, Dict[str, Any]] = {}
    formalizer_by_loop: Dict[int, Dict[str, Any]] = {}
    schemas_by_loop: Dict[int, Dict[str, Dict[str, Any]]] = {}
    formalizer_prompts_by_loop: Dict[int, List[Tuple[str, str, str, Mapping[str, Any]]]] = {}

    def run_vocab(loop_count: int) -> Dict[str, Any]:
        prompts = [
            vocab_extractor_prompt(row["premises_lines"], [row["conclusion"]])
            for row in smoke_rows
        ]
        t0 = time.time()
        results = de.decode_dory2_constrained_batch(
            model,
            tokenizer,
            prompts,
            schema=VOCAB_SCHEMA,
            enable_thinking=False,
            max_new_tokens=128,
            batch_size=8,
            num_loops=loop_count,
            device="cuda",
            temperature=0.0,
            seed_base=2100 + loop_count,
            max_seq_len=768,
            repetition_penalty=1.15,
            no_repeat_guard=VocabNoRepeatGuard(tokenizer),
            deadline=deadline,
        )
        wall = time.time() - t0
        per_story: Dict[str, Any] = {}
        fallback = 0
        total_tokens = 0
        for sid, row, res in zip(smoke_story_ids, smoke_rows, results):
            raw = str(res.get("text", "") or "")
            toks = int(res.get("generated_tokens", 0) or 0)
            total_tokens += toks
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
                "example_id": row["example_id"],
                "vocab": vocab,
                "raw_text": raw,
                "parse_error": parse_err,
                "fallback_used": bool(fb),
                "generated_tokens": toks,
                "finished": bool(res.get("finished")),
                "prompt_tokens": int(res.get("prompt_tokens", 0)),
            }
        return {
            "loop_count": loop_count,
            "n_stories": len(smoke_story_ids),
            "fallback_count": fallback,
            "generated_tokens": total_tokens,
            "wall_sec": round(wall, 2),
            "per_story": per_story,
        }

    for k in (2, 4):
        if time.time() > deadline - 10.0:
            raise TimeoutError(f"deadline before vocab k={k}")
        vres = run_vocab(k)
        vocab_by_loop[k] = vres
        log(
            f"vocab k={k}: tokens={vres['generated_tokens']} fallback={vres['fallback_count']}/5 "
            f"wall={vres['wall_sec']}s"
        )
        checkpoint(f"vocab_k{k}_done", **{f"vocab_k{k}_tokens": vres["generated_tokens"], f"vocab_k{k}_fallback": vres["fallback_count"]})

    for k in (2, 4):
        if time.time() > deadline - 10.0:
            raise TimeoutError(f"deadline before formalizer k={k}")
        vocab_map = {sid: rec["vocab"] for sid, rec in vocab_by_loop[k]["per_story"].items()}
        schemas_by_loop[k] = {}
        meta: List[Tuple[str, str, str, Mapping[str, Any]]] = []
        prompts: List[str] = []
        schemas: List[Mapping[str, Any]] = []
        for row in smoke_rows:
            sid = str(row["story_id"])
            vocab = vocab_map[sid]
            schema = build_fol_ast_schema(vocab, max_depth=6, max_quantifier_depth=3)
            schemas_by_loop[k][sid] = schema
            for ci, line in enumerate(row["premises_lines"]):
                meta.append((sid, "premise", str(ci), vocab))
                prompts.append(formalizer_prompt(line, vocab))
                schemas.append(schema)
            meta.append((sid, "conclusion", "", vocab))
            prompts.append(formalizer_prompt(str(row["conclusion"]), vocab))
            schemas.append(schema)
        formalizer_prompts_by_loop[k] = meta
        t0 = time.time()
        f_res = de.decode_dory2_constrained_batch(
            model,
            tokenizer,
            prompts,
            schemas=schemas,
            enable_thinking=False,
            max_new_tokens=96,
            batch_size=16,
            num_loops=k,
            device="cuda",
            temperature=0.0,
            seed_base=3100 + k,
            max_seq_len=768,
            deadline=deadline,
        )
        wall = time.time() - t0
        items: List[Dict[str, Any]] = []
        parsed_ok = 0
        total_tokens = 0
        for (sid, kind, idx, vocab), res in zip(meta, f_res):
            raw = str(res.get("text", "") or "")
            toks = int(res.get("generated_tokens", 0) or 0)
            total_tokens += toks
            ast, err, errors = parse_ast_text(raw, vocab)
            if err is None:
                parsed_ok += 1
            items.append(
                {
                    "story_id": sid,
                    "kind": kind,
                    "index": int(idx) if idx else None,
                    "raw_text": raw,
                    "generated_tokens": toks,
                    "finished": bool(res.get("finished")),
                    "parse_error": err,
                    "sanity_errors": errors,
                    "ast": ast,
                }
            )
        # Solve 5 smoke rows with Z3.
        row_preds: Dict[str, Any] = {}
        for row in smoke_rows:
            sid = str(row["story_id"])
            vocab = vocab_map[sid]
            prem = sorted(
                [it for it in items if it["story_id"] == sid and it["kind"] == "premise"],
                key=lambda it: int(it["index"]),
            )
            conc = next(it for it in items if it["story_id"] == sid and it["kind"] == "conclusion")
            if any(it["ast"] is None for it in prem) or conc["ast"] is None:
                result = {"status": "sanity_rejected", "label": None, "reason": "missing_ast"}
            else:
                result = solve_fol(
                    [it["ast"] for it in prem],
                    conc["ast"],
                    vocab,
                    policy_path=POLICY_PATH,
                )
            pred = result.get("label") if result.get("status") == STATUS_CONSISTENT else None
            row_preds[str(row["example_id"])] = {
                "example_id": row["example_id"],
                "story_id": row["story_id"],
                "status": str(result.get("status")),
                "z3_label": result.get("label"),
                "prediction": pred or "Uncertain",
                "result": result,
            }
        fres = {
            "loop_count": k,
            "n_items": len(items),
            "items_parsed_sanity_ok": parsed_ok,
            "parse_rate": parsed_ok / max(1, len(items)),
            "generated_tokens": total_tokens,
            "wall_sec": round(wall, 2),
            "items": items,
            "row_predictions": row_preds,
        }
        formalizer_by_loop[k] = fres
        log(
            f"formalizer k={k}: items={len(items)} parsed={parsed_ok}/{len(items)} "
            f"tokens={total_tokens} wall={wall:.2f}s preds="
            + ",".join(f"{eid}:{row_preds[eid]['prediction']}" for eid in smoke_eids)
        )
        checkpoint(
            f"formalizer_k{k}_done",
            **{
                f"formalizer_k{k}_tokens": total_tokens,
                f"formalizer_k{k}_parsed": parsed_ok,
                f"formalizer_k{k}_items": len(items),
            },
        )

    # Direct k=4 (enable_thinking=False, greedy, max 8 tokens).
    if time.time() > deadline - 10.0:
        raise TimeoutError("deadline before direct k=4")
    direct_prompts = [
        baselines_prompt(r["premises_lines"], r["conclusion"], cot=False)
        for r in smoke_rows
    ]
    t0 = time.time()
    d_res = de.generate_dory2_plain_batch(
        model,
        tokenizer,
        direct_prompts,
        enable_thinking=False,
        max_new_tokens=8,
        batch_size=8,
        num_loops=4,
        device="cuda",
        temperature=0.0,
        max_seq_len=512,
        deadline=deadline,
    )
    direct_wall = time.time() - t0
    direct_rows = []
    for row, res in zip(smoke_rows, d_res):
        text = str(res.get("text", "") or "")
        pred = parse_baseline_answer(text) or "Uncertain"
        direct_rows.append(
            {
                "example_id": row["example_id"],
                "story_id": row["story_id"],
                "text": text,
                "prediction": pred,
                "generated_tokens": int(res.get("generated_tokens", 0)),
                "finished": bool(res.get("finished")),
                "prompt_tokens": int(res.get("prompt_tokens", 0)),
            }
        )
    log(
        f"direct k=4: tokens={sum(r['generated_tokens'] for r in direct_rows)} "
        f"wall={direct_wall:.2f}s preds="
        + ",".join(f"{r['example_id']}:{r['prediction']}" for r in direct_rows)
    )
    checkpoint("direct_k4_done", direct_tokens=sum(r["generated_tokens"] for r in direct_rows), direct_wall_sec=round(direct_wall, 2))

    # ---- Batch=1 vs batch=4 verification on 2 rows ----
    # Direct k=4 on first 2 rows.
    d2_prompts = direct_prompts[:2]
    t0 = time.time()
    d_b1 = de.generate_dory2_plain_batch(
        model,
        tokenizer,
        d2_prompts,
        enable_thinking=False,
        max_new_tokens=8,
        batch_size=1,
        num_loops=4,
        device="cuda",
        temperature=0.0,
        max_seq_len=512,
        deadline=deadline,
    )
    d_b1_wall = time.time() - t0
    direct_batch_verify = {
        "rows": smoke_eids[:2],
        "batch_size_main": 8,
        "batch_size_verify": 1,
        "exact_text_match": bool(
            [r["text"] for r in d_b1] == [r["text"] for r in direct_rows[:2]]
        ),
        "main_texts": [r["text"] for r in direct_rows[:2]],
        "verify_texts": [r["text"] for r in d_b1],
        "verify_tokens": [r["generated_tokens"] for r in d_b1],
        "verify_wall_sec": round(d_b1_wall, 2),
    }
    log(f"direct batch verify: {json.dumps(direct_batch_verify)}")

    # Constrained Formalizer k=2 on 2 conclusions with cap 24: batch=1 vs batch=4.
    if time.time() > deadline - 10.0:
        raise TimeoutError("deadline before constrained batch verify")
    verify_rows = smoke_rows[:2]
    verify_prompts: List[str] = []
    verify_schemas: List[Mapping[str, Any]] = []
    for row in verify_rows:
        sid = str(row["story_id"])
        verify_prompts.append(
            formalizer_prompt(str(row["conclusion"]), vocab_by_loop[2]["per_story"][sid]["vocab"])
        )
        verify_schemas.append(schemas_by_loop[2][sid])
    t0 = time.time()
    c_b4 = de.decode_dory2_constrained_batch(
        model,
        tokenizer,
        verify_prompts,
        schemas=verify_schemas,
        enable_thinking=False,
        max_new_tokens=24,
        batch_size=4,
        num_loops=2,
        device="cuda",
        temperature=0.0,
        seed_base=4100,
        max_seq_len=768,
        deadline=deadline,
    )
    c_b4_wall = time.time() - t0
    t0 = time.time()
    c_b1 = de.decode_dory2_constrained_batch(
        model,
        tokenizer,
        verify_prompts,
        schemas=verify_schemas,
        enable_thinking=False,
        max_new_tokens=24,
        batch_size=1,
        num_loops=2,
        device="cuda",
        temperature=0.0,
        seed_base=4100,
        max_seq_len=768,
        deadline=deadline,
    )
    c_b1_wall = time.time() - t0
    constrained_batch_verify = {
        "rows": [str(r["example_id"]) for r in verify_rows],
        "batch_size_a": 4,
        "batch_size_b": 1,
        "max_new_tokens": 24,
        "num_loops": 2,
        "exact_text_match": bool(
            [r["text"] for r in c_b4] == [r["text"] for r in c_b1]
        ),
        "exact_tokens_match": bool(
            [r["generated_tokens"] for r in c_b4]
            == [r["generated_tokens"] for r in c_b1]
        ),
        "a_texts": [r["text"] for r in c_b4],
        "b_texts": [r["text"] for r in c_b1],
        "a_tokens": [r["generated_tokens"] for r in c_b4],
        "b_tokens": [r["generated_tokens"] for r in c_b1],
        "a_wall_sec": round(c_b4_wall, 2),
        "b_wall_sec": round(c_b1_wall, 2),
    }
    log(f"constrained batch verify: {json.dumps(constrained_batch_verify)}")

    result = {
        "schema": "onb.folio_exp005_dory2_smoke.v1",
        "exp": "EXP-005",
        "step": "step1_smoke",
        "model": MODEL,
        "license_note": "Dory2.0 model weights: OpenMDW-1.1; repo core code: Apache-2.0/MIT; wrapper adapted from NVIDIA NeMo Automodel Apache-2.0",
        "kernel": "fla",
        "dtype": "bfloat16",
        "device": torch.cuda.get_device_name(0),
        "smoke_rows": smoke_eids,
        "smoke_stories": smoke_story_ids,
        "smoke_selection": "first row of 5 distinct validation stories with the fewest premises lines (label-free deterministic)",
        "tiny_gpu_parity": tiny,
        "real_cache_loop_mismatch_guard": bool(real_cache_guard),
        "model_load_sec": round(load_sec, 2),
        "cuda_mem_after_load": mem_after_load,
        "vocab_by_loop": {str(k): v for k, v in vocab_by_loop.items()},
        "formalizer_by_loop": {str(k): v for k, v in formalizer_by_loop.items()},
        "direct_k4": {
            "loop_count": 4,
            "rows": direct_rows,
            "generated_tokens": sum(r["generated_tokens"] for r in direct_rows),
            "wall_sec": round(direct_wall, 2),
        },
        "batch_verification": {
            "direct_k4_batch1_vs_8": direct_batch_verify,
            "formalizer_k2_batch1_vs_4": constrained_batch_verify,
        },
        "phase_elapsed_sec": round(time.time() - t_start, 2),
        "checkpoint_path": str(CHECKPOINT_PATH),
        "checkpoint_on_volume_not_tmp": str(CHECKPOINT_PATH).startswith("/out/"),
        "all_optimizer_free_zero_lora": True,
        "labels_read": False,
        "artifacts": {
            "volume_dir": str(SMOKE_DIR),
            "summary": str(SMOKE_DIR / "exp005_dory2_smoke.json"),
        },
    }
    save_json("exp005_dory2_smoke.json", result)
    checkpoint(
        "complete",
        total_wall_sec=round(time.time() - t_start, 2),
        artifact_dir=str(SMOKE_DIR),
    )
    log(f"SMOKE COMPLETE elapsed={time.time() - t_start:.2f}s")
    return json.dumps(result)


@app.local_entrypoint()
def main() -> None:
    result_str = smoke.remote()
    result = json.loads(result_str)
    out = REPO_ROOT / "experiments" / "folio_loop" / "exp005_dory2_smoke_modal.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(result_str + "\n", encoding="utf-8")
    summary = {
        "written": str(out),
        "smoke_rows": result.get("smoke_rows"),
        "model_load_sec": result.get("model_load_sec"),
        "tiny_parity": {
            k: result.get("tiny_gpu_parity", {}).get(k)
            for k in (
                "torch_prefill_vs_incremental_max_abs",
                "fla_prefill_vs_incremental_max_abs",
                "fla_vs_torch_inc_max_abs",
                "fla_vs_torch_argmax_match",
            )
        },
        "real_cache_loop_mismatch_guard": result.get("real_cache_loop_mismatch_guard"),
        "vocab": {
            k: {
                "tokens": v.get("generated_tokens"),
                "fallback": v.get("fallback_count"),
                "wall": v.get("wall_sec"),
            }
            for k, v in result.get("vocab_by_loop", {}).items()
        },
        "formalizer": {
            k: {
                "items": v.get("n_items"),
                "parsed": v.get("items_parsed_sanity_ok"),
                "tokens": v.get("generated_tokens"),
                "wall": v.get("wall_sec"),
                "predictions": {e: r["prediction"] for e, r in v.get("row_predictions", {}).items()},
            }
            for k, v in result.get("formalizer_by_loop", {}).items()
        },
        "direct": {
            "tokens": result.get("direct_k4", {}).get("generated_tokens"),
            "wall": result.get("direct_k4", {}).get("wall_sec"),
            "predictions": {r["example_id"]: r["prediction"] for r in result.get("direct_k4", {}).get("rows", [])},
        },
        "batch_verification": result.get("batch_verification"),
        "elapsed_sec": result.get("phase_elapsed_sec"),
        "checkpoint_path": result.get("checkpoint_path"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
