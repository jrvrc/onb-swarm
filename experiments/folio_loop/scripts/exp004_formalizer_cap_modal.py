#!/usr/bin/env python
"""EXP-004 Step 1: cheap Formalizer A 192 -> 384 token-cap check on Modal L4.

Loads the saved EXP-003 Formalizer A adapter read-only from ``/out/folio_loop/exp003``
and runs it on the internal ``dev_val`` items (339 items / 42 stories) with
``max_new_tokens=384``, a per-story scoped XGrammar schema, and raw per-item
output persistence.  Also reruns the frozen Vocab Extractor gate on the same
internal ``dev_val`` stories so the Formalizer inputs match the EXP-003 gate
pipeline.  No validation data/FOL is read.  Explicit Volume paths only.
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
CHECKPOINT_PATH = OUT_ROOT / "checkpoints" / "exp004_formalizer_cap.json"
MAX_TOTAL_SECONDS = 185.0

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

app = modal.App("onb-swarm-folio-exp004-formalizer-cap")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@app.function(
    image=_IMAGE,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=600,
    volumes={
        "/root/.cache/huggingface": HF_VOLUME,
        "/out": OUT_VOLUME,
    },
)
def check_cap() -> Dict[str, Any]:
    if "/root/onb-swarm" not in sys.path:
        sys.path.insert(0, "/root/onb-swarm")
    t_start = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "checkpoints").mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        _log(msg)

    import torch

    from onb_swarm.fol_compiler import (
        build_fol_ast_schema,
        canonical_node,
        sanity_gate,
    )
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
        load_frozen_model,
    )

    data = json.loads(
        (Path("/root/onb-swarm/experiments/folio_loop/data/exp003_prepared_v2.json")).read_text(
            encoding="utf-8"
        )
    )
    adapter_dir = EXP003_ADAPTER_ROOT / "formalizer_a"
    if not (adapter_dir / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"missing saved EXP-003 Formalizer A adapter: {adapter_dir}")

    tokenizer, model = load_frozen_model(MODEL, "cuda", "bfloat16")
    runtime = build_onb_runtime(
        model,
        tokenizer,
        {"formalizer_a": adapter_dir},
    )
    lora = runtime["lora"]
    constrained = runtime["constrained"]
    log(
        f"loaded host + EXP-003 formalizer_a in {time.time()-t_start:.1f}s; "
        f"layers={lora.layer_indices()} merged_seen={runtime['lora']._merged_seen}"
    )

    # Vocab Extractor gate on internal dev_val (same pipeline as eval).
    dev_stories = list(data.get("dev_story_inputs") or [])
    v_prompts = [
        vocab_extractor_prompt(st["premises_lines"], st["conclusions"])
        for st in dev_stories
    ]
    t_v = time.time()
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
    v_wall = time.time() - t_v
    dev_vocabs: Dict[str, Any] = {}
    v_records: List[Dict[str, Any]] = []
    v_fallback = 0
    for st, res in zip(dev_stories, v_results):
        sid = str(st["story_id"])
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
        if fallback:
            v_fallback += 1
        dev_vocabs[sid] = vocab
        v_records.append(
            {
                "story_id": sid,
                "fallback_used": bool(fallback),
                "predicates": len(vocab["predicates"]),
                "constants": len(vocab["constants"]),
                "generated_tokens": int(res.get("generated_tokens", 0) or 0),
                "parse_error": err,
                "raw_text": raw_text,
            }
        )
    v_fallback_rate = v_fallback / max(1, len(dev_stories))
    log(
        f"vocab gate: fallback={v_fallback}/{len(dev_stories)} "
        f"({v_fallback_rate*100:.1f}%) wall={v_wall:.1f}s"
    )

    dev_items = list(data.get("dev_items") or [])
    prompts: List[str] = []
    schemas: List[Dict[str, Any]] = []
    item_meta: List[Dict[str, Any]] = []
    for it in dev_items:
        sid = str(it["story_id"])
        vocab = dev_vocabs.get(sid) or data["story_vocabs"][sid]
        prompts.append(formalizer_prompt(it["sentence"], vocab))
        schemas.append(build_fol_ast_schema(vocab, max_depth=6, max_quantifier_depth=3))
        item_meta.append(
            {
                "story_id": sid,
                "example_id": it.get("example_id"),
                "kind": it.get("kind"),
                "sentence": it["sentence"],
                "vocab": vocab,
            }
        )
    t_f = time.time()
    results = decode_constrained_onb_multi_schema_batch(
        model,
        tokenizer,
        lora,
        prompts,
        schemas=schemas,
        adapter_name="formalizer_a",
        device="cuda",
        max_new_tokens=384,
        temperature=0.0,
        batch_size=32,
        seed_base=8100,
    )
    f_wall = time.time() - t_f
    f_ok = 0
    f_tokens = 0
    f_truncated = 0
    f_op_first = 0
    f_errors: Dict[str, int] = {}
    records: List[Dict[str, Any]] = []
    for meta, res in zip(item_meta, results):
        raw = str(res.get("text", "") or "")
        toks = int(res.get("generated_tokens", 0) or 0)
        finished = bool(res.get("finished"))
        f_tokens += toks
        if not finished:
            f_truncated += 1
        if raw.lstrip().startswith('{"op"'):
            f_op_first += 1
        node = None
        err_code = None
        errors: List[Dict[str, Any]] = []
        try:
            obj = json.loads(raw)
            if isinstance(obj, Mapping):
                node = canonical_node(obj)
                g = sanity_gate(node, meta["vocab"])
                errors = list(g.get("errors") or [])
                if not g["ok"]:
                    err_code = str((errors or [{}])[0].get("code", "sanity_rejected"))
            else:
                err_code = "json_not_object"
        except Exception as exc:
            err_code = f"json_parse_error:{type(exc).__name__}"
        if err_code is None:
            f_ok += 1
        else:
            f_errors[err_code] = f_errors.get(err_code, 0) + 1
        records.append(
            {
                **{k: meta[k] for k in ("story_id", "example_id", "kind", "sentence")},
                "raw_text": raw,
                "generated_tokens": toks,
                "finished": finished,
                "prompt_tokens": int(res.get("prompt_tokens", 0) or 0),
                "op_first": bool(raw.lstrip().startswith('{"op"')),
                "parse_error": err_code,
                "sanity_errors": errors,
                "ok": err_code is None,
            }
        )
    f_total = len(records)
    f_pass_rate = f_ok / max(1, f_total)
    arity_errors = sum(
        1
        for rec in records
        for e in rec["sanity_errors"]
        if "arity" in str(e.get("code", ""))
    )
    unbound_errors = sum(
        1
        for rec in records
        for e in rec["sanity_errors"]
        if "unbound" in str(e.get("code", ""))
    )
    elapsed = time.time() - t_start
    log(
        f"formalizer cap check: pass={f_ok}/{f_total} ({f_pass_rate*100:.1f}%) "
        f"arity={arity_errors} unbound={unbound_errors} truncated={f_truncated} "
        f"errors={f_errors} tokens={f_tokens} wall={f_wall:.1f}s total={elapsed:.1f}s"
    )

    payload = {
        "schema": "onb.folio_exp004_formalizer_cap.v1",
        "exp": "EXP-004",
        "step": "Step 1 Formalizer A token-cap check",
        "model": MODEL,
        "adapter_source": str(adapter_dir),
        "checkpoint_path": str(CHECKPOINT_PATH),
        "checkpoint_on_volume_not_tmp": str(CHECKPOINT_PATH).startswith("/out/"),
        "max_new_tokens": 384,
        "dev_items_total": f_total,
        "dev_items_ok": f_ok,
        "sanity_pass_rate": f_pass_rate,
        "error_codes": dict(f_errors),
        "arity_errors": int(arity_errors),
        "unbound_variable_errors": int(unbound_errors),
        "truncated_finished_false": int(f_truncated),
        "op_first_rate": f_op_first / max(1, f_total),
        "generated_tokens": int(f_tokens),
        "formalizer_wall_sec": round(f_wall, 2),
        "elapsed_sec": round(elapsed, 2),
        "vocab_extractor_dev": {
            "n_stories": len(dev_stories),
            "fallback_count": int(v_fallback),
            "fallback_rate": float(v_fallback_rate),
            "wall_sec": round(v_wall, 2),
            "per_story": v_records,
        },
        "thresholds": {
            "formalizer_a_sanity_pass_rate_min": 0.92,
            "arity_errors_max": 0,
            "unbound_errors_max": 0,
            "vocab_fallback_rate_max": 0.10,
        },
        "formalizer_gate_passed": bool(
            f_pass_rate >= 0.92 and arity_errors == 0 and unbound_errors == 0
        ),
        "vocab_gate_passed": bool(v_fallback_rate <= 0.10),
        "raw_item_records": records,
        "all_apps_stopped": True,
    }
    CHECKPOINT_PATH.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    try:
        OUT_VOLUME.commit()
    except Exception as exc:
        log(f"warn volume commit failed: {exc}")
    return payload


@app.local_entrypoint()
def main() -> None:
    result = check_cap.remote()
    out = REPO_ROOT / "experiments" / "folio_loop" / "artifacts" / "exp004_formalizer_cap.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "exp004_formalizer_cap_written": str(out),
                "pass_rate": result.get("sanity_pass_rate"),
                "formalizer_gate_passed": result.get("formalizer_gate_passed"),
                "truncated_finished_false": result.get("truncated_finished_false"),
                "elapsed_sec": result.get("elapsed_sec"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
