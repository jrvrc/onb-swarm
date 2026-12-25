#!/usr/bin/env python
"""EXP-005 final recovery (user-approved): complete Formalizer k=4 on 580 items.

Batch-by-batch (48) constrained decode with per-batch progress saved on the
explicit /out Volume, so a wall-deadline abort preserves completed batches for
a cheap resume.  Reuses persisted vocab k=4, runs Z3 after all items parse.
"""
from __future__ import annotations

import collections
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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
CHECKPOINT_PATH = OUT_ROOT / "checkpoints" / "exp005_formalizer_k4_checkpoint.json"
PROGRESS_PATH = EVAL_DIR / "exp005_formalizer_k4_progress.json"
POLICY_PATH = Path("/root/onb-swarm/experiments/folio_loop/policy/folio_policy.db")

MAX_SECONDS = 480.0
BATCH_SIZE = 48
MAX_NEW_TOKENS = 96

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
        "torch==2.8.0", "triton==3.4.0", "fla-core==0.6.2", "einops",
        "transformers>=4.57.0,<5", "accelerate==1.1.1", "peft>=0.13",
        "huggingface_hub>=0.34.0,<1", "safetensors>=0.4.5", "numpy<2.3",
        "pyyaml>=6.0", "xgrammar>=0.1.10", "z3-solver>=4.12",
    )
    .pip_install("git+https://github.com/jrvrc/open-neural-bus.git@v1.1.0")
    .add_local_dir(
        str(REPO_ROOT), remote_path="/root/onb-swarm", copy=True,
        ignore=_ignore_build_path,
    )
    .run_commands("pip install --no-deps -e /root/onb-swarm")
)

app = modal.App("onb-swarm-folio-exp005-dory2-formalizer-k4")


@app.function(
    image=_IMAGE,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=800,
    volumes={
        "/root/.cache/huggingface": HF_VOLUME,
        "/out": OUT_VOLUME,
    },
)
def finish_formalizer_k4() -> Dict[str, Any]:
    if "/root/onb-swarm" not in sys.path:
        sys.path.insert(0, "/root/onb-swarm")
    t_start = time.time()
    deadline = t_start + MAX_SECONDS
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    logs: List[str] = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        logs.append(line)
        print(line, flush=True)
        with (EVAL_DIR / "exp005_formalizer_k4.log").open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def commit() -> None:
        try:
            OUT_VOLUME.commit()
        except Exception as exc:
            log(f"warn volume commit failed: {exc}")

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

    (EVAL_DIR / "exp005_formalizer_k4.log").write_text("", encoding="utf-8")
    import torch

    from experiments.folio_loop import dory2_eval as de
    from experiments.folio_loop.dory2_folio import parse_ast_text
    from experiments.folio_loop.dory2_model import load_dory2_model
    from experiments.folio_loop.folio_data import formalizer_prompt
    from onb_swarm.fol_compiler import (
        STATUS_CONSISTENT,
        STATUS_INCONSISTENT_PREMISES,
        STATUS_SANITY_REJECTED,
        STATUS_SOLVER_UNKNOWN,
        build_fol_ast_schema,
        solve_fol,
    )

    data_dir = Path("/root/onb-swarm/experiments/folio_loop/data")
    val_inputs = json.loads((data_dir / "exp003_validation_inputs.json").read_text(encoding="utf-8"))
    stories: Dict[str, Dict[str, Any]] = {}
    for row in val_inputs:
        sid = str(row["story_id"])
        st = stories.setdefault(
            sid, {"story_id": sid, "premises_lines": list(row["premises_lines"]), "rows": []}
        )
        assert st["premises_lines"] == list(row["premises_lines"])
        st["rows"].append(row)
    story_ids = sorted(stories, key=lambda x: int(x))
    prev_vocab = json.loads((EVAL_DIR / "exp005_dory2_vocab_k4.json").read_text(encoding="utf-8"))
    vocab_map = {sid: prev_vocab["per_story"][sid]["vocab"] for sid in story_ids}

    item_meta: List[Dict[str, Any]] = []
    prompts: List[str] = []
    schemas: List[Dict[str, Any]] = []
    schema_cache: Dict[str, Dict[str, Any]] = {}
    for sid in story_ids:
        vocab = vocab_map[sid]
        schema_cache[sid] = build_fol_ast_schema(vocab, max_depth=6, max_quantifier_depth=3)
        schema = schema_cache[sid]
        st = stories[sid]
        for ci, line in enumerate(st["premises_lines"]):
            item_meta.append({
                "story_id": sid, "kind": "premise", "index": int(ci),
                "example_id": None, "sentence": str(line),
            })
            prompts.append(formalizer_prompt(line, vocab))
            schemas.append(schema)
        for row in st["rows"]:
            eid = str(row["example_id"])
            item_meta.append({
                "story_id": sid, "kind": "conclusion", "index": None,
                "example_id": eid, "sentence": str(row["conclusion"]),
            })
            prompts.append(formalizer_prompt(row["conclusion"], vocab))
            schemas.append(schema)
    n_items = len(item_meta)
    assert n_items == 580

    progress: Dict[str, Any] = {}
    if PROGRESS_PATH.is_file():
        try:
            prev = json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
            if int(prev.get("n_items", 0)) == n_items:
                progress = {str(k): v for k, v in (prev.get("items") or {}).items()}
                log(f"resumed {len(progress)}/{n_items} completed items from {PROGRESS_PATH}")
        except Exception as exc:
            log(f"warn could not read progress: {exc}")
    if not PROGRESS_PATH.is_file() or not progress:
        PROGRESS_PATH.write_text(json.dumps({"n_items": n_items, "items": {}}) + "\n", encoding="utf-8")
        commit()

    remaining = [i for i in range(n_items) if str(i) not in progress]
    t_load = time.time()
    tokenizer, model = load_dory2_model(
        MODEL, "cuda", torch.bfloat16, kernel="fla", local_files_only=True
    )
    torch.cuda.synchronize()
    load_sec = time.time() - t_load
    log(f"loaded model in {load_sec:.2f}s; remaining={len(remaining)}/{n_items} "
        f"deadline_in={deadline-time.time():.1f}s")
    checkpoint("model_loaded", model_load_sec=round(load_sec, 2),
               remaining_items=len(remaining), completed_items=len(progress))

    def cleanup_cuda() -> None:
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    def save_progress() -> None:
        PROGRESS_PATH.write_text(
            json.dumps({"n_items": n_items, "items": progress}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    # Sort remaining items by rendered prompt token length so each batch has
    # similar lengths; deterministic order is only a batching detail.
    if remaining:
        lengths = {
            i: len(de._prompt_ids_and_tokens(tokenizer, prompts[i], False))
            for i in remaining
        }
        ordered = sorted(remaining, key=lambda i: (lengths[i], i))
    else:
        ordered = []

    n_batches = (len(ordered) + BATCH_SIZE - 1) // BATCH_SIZE
    aborted = False
    for b_idx in range(n_batches):
        if time.time() >= deadline - 4.0:
            log(f"deadline before batch {b_idx+1}/{n_batches}; aborting with progress saved")
            aborted = True
            break
        batch_idxs = ordered[b_idx * BATCH_SIZE : (b_idx + 1) * BATCH_SIZE]
        torch.cuda.synchronize()
        t0 = time.time()
        try:
            b_results = de.decode_dory2_constrained_batch(
                model, tokenizer, [prompts[i] for i in batch_idxs],
                schemas=[schemas[i] for i in batch_idxs],
                enable_thinking=False,
                max_new_tokens=MAX_NEW_TOKENS,
                batch_size=len(batch_idxs),
                num_loops=4,
                device="cuda",
                temperature=0.0,
                seed_base=3104,
                max_seq_len=768,
                deadline=deadline,
            )
        except TimeoutError as exc:
            log(f"timeout inside batch {b_idx+1}/{n_batches}: {exc}; progress saved")
            aborted = True
            break
        torch.cuda.synchronize()
        wall = time.time() - t0
        for global_i, res in zip(batch_idxs, b_results):
            meta = item_meta[global_i]
            raw = str(res.get("text", "") or "")
            ast, err, errors = parse_ast_text(raw, vocab_map[meta["story_id"]])
            progress[str(global_i)] = {
                "raw_text": raw,
                "generated_tokens": int(res.get("generated_tokens", 0) or 0),
                "prompt_tokens": int(res.get("prompt_tokens", 0) or 0),
                "finished": bool(res.get("finished")),
                "parse_error": err,
                "sanity_errors": errors,
                "ast": ast,
            }
        save_progress()
        commit()
        log(f"batch {b_idx+1}/{n_batches}: rows={len(batch_idxs)} wall={wall:.2f}s "
            f"completed={len(progress)}/{n_items} elapsed={time.time()-t_start:.2f}s")
        cleanup_cuda()

    checkpoint("batches_done" if not aborted else "batches_partial",
               completed_items=len(progress), n_items=n_items, aborted=aborted)

    if len(progress) < n_items:
        return {
            "schema": "onb.folio_exp005_formalizer_k4.v1",
            "complete": False,
            "completed_items": len(progress),
            "n_items": n_items,
            "max_seconds": MAX_SECONDS,
            "logs": logs,
            "checkpoint_path": str(CHECKPOINT_PATH),
        }

    # All raw items present: parse results already computed; solve Z3 all rows.
    items: List[Dict[str, Any]] = []
    parsed_ok = 0
    yielded_tokens = prompt_tokens_total = finished_false = 0
    error_codes: Dict[str, int] = {}
    for i, meta in enumerate(item_meta):
        rec = progress[str(i)]
        if rec.get("parse_error") is None:
            parsed_ok += 1
        else:
            error_codes[str(rec["parse_error"])] = error_codes.get(str(rec["parse_error"]), 0) + 1
        if not rec.get("finished"):
            finished_false += 1
        yielded_tokens += int(rec.get("generated_tokens", 0) or 0)
        prompt_tokens_total += int(rec.get("prompt_tokens", 0) or 0)
        items.append({**meta, **rec})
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
            for it in by_story[sid] if it["kind"] == "conclusion"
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
                result = solve_fol(prem_asts, c_ast, vocab, policy_path=POLICY_PATH)
            status = str(result.get("status"))
            pred = result.get("label") if status == STATUS_CONSISTENT else None
            row_predictions[eid] = {
                "example_id": row["example_id"], "story_id": row["story_id"],
                "status": status, "z3_label": result.get("label"),
                "prediction": str(pred or "Uncertain"),
                "conclusion_parse_error": crec.get("parse_error"),
                "conclusion_tokens": int(crec.get("generated_tokens", 0) or 0),
                "conclusion_finished": bool(crec.get("finished")),
                "result": result,
            }
    solve_wall = time.time() - t_solve
    outcome_counts = collections.Counter(str(rec["status"]) for rec in row_predictions.values())
    for key in (STATUS_CONSISTENT, STATUS_SANITY_REJECTED,
                STATUS_INCONSISTENT_PREMISES, STATUS_SOLVER_UNKNOWN):
        outcome_counts.setdefault(key, 0)
    summary = {
        "loop_count": 4, "enable_thinking": False, "n_rows": len(row_predictions),
        "n_items": len(items), "items_total": len(items),
        "items_parsed_sanity_ok": parsed_ok,
        "parsed_rate": parsed_ok / max(1, len(items)),
        "parse_error_count": len(items) - parsed_ok,
        "error_codes": error_codes,
        "truncated_finished_false": finished_false,
        "generated_tokens": yielded_tokens,
        "prompt_tokens": prompt_tokens_total,
        "wall_sec": None,
        "solve_wall_sec": round(solve_wall, 3),
        "max_new_tokens": MAX_NEW_TOKENS, "batch_size": BATCH_SIZE,
        "solver_outcomes": dict(outcome_counts),
        "resumed_items": n_items - len(remaining),
        "row_predictions": row_predictions,
    }
    with (EVAL_DIR / "exp005_dory2_formalizer_items_k4.jsonl").open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False, separators=(",", ":")) + "\n")
    (EVAL_DIR / "exp005_dory2_formalizer_rows_k4.json").write_text(
        json.dumps({"loop_count": 4, "n_rows": len(row_predictions),
                    "row_predictions": row_predictions}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    (EVAL_DIR / "exp005_dory2_formalizer_k4_summary.json").write_text(
        json.dumps({k: v for k, v in summary.items() if k != "row_predictions"},
                   ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
    )
    commit()
    log(f"formalizer k=4 COMPLETE: parsed={parsed_ok}/{len(items)} trunc={finished_false} "
        f"tokens={yielded_tokens} solve={solve_wall:.2f}s outcomes={dict(outcome_counts)} "
        f"total_elapsed={time.time()-t_start:.2f}s")
    checkpoint("complete", formalizer_items=len(items), formalizer_parsed=parsed_ok,
               formalizer_tokens=yielded_tokens, solver_outcomes=dict(outcome_counts),
               total_wall_sec=round(time.time() - t_start, 2))
    return {
        "schema": "onb.folio_exp005_formalizer_k4.v1",
        "complete": True,
        "summary": {**summary, "total_wall_sec": round(time.time() - t_start, 3)},
        "items": items,
        "row_predictions": row_predictions,
        "logs": logs,
        "checkpoint_path": str(CHECKPOINT_PATH),
    }


@app.local_entrypoint()
def main() -> None:
    payload = finish_formalizer_k4.remote()
    out_dir = REPO_ROOT / "experiments" / "folio_loop"
    (out_dir / "exp005_formalizer_k4.log").write_text("\n".join(payload.get("logs", [])) + "\n", encoding="utf-8")
    if payload.get("complete"):
        items = payload.get("items", [])
        with (out_dir / "exp005_dory2_formalizer_items_k4.jsonl").open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
        (out_dir / "exp005_dory2_formalizer_rows_k4.json").write_text(
            json.dumps({"loop_count": 4, "n_rows": payload["summary"]["n_rows"],
                        "row_predictions": payload["row_predictions"]},
                       ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
        )
        summary = {k: v for k, v in payload["summary"].items() if k != "row_predictions"}
        (out_dir / "exp005_dory2_formalizer_k4_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        print(json.dumps({
            "complete": True,
            "items_total": summary["items_total"],
            "items_parsed_sanity_ok": summary["items_parsed_sanity_ok"],
            "parsed_rate": summary["parsed_rate"],
            "truncated_finished_false": summary["truncated_finished_false"],
            "generated_tokens": summary["generated_tokens"],
            "solver_outcomes": summary["solver_outcomes"],
            "total_wall_sec": summary.get("total_wall_sec"),
        }, indent=2))
    else:
        print(json.dumps({
            "complete": False,
            "completed_items": payload.get("completed_items"),
            "n_items": payload.get("n_items"),
        }, indent=2))


if __name__ == "__main__":
    main()
