#!/usr/bin/env python
"""EXP-005 recovery: 50-row deterministic stratified CoT k=4/k=2 within cap.

The all-in-one eval hit the internal wall deadline inside Formalizer k=4 and
checkpointed Vocab/Direct/Formalizer-k2 on the explicit /out Volume.  This app
runs only the label-stratified 50-row CoT subset (k=4 required, k=2 if the
remaining wall/budget guard permits) with fresh caches and early final-answer
stop.
"""
from __future__ import annotations

import collections
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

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
CHECKPOINT_PATH = OUT_ROOT / "checkpoints" / "exp005_cot_checkpoint.json"

# Conservative function-wall guard: observed eval app rate was
# $0.22027323 / ~900s app wall ~= $0.000245/s.  165s function + ~10s container
# startup ~= 175s -> ~$0.043, keeping total EXP-005 under $0.35
# ($0.29916242 prior). k=2 only starts if the remaining wall is comfortably
# enough for it.
MAX_COT_SECONDS = 165.0
COT_MAX_NEW_TOKENS = 88
COT_SUBSET_N = 50
COT_SUBSET_SEED = 20261225
BATCH_COT = 50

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

app = modal.App("onb-swarm-folio-exp005-dory2-cot")


@app.function(
    image=_IMAGE,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=400,
    volumes={
        "/root/.cache/huggingface": HF_VOLUME,
        "/out": OUT_VOLUME,
    },
)
def run_cot_subset() -> Dict[str, Any]:
    if "/root/onb-swarm" not in sys.path:
        sys.path.insert(0, "/root/onb-swarm")
    t_start = time.time()
    deadline = t_start + MAX_COT_SECONDS
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    logs: List[str] = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        logs.append(line)
        print(line, flush=True)
        with (EVAL_DIR / "exp005_cot.log").open("a", encoding="utf-8") as fh:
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

    (EVAL_DIR / "exp005_cot.log").write_text("", encoding="utf-8")
    import torch

    from experiments.folio_loop import dory2_eval as de
    from experiments.folio_loop.dory2_folio import stratefied_subset_ids
    from experiments.folio_loop.dory2_model import load_dory2_model
    from experiments.folio_loop.folio_data import baselines_prompt, parse_baseline_answer

    if not torch.cuda.is_available():
        raise RuntimeError("EXP-005 CoT requires GPU")
    data_dir = Path("/root/onb-swarm/experiments/folio_loop/data")
    val_inputs = json.loads((data_dir / "exp003_validation_inputs.json").read_text(encoding="utf-8"))
    val_labels = {
        str(k): str(v)
        for k, v in json.loads((data_dir / "exp003_validation_labels.json").read_text(encoding="utf-8")).items()
    }
    rows_by_id = {str(r["example_id"]): r for r in val_inputs}
    assert len(val_inputs) == 203 and len(val_labels) == 203
    cot_ids = stratefied_subset_ids(val_labels, COT_SUBSET_N, COT_SUBSET_SEED)
    cot_rows = [rows_by_id[eid] for eid in cot_ids]
    cot_label_counts = dict(collections.Counter(val_labels[eid] for eid in cot_ids))
    log(f"selected stratified subset n={len(cot_ids)} labels={cot_label_counts} ids={cot_ids}")

    t_load = time.time()
    tokenizer, model = load_dory2_model(MODEL, "cuda", torch.bfloat16, kernel="fla", local_files_only=True)
    torch.cuda.synchronize()
    load_sec = time.time() - t_load
    log(f"model loaded in {load_sec:.2f}s; elapsed={time.time()-t_start:.2f}s")
    checkpoint("model_loaded", model_load_sec=round(load_sec, 2), subset_ids=cot_ids,
               subset_label_counts=cot_label_counts, max_new_tokens=COT_MAX_NEW_TOKENS,
               early_stop_final_answer=True, batch_size=BATCH_COT, scope="deterministic_stratified_subset_50",
               subset_seed=COT_SUBSET_SEED)

    cot_prompts = [
        baselines_prompt(row["premises_lines"], row["conclusion"], cot=True)
        for row in cot_rows
    ]

    def cleanup() -> None:
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    def run_k(k: int) -> Dict[str, Any]:
        if time.time() >= deadline - 12.0:
            raise TimeoutError(f"deadline before cot_k{k}")
        torch.cuda.synchronize()
        t0 = time.time()
        results = de.generate_dory2_plain_batch(
            model, tokenizer, cot_prompts,
            enable_thinking=True,
            max_new_tokens=COT_MAX_NEW_TOKENS,
            batch_size=BATCH_COT,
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
            rows_out.append({
                "example_id": eid,
                "story_id": str(row["story_id"]),
                "text": raw,
                "prediction": str(pred),
                "parsed": parsed is not None,
                "generated_tokens": toks,
                "prompt_tokens": ptoks,
                "finished": finished,
                "early_stop_final_answer": True,
            })
        out = {
            "loop_count": k,
            "enable_thinking": True,
            "scope": "deterministic_stratified_subset_50",
            "subset_n": COT_SUBSET_N,
            "subset_seed": COT_SUBSET_SEED,
            "subset_label_counts": cot_label_counts,
            "ids": cot_ids,
            "n_rows": len(rows_out),
            "generated_tokens": total_tokens,
            "prompt_tokens": total_prompt_tokens,
            "unparsed": unparsed,
            "finished_false": finished_false,
            "wall_sec": round(wall, 3),
            "max_new_tokens": COT_MAX_NEW_TOKENS,
            "batch_size": BATCH_COT,
            "early_stop_final_answer": True,
            "predictions": preds,
            "rows": rows_out,
        }
        log(f"cot k={k}: rows={len(rows_out)} tokens={total_tokens} unparsed={unparsed} "
            f"finished_false={finished_false} wall={wall:.2f}s elapsed={time.time()-t_start:.2f}s")
        (EVAL_DIR / f"exp005_dory2_cot_k{k}.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        return out

    by_loop: Dict[str, Any] = {}
    try:
        c4 = run_k(4)
        by_loop["4"] = c4
        commit()
        checkpoint("cot_k4_done", cot_k4_tokens=c4["generated_tokens"],
                   cot_k4_wall_sec=c4["wall_sec"], cot_scope="deterministic_stratified_subset_50")
        cleanup()
        projected_k2 = float(c4["wall_sec"]) * 0.75 + 3.0
        rem = deadline - time.time()
        k2_ok = (projected_k2 + 8.0) <= rem
        log(f"k2 decision: remaining_wall={rem:.2f}s projected_k2={projected_k2:.2f}s run={k2_ok}")
        if k2_ok:
            try:
                c2 = run_k(2)
                by_loop["2"] = c2
                commit()
                checkpoint("cot_k2_done", cot_k2_tokens=c2["generated_tokens"],
                           cot_k2_wall_sec=c2["wall_sec"],
                           cot_scope="deterministic_stratified_subset_50")
                cleanup()
            except TimeoutError as exc:
                log(f"cot k=2 deadline skipped/failed: {exc}")
        else:
            log("cot k=2 skipped: remaining wall guard")
    except TimeoutError as exc:
        log(f"cot k=4 failed before completion: {exc}")
        raise

    summary = {
        "schema": "onb.folio_exp005_cot_recovery.v1",
        "model": MODEL,
        "scope": "deterministic_stratified_subset_50",
        "subset_n": COT_SUBSET_N,
        "subset_seed": COT_SUBSET_SEED,
        "ids": cot_ids,
        "subset_label_counts": cot_label_counts,
        "max_new_tokens": COT_MAX_NEW_TOKENS,
        "early_stop_final_answer": True,
        "batch_size": BATCH_COT,
        "model_load_sec": round(load_sec, 3),
        "total_wall_sec": round(time.time() - t_start, 3),
        "by_loop": {
            k: {kk: vv for kk, vv in block.items() if kk != "rows"}
            for k, block in by_loop.items()
        },
        "logs": logs,
        "checkpoint_path": str(CHECKPOINT_PATH),
        "checkpoint_on_volume_not_tmp": True,
    }
    (EVAL_DIR / "exp005_dory2_cot_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    commit()
    checkpoint("complete", cot_k_total_wall_sec=summary["total_wall_sec"],
               cot_scope=summary["scope"], loops=sorted(by_loop))
    return {"summary": summary, "full": by_loop}


@app.local_entrypoint()
def main() -> None:
    result = run_cot_subset.remote()
    out_dir = REPO_ROOT / "experiments" / "folio_loop"
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, block in result["full"].items():
        (out_dir / f"exp005_dory2_cot_k{k}.json").write_text(
            json.dumps(block, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    (out_dir / "exp005_dory2_cot_summary.json").write_text(
        json.dumps(result["summary"], ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    (out_dir / "exp005_cot.log").write_text(
        "\n".join(result["summary"]["logs"]) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "saved": sorted(f"exp005_dory2_cot_k{k}.json" for k in result["full"]),
        "total_wall_sec": result["summary"]["total_wall_sec"],
        "scope": result["summary"]["scope"],
    }, indent=2))


if __name__ == "__main__":
    main()
