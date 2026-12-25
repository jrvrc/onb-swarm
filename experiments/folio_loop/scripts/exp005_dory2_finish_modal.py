#!/usr/bin/env python
"""EXP-005 recovery 2 (user-approved extra budget): finish Formalizer k=4 and rerun CoT properly.

One all-in-one Modal L4 app, explicit /out Volume checkpointing:
  1. Formalizer k=4 on all 580 premise/conclusion items (batch 48, cap 96),
     reusing the persisted k=4 Vocab Extractor output from the first eval app.
  2. Deterministic 50-row stratified CoT subset, k=4 then k=2, with
     early_stop_final_answer=False (the earlier early-stop run terminated on
     the prompt's echoed "Final answer: True" phrase and is preserved locally
     as exp005_dory2_cot_earlystop_bad_k*.json for the audit trail).

The internal wall guard targets total EXP-005 spend <= ~$0.50 after the
user-approved extension (~+$0.15 vs $0.35).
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
CHECKPOINT_PATH = OUT_ROOT / "checkpoints" / "exp005_finish_checkpoint.json"
POLICY_PATH = Path("/root/onb-swarm/experiments/folio_loop/policy/folio_policy.db")

# User-approved extension: prior actual EXP-005 spend = $0.34832190.
# Keep total <= ~$0.50; conservative observed eval app rate ~$0.0002765/s.
MAX_FINISH_SECONDS = 520.0
FORMALIZER_BATCH = 48
FORMALIZER_MAX_NEW_TOKENS = 96
COT_BATCH = 50
COT_MAX_NEW_TOKENS = 88
COT_SUBSET_N = 50
COT_SUBSET_SEED = 20261225
COT_RESERVE_SECONDS = 150.0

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

app = modal.App("onb-swarm-folio-exp005-dory2-finish")


@app.function(
    image=_IMAGE,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=900,
    volumes={
        "/root/.cache/huggingface": HF_VOLUME,
        "/out": OUT_VOLUME,
    },
)
def finish_eval() -> Dict[str, Any]:
    if "/root/onb-swarm" not in sys.path:
        sys.path.insert(0, "/root/onb-swarm")
    t_start = time.time()
    deadline = t_start + MAX_FINISH_SECONDS
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    logs: List[str] = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        logs.append(line)
        print(line, flush=True)
        with (EVAL_DIR / "exp005_finish.log").open("a", encoding="utf-8") as fh:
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

    (EVAL_DIR / "exp005_finish.log").write_text("", encoding="utf-8")
    import torch

    from experiments.folio_loop import dory2_eval as de
    from experiments.folio_loop.dory2_folio import (
        parse_ast_text,
        stratefied_subset_ids,
    )
    from experiments.folio_loop.dory2_model import load_dory2_model
    from experiments.folio_loop.folio_data import (
        baselines_prompt,
        formalizer_prompt,
        parse_baseline_answer,
    )
    from onb_swarm.fol_compiler import (
        STATUS_CONSISTENT,
        STATUS_INCONSISTENT_PREMISES,
        STATUS_SANITY_REJECTED,
        STATUS_SOLVER_UNKNOWN,
        build_fol_ast_schema,
        solve_fol,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("EXP-005 recovery requires GPU")
    data_dir = Path("/root/onb-swarm/experiments/folio_loop/data")
    val_inputs = json.loads((data_dir / "exp003_validation_inputs.json").read_text(encoding="utf-8"))
    val_labels = {
        str(k): str(v)
        for k, v in json.loads((data_dir / "exp003_validation_labels.json").read_text(encoding="utf-8")).items()
    }
    stories: Dict[str, Dict[str, Any]] = {}
    for row in val_inputs:
        sid = str(row["story_id"])
        st = stories.setdefault(
            sid, {"story_id": sid, "premises_lines": list(row["premises_lines"]), "rows": []}
        )
        assert st["premises_lines"] == list(row["premises_lines"])
        st["rows"].append(row)
    story_ids = sorted(stories, key=lambda x: int(x))
    rows_by_id = {str(r["example_id"]): r for r in val_inputs}

    # Load persisted k=4 vocab produced by the first eval app.
    prev_vocab = json.loads(
        (EVAL_DIR / "exp005_dory2_vocab_k4.json").read_text(encoding="utf-8")
    )
    vocab_map = {sid: prev_vocab["per_story"][sid]["vocab"] for sid in story_ids}
    log(f"loaded persisted vocab k=4 for {len(vocab_map)} stories")

    t_load = time.time()
    tokenizer, model = load_dory2_model(
        MODEL, "cuda", torch.bfloat16, kernel="fla", local_files_only=True
    )
    torch.cuda.synchronize()
    load_sec = time.time() - t_load
    log(f"model loaded in {load_sec:.2f}s elapsed={time.time()-t_start:.2f}s")
    checkpoint("model_loaded", model_load_sec=round(load_sec, 2))

    def cleanup_cuda() -> None:
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    def write_jsonl(name: str, rows: List[Dict[str, Any]]) -> None:
        with (EVAL_DIR / name).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    return_payload: Dict[str, Any] = {
        "schema": "onb.folio_exp005_finish.v1",
        "model": MODEL,
        "model_load_sec": round(load_sec, 3),
        "formalizer_k4": None,
        "cot": {},
        "logs": logs,
        "checkpoint_path": str(CHECKPOINT_PATH),
        "checkpoint_on_volume_not_tmp": True,
    }

    # ---- 1. Formalizer k=4 (full 580 items), reserve CoT time ----
    form_deadline = min(deadline - COT_RESERVE_SECONDS, deadline)
    schema_cache: Dict[str, Dict[str, Any]] = {}
    item_meta: List[Dict[str, Any]] = []
    f_prompts: List[str] = []
    f_schemas: List[Dict[str, Any]] = []
    for sid in story_ids:
        vocab = vocab_map[sid]
        schema_cache[sid] = build_fol_ast_schema(
            vocab, max_depth=6, max_quantifier_depth=3
        )
        schema = schema_cache[sid]
        st = stories[sid]
        for ci, line in enumerate(st["premises_lines"]):
            item_meta.append({
                "story_id": sid, "kind": "premise", "index": int(ci),
                "example_id": None, "sentence": str(line),
            })
            f_prompts.append(formalizer_prompt(line, vocab))
            f_schemas.append(schema)
        for row in st["rows"]:
            eid = str(row["example_id"])
            item_meta.append({
                "story_id": sid, "kind": "conclusion", "index": None,
                "example_id": eid, "sentence": str(row["conclusion"]),
            })
            f_prompts.append(formalizer_prompt(row["conclusion"], vocab))
            f_schemas.append(schema)
    log(f"formalizer k=4: batching {len(f_prompts)} items batch={FORMALIZER_BATCH} "
        f"form_deadline_in={form_deadline - time.time():.1f}s")
    torch.cuda.synchronize()
    t0 = time.time()
    try:
        f_results = de.decode_dory2_constrained_batch(
            model, tokenizer, f_prompts,
            schemas=f_schemas,
            enable_thinking=False,
            max_new_tokens=FORMALIZER_MAX_NEW_TOKENS,
            batch_size=FORMALIZER_BATCH,
            num_loops=4,
            device="cuda",
            temperature=0.0,
            seed_base=3104,
            max_seq_len=768,
            deadline=form_deadline,
        )
    except TimeoutError as exc:
        log(f"formalizer k=4 ABORTED at reserved deadline: {exc}")
        f_results = None
    if f_results is not None:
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
            items.append({
                **meta_i, "raw_text": raw, "generated_tokens": toks,
                "prompt_tokens": ptoks, "finished": finished,
                "parse_error": err, "sanity_errors": errors, "ast": ast,
            })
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
        outcome_counts = collections.Counter(
            str(rec["status"]) for rec in row_predictions.values()
        )
        for key in (STATUS_CONSISTENT, STATUS_SANITY_REJECTED,
                    STATUS_INCONSISTENT_PREMISES, STATUS_SOLVER_UNKNOWN):
            outcome_counts.setdefault(key, 0)
        (EVAL_DIR / "exp005_dory2_formalizer_k4_summary.json").write_text(
            json.dumps({
                "loop_count": 4, "enable_thinking": False, "n_rows": len(row_predictions),
                "n_items": len(items), "items_total": len(items),
                "items_parsed_sanity_ok": parsed_ok,
                "parsed_rate": parsed_ok / max(1, len(items)),
                "parse_error_count": len(items) - parsed_ok,
                "error_codes": error_codes,
                "truncated_finished_false": finished_false,
                "generated_tokens": total_tokens,
                "prompt_tokens": total_prompt_tokens,
                "wall_sec": round(wall, 3), "solve_wall_sec": round(solve_wall, 3),
                "max_new_tokens": FORMALIZER_MAX_NEW_TOKENS,
                "batch_size": FORMALIZER_BATCH,
                "solver_outcomes": dict(outcome_counts),
                "row_predictions": row_predictions,
            }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        write_jsonl("exp005_dory2_formalizer_items_k4.jsonl", items)
        (EVAL_DIR / "exp005_dory2_formalizer_rows_k4.json").write_text(
            json.dumps({
                "loop_count": 4, "n_rows": len(row_predictions),
                "row_predictions": row_predictions,
            }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        log(f"formalizer k=4: items={len(items)} parsed={parsed_ok}/{len(items)} "
            f"trunc={finished_false} tokens={total_tokens} wall={wall:.2f}s "
            f"solve={solve_wall:.2f}s outcomes={dict(outcome_counts)} "
            f"max_alloc={torch.cuda.max_memory_allocated()/2**20:.0f}MB "
            f"elapsed={time.time()-t_start:.2f}s")
        return_payload["formalizer_k4"] = {
            "loop_count": 4, "n_rows": len(row_predictions), "n_items": len(items),
            "items_total": len(items), "items_parsed_sanity_ok": parsed_ok,
            "parsed_rate": parsed_ok / max(1, len(items)),
            "parse_error_count": len(items) - parsed_ok, "error_codes": error_codes,
            "truncated_finished_false": finished_false,
            "generated_tokens": total_tokens, "prompt_tokens": total_prompt_tokens,
            "wall_sec": round(wall, 3), "solve_wall_sec": round(solve_wall, 3),
            "max_new_tokens": FORMALIZER_MAX_NEW_TOKENS, "batch_size": FORMALIZER_BATCH,
            "solver_outcomes": dict(outcome_counts),
            "row_predictions": row_predictions,
            "items": items,
        }
        commit()
        checkpoint("formalizer_k4_done", formalizer_items=len(items),
                   formalizer_parsed=parsed_ok, formalizer_tokens=total_tokens,
                   formalizer_wall_sec=round(wall, 2),
                   formalizer_solve_wall_sec=round(solve_wall, 2),
                   solver_outcomes=dict(outcome_counts))
        del f_results, items, item_meta, f_prompts, f_schemas, schema_cache
        cleanup_cuda()

    # ---- 2. Corrected CoT subset (early_stop disabled), k=4 then k=2 ----
    cot_ids = stratefied_subset_ids(val_labels, COT_SUBSET_N, COT_SUBSET_SEED)
    cot_rows = [rows_by_id[eid] for eid in cot_ids]
    cot_label_counts = dict(collections.Counter(val_labels[eid] for eid in cot_ids))
    cot_prompts = [
        baselines_prompt(row["premises_lines"], row["conclusion"], cot=True)
        for row in cot_rows
    ]
    log(f"cot subset n={len(cot_ids)} labels={cot_label_counts} early_stop=False")
    by_loop: Dict[str, Any] = {}

    def run_cot(k: int) -> Dict[str, Any]:
        if time.time() >= deadline - 8.0:
            raise TimeoutError(f"deadline before cot_k{k}")
        torch.cuda.synchronize()
        t0 = time.time()
        results = de.generate_dory2_plain_batch(
            model, tokenizer, cot_prompts,
            enable_thinking=True,
            max_new_tokens=COT_MAX_NEW_TOKENS,
            batch_size=COT_BATCH,
            num_loops=k,
            device="cuda",
            temperature=0.0,
            max_seq_len=512,
            early_stop_final_answer=False,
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
                "example_id": eid, "story_id": str(row["story_id"]),
                "text": raw, "prediction": str(pred), "parsed": parsed is not None,
                "generated_tokens": toks, "prompt_tokens": ptoks,
                "finished": finished, "early_stop_final_answer": False,
            })
        out = {
            "loop_count": k, "enable_thinking": True,
            "scope": "deterministic_stratified_subset_50",
            "subset_n": COT_SUBSET_N, "subset_seed": COT_SUBSET_SEED,
            "subset_label_counts": cot_label_counts, "ids": cot_ids,
            "n_rows": len(rows_out), "generated_tokens": total_tokens,
            "prompt_tokens": total_prompt_tokens, "unparsed": unparsed,
            "finished_false": finished_false, "wall_sec": round(wall, 3),
            "max_new_tokens": COT_MAX_NEW_TOKENS, "batch_size": COT_BATCH,
            "early_stop_final_answer": False,
            "predictions": preds, "rows": rows_out,
        }
        (EVAL_DIR / f"exp005_dory2_cot_k{k}.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        log(f"cot k={k}: rows={len(rows_out)} tokens={total_tokens} "
            f"unparsed={unparsed} finished_false={finished_false} "
            f"wall={wall:.2f}s elapsed={time.time()-t_start:.2f}s")
        return out

    for k in (4, 2):
        try:
            block = run_cot(k)
            by_loop[str(k)] = block
            return_payload["cot"][str(k)] = block
            commit()
            checkpoint(f"cot_k{k}_done", cot_scope="deterministic_stratified_subset_50",
                       cot_tokens=block["generated_tokens"],
                       cot_wall_sec=block["wall_sec"])
            cleanup_cuda()
        except TimeoutError as exc:
            log(f"cot k={k} skipped/timeout: {exc}")
            break

    return_payload["total_wall_sec"] = round(time.time() - t_start, 3)
    (EVAL_DIR / "exp005_dory2_finish_summary.json").write_text(
        json.dumps({k: v for k, v in return_payload.items() if k not in ("formalizer_k4", "cot", "logs")} |
                   {
                       "formalizer_k4": {
                           kk: vv for kk, vv in return_payload["formalizer_k4"].items()
                           if kk not in ("items", "row_predictions")
                       } if return_payload["formalizer_k4"] else None,
                       "cot": {
                           k: {kk: vv for kk, vv in v.items() if kk != "rows"}
                           for k, v in return_payload["cot"].items()
                       },
                       "logs": logs,
                   }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    commit()
    checkpoint("complete", total_wall_sec=return_payload["total_wall_sec"],
               formalizer_k4_done=return_payload["formalizer_k4"] is not None,
               cot_loops=sorted(by_loop))
    return return_payload


@app.local_entrypoint()
def main() -> None:
    payload = finish_eval.remote()
    out_dir = REPO_ROOT / "experiments" / "folio_loop"
    form = payload.get("formalizer_k4")
    if form:
        items = form.get("items", [])
        with (out_dir / "exp005_dory2_formalizer_items_k4.jsonl").open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
        (out_dir / "exp005_dory2_formalizer_rows_k4.json").write_text(
            json.dumps({
                "loop_count": 4, "n_rows": form["n_rows"],
                "row_predictions": form["row_predictions"],
            }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        (out_dir / "exp005_dory2_formalizer_k4_summary.json").write_text(
            json.dumps({k: v for k, v in form.items() if k not in ("items", "row_predictions")},
                       ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for k, block in payload.get("cot", {}).items():
        (out_dir / f"exp005_dory2_cot_k{k}.json").write_text(
            json.dumps(block, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    (out_dir / "exp005_finish.log").write_text("\n".join(payload.get("logs", [])) + "\n", encoding="utf-8")
    print(json.dumps({
        "formalizer_k4_done": form is not None,
        "formalizer_k4_items": (form or {}).get("items_total"),
        "formalizer_k4_wall_sec": (form or {}).get("wall_sec"),
        "cot_loops": sorted(payload.get("cot", {})),
        "total_wall_sec": payload.get("total_wall_sec"),
    }, indent=2))


if __name__ == "__main__":
    main()
