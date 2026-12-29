#!/usr/bin/env python3
"""EXP-010 Phase 3a zero-training evaluation with BloodOracle repair loop.

Runs on one GPU (or CPU for smoke tests).  Loads a saved Phase 2 Stage-B
adapter onto the base Qwen2.5-Coder-1.5B-Instruct model, generates greedy
pass-1 predictions on either the rich-context dev split or the original Phase 2
prompt, scores each body with the pinned BloodOracle, and optionally runs up
to two temperature=0.3 repair retries with rollback_on_regress.

No training, no adapter modification, no test.jsonl access.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

# Make sibling modules importable both locally and on Kaggle.
THIS_DIR = Path(__file__).resolve().parent
for p in (str(THIS_DIR), str(THIS_DIR.parent.parent / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from phase3a import (  # noqa: E402
    MAX_RETRIES,
    PASS1_MAX_NEW_TOKENS,
    REPAIR_TEMPERATURE,
    REPAIR_TOP_P,
    build_repair_prompt,
    extract_body,
    sha256_file,
    verdict_summary,
)

try:
    from experiments.blood_swarm.dataset import (  # type: ignore
        assemble_candidate_source,
        discover_packages,
        package_sandbox_files,
    )
except Exception:
    from dataset import (  # type: ignore
        assemble_candidate_source,
        discover_packages,
        package_sandbox_files,
    )

try:
    from onb_swarm.blood_oracle import BloodOracle  # type: ignore
except Exception:
    from phase3a_blood_oracle import BloodOracle  # type: ignore


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
        fh.flush()


def rank_distribution(rows: Sequence[Mapping[str, Any]], key: str = "rank") -> Dict[str, int]:
    counts = Counter(f"{float(r.get(key) or 0.0):.2f}" for r in rows)
    return {k: int(counts.get(k, 0)) for k in ("0.00", "0.25", "0.60", "1.00")}


def rank_by_mode(rows: Sequence[Mapping[str, Any]], key: str = "rank") -> Dict[str, Dict[str, int]]:
    out: Dict[str, Counter] = {}
    for row in rows:
        mode = str(row.get("mode") or "unknown")
        out.setdefault(mode, Counter())[f"{float(row.get(key) or 0.0):.2f}"] += 1
    return {
        mode: {k: int(cnt.get(k, 0)) for k in ("0.00", "0.25", "0.60", "1.00")}
        for mode, cnt in sorted(out.items())
    }


def load_model_and_tokenizer(
    *,
    model_name: str,
    adapter_dir: Path,
    data_dir: Optional[Path],
    device_index: int = 0,
):
    import torch

    if data_dir is not None and str(data_dir) not in sys.path:
        sys.path.insert(0, str(data_dir))
    import phase2_train as p2  # type: ignore

    p2._neutralize_incompatible_torchao()
    device = torch.device(f"cuda:{device_index}" if torch.cuda.is_available() else "cpu")
    tokenizer = p2.load_tokenizer(model_name)
    base = p2.load_base_model(model_name, device=device)
    from peft import PeftModel  # type: ignore

    try:
        model = PeftModel.from_pretrained(
            base, str(adapter_dir), autocast_adapter_dtype=True
        )
    except TypeError:
        model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        try:
            model.get_base_model().gradient_checkpointing_disable()
        except Exception:
            pass
    if hasattr(model, "config"):
        model.config.use_cache = True
    return model, tokenizer, device


def generate_once(
    model: Any,
    tokenizer: Any,
    prompt: str,
    device: Any,
    *,
    max_new_tokens: int,
    do_sample: bool,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    import torch

    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": str(prompt)}],
        tokenize=False,
        add_generation_prompt=True,
    )
    input_ids = tokenizer(rendered, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    kwargs: Dict[str, Any] = {
        "input_ids": input_ids,
        "max_new_tokens": int(max_new_tokens),
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "do_sample": bool(do_sample),
    }
    if do_sample:
        if seed is not None:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
        kwargs["temperature"] = float(temperature if temperature is not None else REPAIR_TEMPERATURE)
        kwargs["top_p"] = float(top_p if top_p is not None else REPAIR_TOP_P)
        if top_k is not None:
            kwargs["top_k"] = int(top_k)
    t0 = time.monotonic()
    with torch.inference_mode():
        generated = model.generate(**kwargs)
    wall = time.monotonic() - t0
    new_ids = generated[0, input_ids.shape[1]:].detach().cpu().tolist()
    text = tokenizer.decode(new_ids, skip_special_tokens=False)
    clean = tokenizer.decode(new_ids, skip_special_tokens=True)
    return {
        "rendered_prompt": rendered,
        "input_tokens": int(input_ids.shape[1]),
        "max_new_tokens": int(max_new_tokens),
        "do_sample": bool(do_sample),
        "temperature": float(temperature) if do_sample and temperature is not None else (0.0 if not do_sample else None),
        "top_p": float(top_p) if do_sample and top_p is not None else None,
        "top_k": int(top_k) if do_sample and top_k is not None else None,
        "seed": int(seed) if seed is not None else None,
        "generated_token_ids": [int(x) for x in new_ids],
        "generated_tokens": int(len(new_ids)),
        "hit_max_new_tokens": bool(len(new_ids) >= int(max_new_tokens)),
        "generated_text": text,
        "generated_text_clean": clean,
        "wall_s": float(wall),
    }


def run_arm(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir) if args.data_dir else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(Path(args.dev_jsonl))
    blood_repo = Path(args.blood_repo)
    adapter_dir = Path(args.adapter_dir)
    if not adapter_dir.is_dir():
        raise SystemExit(f"missing adapter dir: {adapter_dir}")
    adapter_sha = sha256_file(adapter_dir / "adapter_model.safetensors")
    blood_bin = Path(args.blood_bin)
    if not blood_bin.is_file():
        raise SystemExit(f"missing blood binary: {blood_bin}")
    blood_sha = sha256_file(blood_bin)

    packages = {str(p["prefix"]): p for p in discover_packages(blood_repo)}
    pkg_files_cache: Dict[str, Dict[str, str]] = {}

    def files_for(task: Mapping[str, Any]) -> Dict[str, str]:
        prefix = str(task["package"])
        if prefix not in pkg_files_cache:
            if prefix not in packages:
                raise KeyError(f"package {prefix!r} not found under {blood_repo}")
            pkg_files_cache[prefix] = package_sandbox_files(packages[prefix], blood_repo)
        return dict(pkg_files_cache[prefix])

    oracle = BloodOracle(blood_bin=str(blood_bin), timeout_s=float(args.oracle_timeout))

    def check_body(task: Mapping[str, Any], body: str) -> Any:
        files = files_for(task)
        rel = str(task["file"])
        files[rel] = assemble_candidate_source(
            files[rel],
            int(task["target_inner_start"]),
            int(task["target_inner_end"]),
            str(body or ""),
        )
        state: Dict[str, Any] = {
            "files": files,
            "mode": str(task["mode"]),
            "timeout_s": float(args.oracle_timeout),
        }
        if task.get("test_names"):
            state["tests"] = list(task["test_names"])
        return oracle.check(state)

    started = time.monotonic()
    summary_path = out_dir / "arm_summary.json"
    summary: Dict[str, Any] = {
        "schema": "onb.blood_phase3a.arm_summary.v1",
        "status": "RUNNING",
        "started_at": utc_now(),
        "finished_at": None,
        "arm": args.arm,
        "run_mode": args.run_mode,
        "dev_jsonl": str(args.dev_jsonl),
        "dev_sha256": sha256_file(Path(args.dev_jsonl)),
        "adapter_dir": str(adapter_dir),
        "adapter_model_sha256": adapter_sha,
        "blood_bin": str(blood_bin),
        "blood_bin_sha256": blood_sha,
        "max_new_tokens": int(args.max_new_tokens),
        "use_repair": bool(args.repair),
        "max_retries": int(args.max_retries) if args.repair else 0,
        "repair_temperature": float(args.repair_temperature) if args.repair else None,
        "repair_top_p": float(args.repair_top_p) if args.repair else None,
        "repair_seed_base": int(args.repair_seed_base),
        "test_jsonl_loaded_or_evaluated": False,
        "n": len(rows),
    }
    write_json(summary_path, summary)

    pass1_path = out_dir / "pass1_preds.jsonl"
    retry_path = out_dir / "retry_preds.jsonl"
    results_path = out_dir / "task_results.jsonl"
    for p in (pass1_path, retry_path, results_path):
        if p.exists():
            p.unlink()

    try:
        print(
            f"[phase3a-eval] loading model arm={args.arm} run_mode={args.run_mode} "
            f"adapter={adapter_dir} device_index={args.device_index}",
            flush=True,
        )
        model, tokenizer, device = load_model_and_tokenizer(
            model_name=args.model,
            adapter_dir=adapter_dir,
            data_dir=data_dir,
            device_index=int(args.device_index),
        )
        summary["device"] = str(device)
        summary["model_load_done_at"] = utc_now()
        write_json(summary_path, summary)

        task_results: List[Dict[str, Any]] = []
        retry_records: List[Dict[str, Any]] = []
        pass1_records: List[Dict[str, Any]] = []
        for idx, row in enumerate(rows):
            task_id = str(row["task_id"])
            prompt = str(row["prompt"])
            prompt_is_rich = bool(args.run_mode == "rich_repair" or args.run_mode == "rich_single")
            t_task = time.monotonic()
            print(
                f"[phase3a-eval] {args.arm} {args.run_mode} task {idx+1}/{len(rows)} "
                f"{task_id} prompt_tokens={row.get('prompt_tokens', row.get('base_prompt_tokens'))}",
                flush=True,
            )
            gen1 = generate_once(
                model,
                tokenizer,
                prompt,
                device,
                max_new_tokens=int(args.max_new_tokens),
                do_sample=False,
            )
            body1 = extract_body(gen1["generated_text_clean"] or gen1["generated_text"], row)
            verdict1 = check_body(row, body1)
            rank1 = float(verdict1.rank)
            pass1_rec: Dict[str, Any] = {
                "schema": "onb.blood_phase3a.pred.v1",
                "arm": args.arm,
                "run_mode": args.run_mode,
                "prompt_kind": "rich" if prompt_is_rich else "old",
                "task_id": task_id,
                "package": row.get("package"),
                "mode": row.get("mode"),
                "target_name": row.get("target_name"),
                "retry_index": 0,
                "greedy": True,
                "prompt_tokens_meta": int(row.get("prompt_tokens") or 0),
                "base_prompt_tokens_meta": int(row.get("base_prompt_tokens") or 0),
                "prompt": prompt,
                **gen1,
                "extracted_body": body1,
                "rank": rank1,
                "status": verdict1.status,
                "blame_ids": list(verdict1.blame_ids),
                "feedback": dict(verdict1.feedback),
                "error_summary": verdict_summary(verdict1),
            }
            append_jsonl(pass1_path, pass1_rec)
            pass1_records.append(pass1_rec)

            best_rec = pass1_rec
            best_verdict = verdict1
            best_rank = rank1
            best_body = body1
            best_retry_index = 0
            seen_bodies = {body1}
            retry_cycle: List[Dict[str, Any]] = []
            rollbacks = 0
            duplicate_count = 0

            if bool(args.repair) and rank1 < 1.0:
                for retry_idx in range(1, int(args.max_retries) + 1):
                    if best_rank >= 1.0:
                        break
                    repair_prompt, repair_summary = build_repair_prompt(
                        prompt, best_verdict, retry_index=retry_idx
                    )
                    seed = int(args.repair_seed_base) + idx * 17 + retry_idx
                    gen_r = generate_once(
                        model,
                        tokenizer,
                        repair_prompt,
                        device,
                        max_new_tokens=int(args.max_new_tokens),
                        do_sample=True,
                        temperature=float(args.repair_temperature),
                        top_p=float(args.repair_top_p),
                        top_k=int(args.repair_top_k),
                        seed=seed,
                    )
                    body_r = extract_body(
                        gen_r["generated_text_clean"] or gen_r["generated_text"], row
                    )
                    duplicate_patch = body_r in seen_bodies
                    if duplicate_patch:
                        duplicate_count += 1
                    seen_bodies.add(body_r)
                    verdict_r = check_body(row, body_r)
                    rank_r = float(verdict_r.rank)
                    improved = rank_r > best_rank
                    regression = rank_r < best_rank
                    rollback_fired = bool(regression)
                    if rollback_fired:
                        rollbacks += 1
                    rec_r: Dict[str, Any] = {
                        "schema": "onb.blood_phase3a.pred.v1",
                        "arm": args.arm,
                        "run_mode": args.run_mode,
                        "prompt_kind": "rich" if prompt_is_rich else "old",
                        "task_id": task_id,
                        "package": row.get("package"),
                        "mode": row.get("mode"),
                        "target_name": row.get("target_name"),
                        "retry_index": int(retry_idx),
                        "greedy": False,
                        "base_prompt_tokens_meta": int(row.get("base_prompt_tokens") or 0),
                        "prompt_tokens_meta": int(row.get("prompt_tokens") or 0),
                        "prompt": repair_prompt,
                        "repair_summary": repair_summary,
                        "parent_best_rank": best_rank,
                        "duplicate_patch": bool(duplicate_patch),
                        "improved": bool(improved),
                        "regression": bool(regression),
                        "rollback_fired": bool(rollback_fired),
                        **gen_r,
                        "extracted_body": body_r,
                        "rank": rank_r,
                        "status": verdict_r.status,
                        "blame_ids": list(verdict_r.blame_ids),
                        "feedback": dict(verdict_r.feedback),
                        "error_summary": verdict_summary(verdict_r),
                    }
                    append_jsonl(retry_path, rec_r)
                    retry_records.append(rec_r)
                    retry_cycle.append(
                        {
                            "retry_index": retry_idx,
                            "rank_before": best_rank,
                            "rank_candidate": rank_r,
                            "status_candidate": verdict_r.status,
                            "blame_ids_candidate": list(verdict_r.blame_ids)[:4],
                            "improved": bool(improved),
                            "regression": bool(regression),
                            "rollback_fired": bool(rollback_fired),
                            "duplicate_patch": bool(duplicate_patch),
                            "generated_tokens": int(gen_r["generated_tokens"]),
                            "hit_max_new_tokens": bool(gen_r["hit_max_new_tokens"]),
                            "wall_s": float(gen_r["wall_s"]),
                            "seed": int(seed),
                        }
                    )
                    if improved:
                        best_rec = rec_r
                        best_verdict = verdict_r
                        best_rank = rank_r
                        best_body = body_r
                        best_retry_index = retry_idx

            task_reason = (
                f"pass1 rank {rank1:.2f} -> final rank {best_rank:.2f}; "
                f"best_retry_index={best_retry_index}; rollbacks={rollbacks}"
            )
            final_rec: Dict[str, Any] = {
                "schema": "onb.blood_phase3a.task_result.v1",
                "arm": args.arm,
                "run_mode": args.run_mode,
                "prompt_kind": "rich" if prompt_is_rich else "old",
                "task_id": task_id,
                "package": row.get("package"),
                "mode": row.get("mode"),
                "target_name": row.get("target_name"),
                "pass1_rank": rank1,
                "pass1_status": verdict1.status,
                "pass1_blame_ids": list(verdict1.blame_ids),
                "pass1_generated_tokens": int(gen1["generated_tokens"]),
                "pass1_hit_max_new_tokens": bool(gen1["hit_max_new_tokens"]),
                "pass1_wall_s": float(gen1["wall_s"]),
                "final_rank": best_rank,
                "final_status": best_verdict.status,
                "final_blame_ids": list(best_verdict.blame_ids),
                "final_feedback": dict(best_verdict.feedback),
                "final_extracted_body": best_body,
                "final_generated_text": best_rec["generated_text"],
                "final_generated_token_ids": best_rec["generated_token_ids"],
                "final_generated_tokens": int(best_rec["generated_tokens"]),
                "final_hit_max_new_tokens": bool(best_rec["hit_max_new_tokens"]),
                "best_retry_index": int(best_retry_index),
                "retries_attempted": len(retry_cycle),
                "retries_triggered": bool(bool(args.repair) and rank1 < 1.0),
                "rollbacks_fired": int(rollbacks),
                "duplicate_patches": int(duplicate_count),
                "regressed_from_pass1": bool(best_rank < rank1),
                "retry_cycle": retry_cycle,
                "task_wall_s": float(time.monotonic() - t_task),
                "reason": task_reason,
            }
            append_jsonl(results_path, final_rec)
            task_results.append(final_rec)
            print(
                f"[phase3a-eval] {args.arm} {task_id} pass1={rank1:.2f} final={best_rank:.2f} "
                f"retries={len(retry_cycle)} rollbacks={rollbacks} wall={time.monotonic()-t_task:.1f}s",
                flush=True,
            )

        elapsed = time.monotonic() - started
        retry_calls = len(retry_records)
        retries_triggered = sum(1 for r in task_results if r["retries_triggered"])
        duplicate_patches = sum(1 for r in retry_records if r["duplicate_patch"])
        rollbacks_fired = sum(1 for r in retry_records if r["rollback_fired"])
        regressions = sum(1 for r in task_results if r["regressed_from_pass1"])
        fixed_to_compile = sum(
            1
            for r in task_results
            if abs(float(r["pass1_rank"]) - 0.25) < 1e-9 and float(r["final_rank"]) >= 0.60 - 1e-9
        )
        fixed_to_pass = sum(
            1 for r in task_results if float(r["pass1_rank"]) < 1.0 and abs(float(r["final_rank"]) - 1.0) < 1e-9
        )
        improved_any = sum(
            1 for r in task_results if float(r["final_rank"]) > float(r["pass1_rank"])
        )
        summary.update(
            {
                "status": "completed",
                "finished_at": utc_now(),
                "elapsed_s": float(elapsed),
                "pass1": {
                    "rank_distribution": rank_distribution(task_results, "pass1_rank"),
                    "compile_count": sum(1 for r in task_results if float(r["pass1_rank"]) >= 0.60 - 1e-9),
                    "full_pass_count": sum(1 for r in task_results if abs(float(r["pass1_rank"]) - 1.0) < 1e-9),
                    "rank_by_mode": rank_by_mode(task_results, "pass1_rank"),
                    "hit_max_new_tokens_count": sum(1 for r in task_results if r["pass1_hit_max_new_tokens"]),
                    "total_generated_tokens": sum(int(r["pass1_generated_tokens"]) for r in task_results),
                    "total_gen_wall_s": sum(float(r["pass1_wall_s"]) for r in task_results),
                },
                "final": {
                    "rank_distribution": rank_distribution(task_results, "final_rank"),
                    "compile_count": sum(1 for r in task_results if float(r["final_rank"]) >= 0.60 - 1e-9),
                    "full_pass_count": sum(1 for r in task_results if abs(float(r["final_rank"]) - 1.0) < 1e-9),
                    "rank_by_mode": rank_by_mode(task_results, "final_rank"),
                    "hit_max_new_tokens_count": sum(1 for r in task_results if r["final_hit_max_new_tokens"]),
                },
                "repair": {
                    "retries_triggered": int(retries_triggered),
                    "retry_calls": int(retry_calls),
                    "duplicate_patches": int(duplicate_patches),
                    "duplicate_patch_pct": round(100.0 * duplicate_patches / retry_calls, 2) if retry_calls else 0.0,
                    "rollbacks_fired": int(rollbacks_fired),
                    "regressions": int(regressions),
                    "fixed_to_compile_from_025": int(fixed_to_compile),
                    "fixed_to_pass": int(fixed_to_pass),
                    "improved_any": int(improved_any),
                    "rank_transitions": {
                        f"{float(r['pass1_rank']):.2f}->{float(r['final_rank']):.2f}": 1
                        for r in task_results
                    },
                },
                "output_files": {
                    "pass1_preds": str(pass1_path),
                    "retry_preds": str(retry_path),
                    "task_results": str(results_path),
                    "pass1_sha256": sha256_file(pass1_path) if pass1_path.is_file() else "",
                    "retry_sha256": sha256_file(retry_path) if retry_path.is_file() else "",
                    "task_results_sha256": sha256_file(results_path) if results_path.is_file() else "",
                },
            }
        )
        transitions = Counter(
            f"{float(r['pass1_rank']):.2f}->{float(r['final_rank']):.2f}"
            for r in task_results
        )
        summary["repair"]["rank_transitions"] = dict(sorted(transitions.items()))
        write_json(summary_path, summary)
        print(
            f"[phase3a-eval] DONE arm={args.arm} run_mode={args.run_mode} "
            f"pass1={summary['pass1']['rank_distribution']} "
            f"final={summary['final']['rank_distribution']} elapsed={elapsed:.1f}s",
            flush=True,
        )
        return 0
    except Exception as exc:
        summary["status"] = "error"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["traceback"] = traceback.format_exc()[-4000:]
        summary["finished_at"] = utc_now()
        summary["elapsed_s"] = float(time.monotonic() - started)
        write_json(summary_path, summary)
        print(f"[phase3a-eval] ERROR {summary['error']}", flush=True)
        return 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--run-mode", choices=("rich_repair", "rich_single", "old_single"), required=True)
    ap.add_argument("--dev-jsonl", required=True)
    ap.add_argument("--blood-repo", required=True)
    ap.add_argument("--blood-bin", required=True)
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--data-dir", default=None, help="directory containing phase2_train.py/dataset.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--device-index", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=PASS1_MAX_NEW_TOKENS)
    ap.add_argument("--max-retries", type=int, default=MAX_RETRIES)
    ap.add_argument("--oracle-timeout", type=float, default=15.0)
    ap.add_argument("--repair-temperature", type=float, default=REPAIR_TEMPERATURE)
    ap.add_argument("--repair-top-p", type=float, default=REPAIR_TOP_P)
    ap.add_argument("--repair-top-k", type=int, default=50)
    ap.add_argument("--repair-seed-base", type=int, default=20261228)
    ap.add_argument("--repair", action="store_true", default=False)
    ap.add_argument("--no-repair", dest="repair", action="store_false")
    args = ap.parse_args(argv)
    return run_arm(args)


if __name__ == "__main__":
    raise SystemExit(main())
