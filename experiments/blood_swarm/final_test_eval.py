#!/usr/bin/env python3
"""EXP-010 frozen one-shot evaluation pipeline for sealed test.jsonl (n=102).

Exact three-point decomposition per arm:

1. ``rich_single`` — greedy (T=0, max_new_tokens=1024) completion on frozen
   ``test_rich_ctx.jsonl`` from the frozen Phase 3a non-cheating selector.
2. ``rich_single + blood_autofix`` — deterministic 0-LLM compiler quick-fixes
   with strict monotonic rollback.
3. ``rich_single + blood_autofix + (if rank<1.00: BloodSymbolIndex retry block
   + BloodOracle <=3 retries, T=0.3, non-copying prompt, rollback_on_regress)
   + final blood_autofix``.

No training, no adapter modification, no tuning based on test.  Writes
incremental JSONL outputs and checkpoints every 10 tasks; obeys an absolute
graceful deadline epoch.  Supports Base (``--adapter-dir ""`` + ``--no-repair``)
for the conditional rich single + autofix reference.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).absolute().parent
for _p in (str(THIS_DIR), str(THIS_DIR.parent.parent / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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
    from experiments.blood_swarm.phase3c_tools import (  # type: ignore
        append_symbol_retry_block,
        run_prediction_autofix,
        sanitized_task_metadata,
    )
except Exception:
    from phase3c_tools import (  # type: ignore
        append_symbol_retry_block,
        run_prediction_autofix,
        sanitized_task_metadata,
    )

try:
    from onb_swarm.blood_oracle import BloodOracle  # type: ignore
except Exception:  # pragma: no cover
    from phase3a_blood_oracle import BloodOracle  # type: ignore

from onb_swarm.blood_symbol_index import (  # noqa: E402
    BloodSymbolIndex,
    DEFAULT_K,
    DEFAULT_MAX_TOKENS,
    load_std_entries,
)

CHECKPOINT_EVERY = 10
RANK_EPS = 1e-9
AUTOFIX_MAX_FIXES = 4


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
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def append_jsonl(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
        fh.flush()


def rank_stats(
    ranks: Sequence[float],
    *,
    modes: Optional[Sequence[str]] = None,
    hit_max: Optional[Sequence[bool]] = None,
    gen_tokens: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    dist = Counter(f"{float(r):.2f}" for r in ranks)
    n = len(ranks)
    compile_count = sum(1 for r in ranks if float(r) >= 0.60 - RANK_EPS)
    pass_count = sum(1 for r in ranks if abs(float(r) - 1.0) < RANK_EPS)
    out: Dict[str, Any] = {
        "n": n,
        "rank_distribution": {
            k: int(dist.get(k, 0)) for k in ("0.00", "0.25", "0.60", "1.00")
        },
        "compile_count": int(compile_count),
        "compile_rate": compile_count / n if n else 0.0,
        "full_pass_count": int(pass_count),
        "full_pass_rate": pass_count / n if n else 0.0,
    }
    if modes is not None:
        compile_only = [i for i, m in enumerate(modes) if m != "test"]
        test_mode = [i for i, m in enumerate(modes) if m == "test"]
        out["compile_only"] = {
            "n": len(compile_only),
            "compile_count": sum(
                1 for i in compile_only if float(ranks[i]) >= 0.60 - RANK_EPS
            ),
            "full_pass_count": sum(
                1 for i in compile_only if abs(float(ranks[i]) - 1.0) < RANK_EPS
            ),
        }
        out["test_mode"] = {
            "n": len(test_mode),
            "compile_count": sum(
                1 for i in test_mode if float(ranks[i]) >= 0.60 - RANK_EPS
            ),
            "full_pass_count": sum(
                1 for i in test_mode if abs(float(ranks[i]) - 1.0) < RANK_EPS
            ),
        }
    if hit_max is not None:
        out["hit_max_new_tokens_count"] = int(sum(1 for v in hit_max if v))
    if gen_tokens is not None:
        out["total_generated_tokens"] = int(sum(int(v) for v in gen_tokens))
        out["mean_generated_tokens"] = (
            float(sum(int(v) for v in gen_tokens)) / len(gen_tokens)
            if gen_tokens
            else 0.0
        )
    return out


def load_base_and_tokenizer(
    *,
    model_name: str,
    data_dir: Optional[Path],
    device_index: int = 0,
):
    import torch

    if data_dir is not None and str(data_dir) not in sys.path:
        sys.path.insert(0, str(data_dir))
    import phase2_train as p2  # type: ignore

    p2._neutralize_incompatible_torchao()
    device = torch.device(
        f"cuda:{device_index}" if torch.cuda.is_available() else "cpu"
    )
    tokenizer = p2.load_tokenizer(model_name)
    model = p2.load_base_model(model_name, device=device)
    model.eval()
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        pass
    if hasattr(model, "config"):
        model.config.use_cache = True
    return model, tokenizer, device


def load_eval_model(
    *,
    model_name: str,
    adapter_dir: Optional[Path],
    data_dir: Optional[Path],
    device_index: int = 0,
):
    if adapter_dir is None:
        return load_base_and_tokenizer(
            model_name=model_name, data_dir=data_dir, device_index=device_index
        )
    try:
        from experiments.blood_swarm.phase3a_eval import (  # type: ignore
            load_model_and_tokenizer,
        )
    except Exception:
        from phase3a_eval import load_model_and_tokenizer  # type: ignore

    return load_model_and_tokenizer(
        model_name=model_name,
        adapter_dir=adapter_dir,
        data_dir=data_dir,
        device_index=int(device_index),
    )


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
    input_ids = tokenizer(
        rendered, add_special_tokens=False, return_tensors="pt"
    )["input_ids"].to(device)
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
        kwargs["temperature"] = float(
            temperature if temperature is not None else REPAIR_TEMPERATURE
        )
        kwargs["top_p"] = float(top_p if top_p is not None else REPAIR_TOP_P)
        if top_k is not None:
            kwargs["top_k"] = int(top_k)
    t0 = time.monotonic()
    with torch.inference_mode():
        generated = model.generate(**kwargs)
    wall = time.monotonic() - t0
    new_ids = generated[0, input_ids.shape[1] :].detach().cpu().tolist()
    text = tokenizer.decode(new_ids, skip_special_tokens=False)
    clean = tokenizer.decode(new_ids, skip_special_tokens=True)
    return {
        "rendered_prompt": rendered,
        "input_tokens": int(input_ids.shape[1]),
        "max_new_tokens": int(max_new_tokens),
        "do_sample": bool(do_sample),
        "temperature": (
            float(temperature)
            if do_sample and temperature is not None
            else (0.0 if not do_sample else None)
        ),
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


def first_retry_diagnostic(verdict: Any) -> Optional[Dict[str, Any]]:
    fb = getattr(verdict, "feedback", None)
    if not isinstance(fb, Mapping):
        return None
    for diag in fb.get("diagnostics") or []:
        if isinstance(diag, Mapping):
            return dict(diag)
    return None


def _resolve_symbol_targets(
    index: BloodSymbolIndex, symbols: Sequence[str]
) -> List[str]:
    out: List[str] = []
    for sym in symbols:
        s = str(sym or "").strip("`'\".,;:()[]{}")
        if not s:
            continue
        for e in index.entries:
            if (
                e.full_name == s
                or e.full_name.endswith("." + s)
                or e.short_name == s
            ):
                if e.full_name not in out:
                    out.append(e.full_name)
    return sorted(out)


def build_symbol_lookup_for_verdict(
    *,
    verdict: Any,
    task: Mapping[str, Any],
    files: Mapping[str, str],
    index: Optional[BloodSymbolIndex],
    std_entries: Sequence[Any],
    blood_repo: Path,
    tokenizer: Any,
    k: int = DEFAULT_K,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> Tuple[Optional[Dict[str, Any]], Optional[BloodSymbolIndex]]:
    """Deterministic top-8 SymbolIndex lookup for the first blocking diagnostic."""
    diag = first_retry_diagnostic(verdict)
    if diag is None:
        return None, index
    if index is None:
        index = BloodSymbolIndex.for_task(
            sanitized_task_metadata(task),
            files,
            blood_repo=Path(blood_repo),
            std_entries=std_entries,
            std_cache_path=None,
        )
    meta = dict(index.metadata)
    if meta.get("gold_fields_read") is not False:
        raise RuntimeError("symbol index metadata does not assert gold_fields_read=False")
    if meta.get("indexed_packages") != ["std", str(task.get("package") or "")]:
        raise RuntimeError(
            f"unexpected symbol-index packages: {meta.get('indexed_packages')}"
        )
    lookup = index.lookup(
        diag, k=int(k), tokenizer=tokenizer, max_tokens=int(max_tokens)
    )
    needed = list(lookup.query.get("needed_symbols") or [])
    target_entries = _resolve_symbol_targets(index, needed)
    top_names = list(lookup.top_names)
    hit_hint = (
        any(e in top_names for e in target_entries) if target_entries else None
    )
    hit_hint_all = (
        all(e in top_names for e in target_entries) if target_entries else None
    )
    record = {
        "diagnostic": {
            "code": str(diag.get("code") or ""),
            "file": str(diag.get("file") or ""),
            "line": diag.get("line"),
            "col": diag.get("col"),
            "message": str(diag.get("message") or ""),
            "hint": str(diag.get("hint") or ""),
        },
        "query": lookup.query,
        "top_names": top_names,
        "token_count": int(lookup.token_count),
        "token_counter": lookup.token_counter,
        "token_budget": int(lookup.token_budget),
        "block": lookup.block,
        "entries": lookup.entries,
        "returned_any_signature": bool(lookup.entries),
        "injected": bool(lookup.entries and lookup.block.strip()),
        "target_symbols": needed,
        "target_entry_count": len(target_entries),
        "hint_target_hit_at_8": hit_hint,
        "hint_target_hit_all_at_8": hit_hint_all,
        "index_metadata": meta,
    }
    return record, index


def _arm_decomposition_stats(
    pass1_ranks: Sequence[float],
    autofix_ranks: Sequence[float],
    final_ranks: Sequence[float],
    modes: Sequence[str],
    pass1_hit: Sequence[bool],
    pass1_tokens: Sequence[int],
    final_hit: Sequence[bool],
    final_tokens: Sequence[int],
) -> Dict[str, Any]:
    return {
        "rich_single": rank_stats(
            pass1_ranks,
            modes=modes,
            hit_max=pass1_hit,
            gen_tokens=pass1_tokens,
        ),
        "rich_single_autofix": rank_stats(autofix_ranks, modes=modes),
        "final": rank_stats(
            final_ranks,
            modes=modes,
            hit_max=final_hit,
            gen_tokens=final_tokens,
        ),
    }


def run_arm(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir) if args.data_dir else None
    if data_dir is not None and str(data_dir) not in sys.path:
        sys.path.insert(0, str(data_dir))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(Path(args.data_jsonl))
    if not rows:
        raise SystemExit(f"empty data jsonl: {args.data_jsonl}")
    if any("gold_body" in r or "gold_body_sha256" in r for r in rows):
        raise SystemExit("refusing to evaluate data jsonl containing gold fields")
    for r in rows:
        if "prompt" not in r or "target_inner_start" not in r:
            raise SystemExit(f"rich row missing required fields: {r.get('task_id')}")

    blood_repo = Path(args.blood_repo)
    adapter_dir = Path(args.adapter_dir) if str(args.adapter_dir or "").strip() else None
    blood_bin = Path(args.blood_bin)
    if not blood_bin.is_file():
        raise SystemExit(f"missing blood binary: {blood_bin}")
    blood_sha = sha256_file(blood_bin)
    if args.expected_blood_sha256 and blood_sha != str(args.expected_blood_sha256):
        raise SystemExit(f"blood binary SHA mismatch: {blood_sha}")
    adapter_sha = ""
    if adapter_dir is not None:
        if not adapter_dir.is_dir():
            raise SystemExit(f"missing adapter dir: {adapter_dir}")
        adapter_path = adapter_dir / "adapter_model.safetensors"
        if not adapter_path.is_file():
            raise SystemExit(f"missing adapter weights: {adapter_path}")
        adapter_sha = sha256_file(adapter_path)
        if args.expected_adapter_sha256 and adapter_sha != str(
            args.expected_adapter_sha256
        ):
            raise SystemExit(
                f"adapter SHA mismatch for {args.arm}: {adapter_sha} != "
                f"{args.expected_adapter_sha256}"
            )

    data_sha = sha256_file(Path(args.data_jsonl))
    if args.expected_data_sha256 and data_sha != str(args.expected_data_sha256):
        raise SystemExit(
            f"data jsonl SHA mismatch: {data_sha} != {args.expected_data_sha256}"
        )

    packages = {str(p["prefix"]): p for p in discover_packages(blood_repo)}
    pkg_files_cache: Dict[str, Dict[str, str]] = {}

    def files_for(task: Mapping[str, Any]) -> Dict[str, str]:
        prefix = str(task["package"])
        if prefix not in pkg_files_cache:
            if prefix not in packages:
                raise KeyError(f"package {prefix!r} not found under {blood_repo}")
            pkg_files_cache[prefix] = package_sandbox_files(
                packages[prefix], blood_repo
            )
        return dict(pkg_files_cache[prefix])

    def package_files_for(task: Mapping[str, Any]) -> Dict[str, str]:
        prefix = str(task["package"])
        if prefix not in pkg_files_cache:
            if prefix not in packages:
                raise KeyError(f"package {prefix!r} not found under {blood_repo}")
            pkg_files_cache[prefix] = package_sandbox_files(
                packages[prefix], blood_repo
            )
        return pkg_files_cache[prefix]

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

    std_entries: List[Any] = []
    std_meta: Dict[str, Any] = {}
    if bool(args.symbol_index):
        cache_path = Path(args.std_cache) if str(args.std_cache or "").strip() else None
        std_entries, std_meta = load_std_entries(
            blood_repo, cache_path=cache_path
        )
        if not std_entries:
            raise SystemExit("std symbol index empty")
        if any(e.source != "std" for e in std_entries):
            raise SystemExit("std symbol index contains non-std entries")

    started = time.monotonic()
    deadline_epoch = float(args.deadline_epoch)
    summary_path = out_dir / "arm_summary.json"
    summary: Dict[str, Any] = {
        "schema": "onb.blood_final_test.arm_summary.v1",
        "status": "RUNNING",
        "started_at": utc_now(),
        "finished_at": None,
        "arm": args.arm,
        "run_mode": "final_test",
        "data_jsonl": str(args.data_jsonl),
        "data_sha256": data_sha,
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "adapter_model_sha256": adapter_sha,
        "use_adapter": adapter_dir is not None,
        "blood_bin": str(blood_bin),
        "blood_bin_sha256": blood_sha,
        "model": args.model,
        "max_new_tokens": int(args.max_new_tokens),
        "use_repair": bool(args.repair),
        "max_retries": int(args.max_retries) if args.repair else 0,
        "repair_temperature": float(args.repair_temperature) if args.repair else None,
        "repair_top_p": float(args.repair_top_p) if args.repair else None,
        "repair_top_k": int(args.repair_top_k) if args.repair else None,
        "repair_seed_base": int(args.repair_seed_base),
        "autofix_enabled": bool(args.autofix),
        "symbol_index_enabled": bool(args.symbol_index),
        "symbol_index_k": int(DEFAULT_K),
        "symbol_index_max_tokens": int(DEFAULT_MAX_TOKENS),
        "symbol_index_std_entries": len(std_entries),
        "symbol_index_std_meta": std_meta,
        "deadline_epoch": deadline_epoch,
        "n": len(rows),
        "n_completed": 0,
        "data_rich_ctx_loaded": True,
        "test_jsonl_directly_loaded_by_eval": False,
    }
    write_json(summary_path, summary)

    pass1_path = out_dir / "pass1_preds.jsonl"
    autofix_path = out_dir / "autofix_preds.jsonl"
    retry_path = out_dir / "retry_preds.jsonl"
    final_path = out_dir / "final_preds.jsonl"
    task_results_path = out_dir / "task_results.jsonl"
    checkpoint_path = out_dir / "checkpoint.json"
    for p in (pass1_path, autofix_path, retry_path, final_path, task_results_path):
        if p.exists():
            p.unlink()

    try:
        print(
            f"[final-test] loading model arm={args.arm} adapter={adapter_dir} "
            f"device_index={args.device_index} repair={bool(args.repair)} "
            f"autofix={bool(args.autofix)} symbol_index={bool(args.symbol_index)}",
            flush=True,
        )
        model, tokenizer, device = load_eval_model(
            model_name=args.model,
            adapter_dir=adapter_dir,
            data_dir=data_dir,
            device_index=int(args.device_index),
        )
        summary["device"] = str(device)
        summary["model_load_done_at"] = utc_now()
        write_json(summary_path, summary)

        pass1_rows: List[Dict[str, Any]] = []
        autofix_rows: List[Dict[str, Any]] = []
        retry_rows: List[Dict[str, Any]] = []
        final_rows: List[Dict[str, Any]] = []
        task_results: List[Dict[str, Any]] = []
        rules_accepted: Counter = Counter()
        rules_attempted: Counter = Counter()
        autofix_accepted_total = 0
        autofix_attempted_total = 0
        autofix_rollbacks_total = 0
        autofix_regressions = 0
        autofix_accepted_tasks = 0
        autofix_changed_tasks = 0
        autofix_fixed_to_compile = 0
        autofix_fixed_to_pass = 0
        autofix_errors_before_total = 0
        autofix_errors_after_total = 0
        symbol_lookups = 0
        symbol_injected = 0
        symbol_tokens: List[int] = []
        symbol_returned_any = 0
        symbol_hint_targets = 0
        symbol_hint_hits = 0
        symbol_hint_all_hits = 0
        stopped_by_deadline = False
        incomplete_tasks: List[str] = []

        for idx, row in enumerate(rows):
            task_id = str(row["task_id"])
            if deadline_epoch > 0 and time.time() >= deadline_epoch:
                stopped_by_deadline = True
                incomplete_tasks = [str(r["task_id"]) for r in rows[idx:]]
                print(
                    f"[final-test] {args.arm} deadline reached before task {idx+1}/{len(rows)} "
                    f"{task_id}; stopping gracefully",
                    flush=True,
                )
                break
            prompt = str(row["prompt"])
            mode = str(row.get("mode") or "compile")
            t_task = time.monotonic()
            print(
                f"[final-test] {args.arm} task {idx+1}/{len(rows)} {task_id} "
                f"mode={mode} prompt_tokens={row.get('prompt_tokens')}",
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
            body1 = extract_body(
                gen1["generated_text_clean"] or gen1["generated_text"], row
            )
            verdict1 = check_body(row, body1)
            rank1 = float(verdict1.rank)
            pass1_rec: Dict[str, Any] = {
                "schema": "onb.blood_final_test.pred.v1",
                "arm": args.arm,
                "run_mode": "final_test",
                "prompt_kind": "rich",
                "task_id": task_id,
                "package": row.get("package"),
                "mode": mode,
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
            pass1_rows.append(pass1_rec)

            # Point 2: deterministic blood_autofix on rich_single.
            if bool(args.autofix):
                autofix1 = run_prediction_autofix(
                    task=row,
                    body=body1,
                    files=package_files_for(row),
                    check_body=lambda b, _row=row: check_body(_row, b),
                    initial_verdict=verdict1,
                    max_fixes=AUTOFIX_MAX_FIXES,
                )
            else:
                from onb_swarm.blood_autofix import AutofixResult

                autofix1 = AutofixResult(
                    body=body1,
                    initial_body=body1,
                    verdict=verdict1,
                    initial_verdict=verdict1,
                    trace=[],
                    accepted_fixes=0,
                    attempted_fixes=0,
                    rollback_count=0,
                    llm_tokens=0,
                )
            body_af = autofix1.body
            verdict_af = autofix1.verdict
            rank_af = float(verdict_af.rank)
            for tr in autofix1.trace:
                rules_attempted[str(tr.get("rule"))] += 1
                if tr.get("accepted"):
                    rules_accepted[str(tr.get("rule"))] += 1
            autofix_accepted_total += int(autofix1.accepted_fixes)
            autofix_attempted_total += int(autofix1.attempted_fixes)
            autofix_rollbacks_total += int(autofix1.rollback_count)
            autofix_errors_before_total += int(autofix1.initial_errors)
            autofix_errors_after_total += int(autofix1.final_errors)
            if autofix1.regressed:
                autofix_regressions += 1
            if autofix1.accepted_fixes > 0:
                autofix_accepted_tasks += 1
            if autofix1.body != body1:
                autofix_changed_tasks += 1
            if rank1 < 0.60 - RANK_EPS and rank_af >= 0.60 - RANK_EPS:
                autofix_fixed_to_compile += 1
            if rank1 < 1.0 - RANK_EPS and abs(rank_af - 1.0) < RANK_EPS:
                autofix_fixed_to_pass += 1
            autofix_rec: Dict[str, Any] = {
                "schema": "onb.blood_final_test.autofix.v1",
                "arm": args.arm,
                "task_id": task_id,
                "package": row.get("package"),
                "mode": mode,
                "target_name": row.get("target_name"),
                "single_rank": rank1,
                "single_status": str(verdict1.status),
                "single_blame_ids": list(verdict1.blame_ids),
                "extracted_body": body_af,
                "rank": rank_af,
                "status": verdict_af.status,
                "blame_ids": list(verdict_af.blame_ids),
                "feedback": dict(verdict_af.feedback),
                "accepted_fixes": int(autofix1.accepted_fixes),
                "attempted_fixes": int(autofix1.attempted_fixes),
                "rollback_count": int(autofix1.rollback_count),
                "llm_tokens": int(autofix1.llm_tokens),
                "regressed": bool(autofix1.regressed),
                "trace": list(autofix1.trace),
            }
            append_jsonl(autofix_path, autofix_rec)
            autofix_rows.append(autofix_rec)

            best_body = body_af
            best_verdict = verdict_af
            best_rank = rank_af
            best_retry_index = 0
            best_rec = autofix_rec
            seen_bodies = {body1, body_af}
            retry_cycle: List[Dict[str, Any]] = []
            rollbacks = 0
            duplicate_count = 0
            retry_calls_task = 0
            symbol_lookup_records_task: List[Dict[str, Any]] = []
            symbol_index_for_task: Optional[BloodSymbolIndex] = None
            deadline_stopped_retry = False

            # Point 3: autofix + SymbolIndex retry block + BloodOracle <=3 retries.
            if bool(args.repair) and best_rank < 1.0 - RANK_EPS:
                for retry_idx in range(1, int(args.max_retries) + 1):
                    if best_rank >= 1.0 - RANK_EPS:
                        break
                    if deadline_epoch > 0 and time.time() >= deadline_epoch:
                        deadline_stopped_retry = True
                        break
                    repair_prompt, repair_summary = build_repair_prompt(
                        prompt, best_verdict, retry_index=retry_idx
                    )
                    symbol_lookup = None
                    if bool(args.symbol_index):
                        symbol_lookup, symbol_index_for_task = (
                            build_symbol_lookup_for_verdict(
                                verdict=best_verdict,
                                task=row,
                                files=package_files_for(row),
                                index=symbol_index_for_task,
                                std_entries=std_entries,
                                blood_repo=blood_repo,
                                tokenizer=tokenizer,
                                k=DEFAULT_K,
                                max_tokens=DEFAULT_MAX_TOKENS,
                            )
                        )
                        if symbol_lookup is not None:
                            symbol_lookups += 1
                            symbol_tokens.append(int(symbol_lookup["token_count"]))
                            if symbol_lookup["returned_any_signature"]:
                                symbol_returned_any += 1
                            if int(symbol_lookup["target_entry_count"]) > 0:
                                symbol_hint_targets += 1
                                if bool(symbol_lookup["hint_target_hit_at_8"]):
                                    symbol_hint_hits += 1
                                if bool(symbol_lookup["hint_target_hit_all_at_8"]):
                                    symbol_hint_all_hits += 1
                            if bool(symbol_lookup["injected"]):
                                symbol_injected += 1
                                repair_prompt = append_symbol_retry_block(
                                    repair_prompt, symbol_lookup["block"]
                                )
                            symbol_lookup_records_task.append(symbol_lookup)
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
                    improved = rank_r > best_rank + RANK_EPS
                    regression = rank_r < best_rank - RANK_EPS
                    rollback_fired = bool(regression)
                    if rollback_fired:
                        rollbacks += 1
                    retry_calls_task += 1
                    rec_r: Dict[str, Any] = {
                        "schema": "onb.blood_final_test.pred.v1",
                        "arm": args.arm,
                        "run_mode": "final_test",
                        "prompt_kind": "rich",
                        "task_id": task_id,
                        "package": row.get("package"),
                        "mode": mode,
                        "target_name": row.get("target_name"),
                        "retry_index": int(retry_idx),
                        "greedy": False,
                        "base_prompt_tokens_meta": int(
                            row.get("base_prompt_tokens") or 0
                        ),
                        "prompt_tokens_meta": int(row.get("prompt_tokens") or 0),
                        "prompt": repair_prompt,
                        "repair_summary": repair_summary,
                        "parent_best_rank": best_rank,
                        "duplicate_patch": bool(duplicate_patch),
                        "improved": bool(improved),
                        "regression": bool(regression),
                        "rollback_fired": bool(rollback_fired),
                        "symbol_lookup": symbol_lookup,
                        "symbol_block_injected": bool(
                            symbol_lookup and symbol_lookup.get("injected")
                        ),
                        **gen_r,
                        "extracted_body": body_r,
                        "rank": rank_r,
                        "status": verdict_r.status,
                        "blame_ids": list(verdict_r.blame_ids),
                        "feedback": dict(verdict_r.feedback),
                        "error_summary": verdict_summary(verdict_r),
                    }
                    append_jsonl(retry_path, rec_r)
                    retry_rows.append(rec_r)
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
                            "symbol_block_injected": bool(
                                symbol_lookup and symbol_lookup.get("injected")
                            ),
                            "symbol_block_tokens": int(
                                (symbol_lookup or {}).get("token_count") or 0
                            ),
                        }
                    )
                    if improved:
                        best_rec = rec_r
                        best_verdict = verdict_r
                        best_rank = rank_r
                        best_body = body_r
                        best_retry_index = retry_idx

            pre_final_autofix_rank = best_rank
            pre_final_autofix_status = str(best_verdict.status)
            # Final deterministic blood_autofix on the final best candidate.
            if (
                bool(args.autofix)
                and not (
                    best_body == body_af
                    and abs(best_rank - rank_af) < RANK_EPS
                    and str(best_verdict.status) == str(verdict_af.status)
                    and dict(best_verdict.feedback) == dict(verdict_af.feedback)
                )
            ):
                final_autofix = run_prediction_autofix(
                    task=row,
                    body=best_body,
                    files=package_files_for(row),
                    check_body=lambda b, _row=row: check_body(_row, b),
                    initial_verdict=best_verdict,
                    max_fixes=AUTOFIX_MAX_FIXES,
                )
                final_autofix_reused = False
            else:
                final_autofix = autofix1 if best_body == body_af else None
                final_autofix_reused = True
            if final_autofix is not None and not final_autofix_reused:
                for tr in final_autofix.trace:
                    rules_attempted[str(tr.get("rule"))] += 1
                    if tr.get("accepted"):
                        rules_accepted[str(tr.get("rule"))] += 1
                autofix_accepted_total += int(final_autofix.accepted_fixes)
                autofix_attempted_total += int(final_autofix.attempted_fixes)
                autofix_rollbacks_total += int(final_autofix.rollback_count)
                autofix_errors_before_total += int(final_autofix.initial_errors)
                autofix_errors_after_total += int(final_autofix.final_errors)
                if final_autofix.regressed:
                    autofix_regressions += 1
                if final_autofix.accepted_fixes > 0:
                    autofix_accepted_tasks += 1
                if final_autofix.body != best_body:
                    autofix_changed_tasks += 1
                if (
                    pre_final_autofix_rank < 0.60 - RANK_EPS
                    and final_autofix.final_rank >= 0.60 - RANK_EPS
                ):
                    autofix_fixed_to_compile += 1
                if (
                    pre_final_autofix_rank < 1.0 - RANK_EPS
                    and abs(final_autofix.final_rank - 1.0) < RANK_EPS
                ):
                    autofix_fixed_to_pass += 1
                final_body = final_autofix.body
                final_verdict = final_autofix.verdict
                final_rank = float(final_verdict.rank)
                final_trace = list(final_autofix.trace)
                final_af_summary = {
                    "accepted_fixes": int(final_autofix.accepted_fixes),
                    "attempted_fixes": int(final_autofix.attempted_fixes),
                    "rollback_count": int(final_autofix.rollback_count),
                    "llm_tokens": int(final_autofix.llm_tokens),
                    "regressed": bool(final_autofix.regressed),
                    "trace": final_trace,
                    "reused_previous_stage": False,
                }
            else:
                final_body = best_body
                final_verdict = best_verdict
                final_rank = best_rank
                final_af_summary = {
                    "accepted_fixes": 0,
                    "attempted_fixes": 0,
                    "rollback_count": 0,
                    "llm_tokens": 0,
                    "regressed": False,
                    "trace": [],
                    "reused_previous_stage": bool(args.autofix),
                    "autofix_disabled": not bool(args.autofix),
                }

            if final_rank < rank1 - RANK_EPS:
                raise RuntimeError(
                    f"monotonic violation for {task_id}: final {final_rank} < pass1 {rank1}"
                )
            if final_rank < rank_af - RANK_EPS:
                raise RuntimeError(
                    f"monotonic violation for {task_id}: final {final_rank} < autofix {rank_af}"
                )

            final_rec: Dict[str, Any] = {
                "schema": "onb.blood_final_test.task_result.v1",
                "arm": args.arm,
                "run_mode": "final_test",
                "prompt_kind": "rich",
                "task_id": task_id,
                "package": row.get("package"),
                "mode": mode,
                "target_name": row.get("target_name"),
                "pass1_rank": rank1,
                "pass1_status": verdict1.status,
                "pass1_blame_ids": list(verdict1.blame_ids),
                "pass1_generated_tokens": int(gen1["generated_tokens"]),
                "pass1_hit_max_new_tokens": bool(gen1["hit_max_new_tokens"]),
                "pass1_wall_s": float(gen1["wall_s"]),
                "autofix_rank": rank_af,
                "autofix_status": verdict_af.status,
                "autofix_blame_ids": list(verdict_af.blame_ids),
                "autofix_accepted_fixes": int(autofix1.accepted_fixes),
                "autofix_attempted_fixes": int(autofix1.attempted_fixes),
                "autofix_rollbacks": int(autofix1.rollback_count),
                "autofix_trace": list(autofix1.trace),
                "pre_final_autofix_rank": float(pre_final_autofix_rank),
                "pre_final_autofix_status": pre_final_autofix_status,
                "final_rank": final_rank,
                "final_status": final_verdict.status,
                "final_blame_ids": list(final_verdict.blame_ids),
                "final_feedback": dict(final_verdict.feedback),
                "final_extracted_body": final_body,
                "final_generated_text": best_rec.get("generated_text", ""),
                "final_generated_tokens": int(
                    best_rec.get("generated_tokens")
                    or gen1["generated_tokens"]
                ),
                "final_hit_max_new_tokens": bool(
                    best_rec.get(
                        "hit_max_new_tokens", gen1["hit_max_new_tokens"]
                    )
                ),
                "best_retry_index": int(best_retry_index),
                "retries_attempted": len(retry_cycle),
                "retry_calls": int(retry_calls_task),
                "retries_triggered": bool(
                    bool(args.repair) and rank_af < 1.0 - RANK_EPS
                ),
                "rollbacks_fired": int(rollbacks),
                "duplicate_patches": int(duplicate_count),
                "regressed_from_pass1": bool(final_rank < rank1 - RANK_EPS),
                "regressed_from_autofix": bool(final_rank < rank_af - RANK_EPS),
                "retry_cycle": retry_cycle,
                "symbol_lookups": symbol_lookup_records_task,
                "final_autofix": final_af_summary,
                "deadline_stopped_retry": bool(deadline_stopped_retry),
                "task_wall_s": float(time.monotonic() - t_task),
                "reason": (
                    f"single {rank1:.2f} -> autofix {rank_af:.2f} -> "
                    f"pre-final-af {pre_final_autofix_rank:.2f} -> final {final_rank:.2f}; "
                    f"best_retry_index={best_retry_index}; rollbacks={rollbacks}"
                ),
            }
            append_jsonl(final_path, final_rec)
            final_rows.append(final_rec)
            task_results.append(final_rec)
            append_jsonl(task_results_path, final_rec)
            summary["n_completed"] = len(task_results)
            print(
                f"[final-test] {args.arm} {task_id} single={rank1:.2f} "
                f"autofix={rank_af:.2f} final={final_rank:.2f} "
                f"retries={len(retry_cycle)} rollbacks={rollbacks} "
                f"wall={time.monotonic()-t_task:.1f}s",
                flush=True,
            )
            if (
                len(task_results) % CHECKPOINT_EVERY == 0
                or len(task_results) == len(rows)
            ):
                write_json(
                    checkpoint_path,
                    {
                        "schema": "onb.blood_final_test.checkpoint.v1",
                        "arm": args.arm,
                        "status": "RUNNING",
                        "completed": len(task_results),
                        "n": len(rows),
                        "last_task_id": task_id,
                        "updated_at": utc_now(),
                        "elapsed_s": float(time.monotonic() - started),
                        "deadline_epoch": deadline_epoch,
                        "n_retry_calls": len(retry_rows),
                        "rank_counts_so_far": dict(
                            sorted(
                                Counter(
                                    f"{float(r['final_rank']):.2f}"
                                    for r in task_results
                                ).items()
                            )
                        ),
                    },
                )
                write_json(summary_path, summary)
            if deadline_stopped_retry:
                stopped_by_deadline = True
                incomplete_tasks = [str(r["task_id"]) for r in rows[idx + 1 :]]
                print(
                    f"[final-test] {args.arm} deadline reached during retries on {task_id}; "
                    "stopping gracefully after saving task",
                    flush=True,
                )
                break

        elapsed = time.monotonic() - started
        modes = [str(r["mode"]) for r in final_rows]
        pass1_ranks = [float(r["pass1_rank"]) for r in final_rows]
        autofix_ranks = [float(r["autofix_rank"]) for r in final_rows]
        final_ranks = [float(r["final_rank"]) for r in final_rows]
        pass1_hit = [bool(r["pass1_hit_max_new_tokens"]) for r in final_rows]
        pass1_tokens = [int(r["pass1_generated_tokens"]) for r in final_rows]
        final_hit = [bool(r["final_hit_max_new_tokens"]) for r in final_rows]
        final_tokens = [int(r["final_generated_tokens"]) for r in final_rows]

        retry_calls = len(retry_rows)
        retries_triggered = sum(1 for r in final_rows if r["retries_triggered"])
        duplicate_patches = sum(
            1 for r in retry_rows if r.get("duplicate_patch")
        )
        rollbacks_fired = sum(
            1 for r in retry_rows if r.get("rollback_fired")
        )
        regressions_pass1 = sum(
            1 for r in final_rows if r.get("regressed_from_pass1")
        )
        regressions_autofix = sum(
            1 for r in final_rows if r.get("regressed_from_autofix")
        )
        fixed_to_compile = sum(
            1
            for r in final_rows
            if abs(float(r["pass1_rank"]) - 0.25) < RANK_EPS
            and float(r["final_rank"]) >= 0.60 - RANK_EPS
        )
        fixed_to_pass = sum(
            1
            for r in final_rows
            if float(r["pass1_rank"]) < 1.0 - RANK_EPS
            and abs(float(r["final_rank"]) - 1.0) < RANK_EPS
        )
        improved_any = sum(
            1
            for r in final_rows
            if float(r["final_rank"]) > float(r["pass1_rank"]) + RANK_EPS
        )
        improved_any_from_autofix = sum(
            1
            for r in final_rows
            if float(r["final_rank"]) > float(r["autofix_rank"]) + RANK_EPS
        )
        retry_attempt_stats: Dict[str, Counter] = defaultdict(Counter)
        for r in retry_rows:
            key = f"retry_{int(r.get('retry_index') or 0)}"
            retry_attempt_stats[key]["calls"] += 1
            if r.get("improved"):
                retry_attempt_stats[key]["improved"] += 1
            if r.get("rollback_fired"):
                retry_attempt_stats[key]["rollback_fired"] += 1
            if r.get("duplicate_patch"):
                retry_attempt_stats[key]["duplicate_patch"] += 1
            if float(r["rank"]) >= 0.60 - RANK_EPS:
                retry_attempt_stats[key]["candidate_compile_or_better"] += 1
            if abs(float(r["rank"]) - 1.0) < RANK_EPS:
                retry_attempt_stats[key]["candidate_full_pass"] += 1
            if r.get("symbol_block_injected"):
                retry_attempt_stats[key]["symbol_block_injected"] += 1
        transitions = Counter(
            f"{float(r['pass1_rank']):.2f}->{float(r['final_rank']):.2f}"
            for r in final_rows
        )

        status = (
            "wall_clock_stopped"
            if stopped_by_deadline or len(final_rows) < len(rows)
            else "completed"
        )
        summary.update(
            {
                "status": status,
                "finished_at": utc_now(),
                "elapsed_s": float(elapsed),
                "wall_clock_stopped": bool(stopped_by_deadline),
                "n_completed": len(final_rows),
                "incomplete_task_count": len(rows) - len(final_rows),
                "incomplete_task_ids": incomplete_tasks[:20],
                "decomposition": _arm_decomposition_stats(
                    pass1_ranks,
                    autofix_ranks,
                    final_ranks,
                    modes,
                    pass1_hit,
                    pass1_tokens,
                    final_hit,
                    final_tokens,
                ),
                "pass1": rank_stats(
                    pass1_ranks,
                    modes=modes,
                    hit_max=pass1_hit,
                    gen_tokens=pass1_tokens,
                ),
                "autofix": rank_stats(autofix_ranks, modes=modes),
                "final": rank_stats(
                    final_ranks,
                    modes=modes,
                    hit_max=final_hit,
                    gen_tokens=final_tokens,
                ),
                "repair": {
                    "retries_triggered": int(retries_triggered),
                    "retry_calls": int(retry_calls),
                    "duplicate_patches": int(duplicate_patches),
                    "duplicate_patch_pct": round(
                        100.0 * duplicate_patches / retry_calls, 2
                    )
                    if retry_calls
                    else 0.0,
                    "rollbacks_fired": int(rollbacks_fired),
                    "regressions_final_lt_pass1": int(regressions_pass1),
                    "regressions_final_lt_autofix": int(regressions_autofix),
                    "zero_regressions_ok": bool(
                        regressions_pass1 == 0 and regressions_autofix == 0
                    ),
                    "fixed_to_compile_from_025": int(fixed_to_compile),
                    "fixed_to_pass": int(fixed_to_pass),
                    "improved_any": int(improved_any),
                    "improved_any_from_autofix_point": int(
                        improved_any_from_autofix
                    ),
                    "rank_transitions": dict(sorted(transitions.items())),
                    "per_retry_index": {
                        k: dict(v) for k, v in sorted(retry_attempt_stats.items())
                    },
                    "failure_count_after_final": sum(
                        1
                        for r in final_rows
                        if float(r["final_rank"]) < 1.0 - RANK_EPS
                    ),
                },
                "autofix_tool": {
                    "rules_accepted": dict(sorted(rules_accepted.items())),
                    "rules_attempted": dict(sorted(rules_attempted.items())),
                    "accepted_fixes_total": int(autofix_accepted_total),
                    "attempts_total": int(autofix_attempted_total),
                    "rollbacks_total": int(autofix_rollbacks_total),
                    "regressions": int(autofix_regressions),
                    "zero_regressions_ok": autofix_regressions == 0,
                    "tasks_with_accepted_fix": int(autofix_accepted_tasks),
                    "tasks_with_changed_body": int(autofix_changed_tasks),
                    "fixed_to_compile": int(autofix_fixed_to_compile),
                    "fixed_to_pass": int(autofix_fixed_to_pass),
                    "errors_before_total": int(autofix_errors_before_total),
                    "errors_after_total": int(autofix_errors_after_total),
                    "llm_tokens_total": 0,
                },
                "symbol_index": {
                    "lookups": int(symbol_lookups),
                    "retry_calls": int(retry_calls),
                    "retries_with_lookup_pct": round(
                        100.0 * symbol_lookups / retry_calls, 2
                    )
                    if retry_calls
                    else 0.0,
                    "blocks_injected": int(symbol_injected),
                    "retries_injected_pct": round(
                        100.0 * symbol_injected / retry_calls, 2
                    )
                    if retry_calls
                    else 0.0,
                    "returned_any_signature": int(symbol_returned_any),
                    "token_count_mean": round(
                        float(statistics.mean(symbol_tokens)), 2
                    )
                    if symbol_tokens
                    else 0.0,
                    "token_count_p50": float(
                        statistics.median(symbol_tokens)
                    )
                    if symbol_tokens
                    else 0.0,
                    "token_count_p90": float(
                        sorted(symbol_tokens)[
                            max(0, int(math.ceil(0.90 * len(symbol_tokens))) - 1)
                        ]
                    )
                    if symbol_tokens
                    else 0.0,
                    "token_count_max": int(max(symbol_tokens))
                    if symbol_tokens
                    else 0,
                    "hint_target_diagnostics": int(symbol_hint_targets),
                    "hint_target_hit_at_8": int(symbol_hint_hits),
                    "hint_target_hit_all_at_8": int(symbol_hint_all_hits),
                    "hint_target_recall_pct": round(
                        100.0 * symbol_hint_hits / symbol_hint_targets, 2
                    )
                    if symbol_hint_targets
                    else 0.0,
                    "index_std_entries": len(std_entries),
                    "index_packages": "std + task-own-package only",
                    "gold_fields_read": False,
                },
                "mean_tokens_per_task": {
                    "pass1": round(
                        sum(pass1_tokens) / len(pass1_tokens), 2
                    )
                    if pass1_tokens
                    else 0.0,
                    "final": round(
                        sum(final_tokens) / len(final_tokens), 2
                    )
                    if final_tokens
                    else 0.0,
                },
                "mean_wall_s_per_task": round(elapsed / len(final_rows), 3)
                if final_rows
                else 0.0,
                "output_files": {
                    "pass1_preds": str(pass1_path),
                    "autofix_preds": str(autofix_path),
                    "retry_preds": str(retry_path),
                    "final_preds": str(final_path),
                    "task_results": str(task_results_path),
                    "pass1_sha256": sha256_file(pass1_path)
                    if pass1_path.is_file()
                    else "",
                    "autofix_sha256": sha256_file(autofix_path)
                    if autofix_path.is_file()
                    else "",
                    "retry_sha256": sha256_file(retry_path)
                    if retry_path.is_file()
                    else "",
                    "final_sha256": sha256_file(final_path)
                    if final_path.is_file()
                    else "",
                    "task_results_sha256": sha256_file(task_results_path)
                    if task_results_path.is_file()
                    else "",
                },
            }
        )
        write_json(summary_path, summary)
        write_json(
            checkpoint_path,
            {
                "schema": "onb.blood_final_test.checkpoint.v1",
                "arm": args.arm,
                "status": status,
                "completed": len(final_rows),
                "n": len(rows),
                "last_task_id": str(final_rows[-1]["task_id"])
                if final_rows
                else None,
                "updated_at": utc_now(),
                "elapsed_s": float(elapsed),
                "deadline_epoch": deadline_epoch,
                "n_retry_calls": len(retry_rows),
                "rank_counts_so_far": dict(
                    sorted(
                        Counter(
                            f"{float(r['final_rank']):.2f}"
                            for r in final_rows
                        ).items()
                    )
                ),
            },
        )
        print(
            f"[final-test] DONE arm={args.arm} status={status} "
            f"n={len(final_rows)}/{len(rows)} pass1={summary['pass1']['rank_distribution']} "
            f"autofix={summary['autofix']['rank_distribution']} "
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
        print(f"[final-test] ERROR {summary['error']}", flush=True)
        return 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--data-jsonl", required=True)
    ap.add_argument("--blood-repo", required=True)
    ap.add_argument("--blood-bin", required=True)
    ap.add_argument("--adapter-dir", default="")
    ap.add_argument("--data-dir", default=None)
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
    ap.add_argument("--autofix", action="store_true", default=False)
    ap.add_argument("--symbol-index", action="store_true", default=False)
    ap.add_argument("--std-cache", default="")
    ap.add_argument("--deadline-epoch", type=float, default=0.0)
    ap.add_argument("--expected-data-sha256", default="")
    ap.add_argument("--expected-adapter-sha256", default="")
    ap.add_argument("--expected-blood-sha256", default="")
    args = ap.parse_args(argv)
    return run_arm(args)


if __name__ == "__main__":
    raise SystemExit(main())
