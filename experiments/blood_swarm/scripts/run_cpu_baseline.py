#!/usr/bin/env python
"""EXP-010 zero-shot CPU baseline: Arm 0 (base) vs Arm 1 (+ blood SKILL.md).

Runs Qwen2.5-Coder-1.5B-Instruct Q4_K_M locally with the existing
``open-neural-bus.cpp`` ``onb-cli`` runtime, evaluates generated bodies with the
sandboxed :class:`BloodOracle`, and writes a compact report.  CPU only; no GPU
or Modal calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onb_swarm.blood_oracle import BloodOracle, _resolve_blood_binary  # noqa: E402
from experiments.blood_swarm.dataset import (  # noqa: E402
    assemble_candidate_source,
    discover_packages,
    package_sandbox_files,
    percentile,
    sha256_file,
)

RANK_BUCKETS = (0.0, 0.25, 0.60, 1.00)


def strip_code_fences(text: str) -> str:
    value = str(text or "").strip()
    match = re.search(r"```(?:[A-Za-z0-9_+-]+)?\s*\n(.*?)```", value, re.S)
    if match:
        value = match.group(1).strip()
    elif value.startswith("```"):
        lines = value.splitlines()
        value = "\n".join(lines[1:-1] if lines and lines[-1].strip().startswith("```") else lines[1:]).strip()
    return value


def _matching_brace(text: str, open_idx: int) -> int:
    depth = 0
    in_str: Optional[str] = None
    esc = False
    line_comment = False
    i = open_idx
    while i < len(text):
        c = text[i]
        nx = text[i + 1] if i + 1 < len(text) else ""
        if line_comment:
            if c == "\n":
                line_comment = False
            i += 1
            continue
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == in_str:
                in_str = None
            i += 1
            continue
        if c == "/" and nx == "/":
            line_comment = True
            i += 2
            continue
        if c in ('"', "'"):
            in_str = c
            i += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_body(raw_text: str, task: Mapping[str, Any]) -> str:
    """Best-effort extraction of body statements from a raw model response."""
    value = strip_code_fences(raw_text)
    if not value:
        return ""
    target_tail = str(task["target_name"]).split(".")[-1]
    # If the model returned a full function definition, take its outer body.
    fn_match = re.search(rf"\bfn\s+{re.escape(target_tail)}\b", value)
    if fn_match:
        pos = fn_match.end()
        while True:
            brace = value.find("{", pos)
            if brace < 0:
                break
            chunk = value[max(fn_match.end(), brace - 40):brace]
            word_match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", chunk)
            word = word_match.group(1) if word_match else ""
            close = _matching_brace(value, brace)
            if close < 0:
                break
            if word in ("needs", "fails", "ensures"):
                pos = close + 1
                continue
            value = value[brace + 1:close]
            break
    # If only a braced block was returned, unwrap it.
    stripped = value.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        close = _matching_brace(stripped, 0)
        if close == len(stripped) - 1:
            stripped = stripped[1:-1]
    return stripped.strip("\n")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def select_dev_slice(
    rows: Sequence[Mapping[str, Any]],
    *,
    n_tasks: int,
    per_package_cap: int = 2,
) -> List[Dict[str, Any]]:
    """Deterministic CPU-friendly slice balanced across modes and packages."""
    ordered = sorted(
        [dict(r) for r in rows],
        key=lambda r: (
            0 if r.get("mode") == "test" else 1,
            int(r.get("body_tokens") or 0),
            int(r.get("prompt_tokens") or 0),
            str(r.get("task_id")),
        ),
    )
    chosen: List[Dict[str, Any]] = []
    per_pkg: Counter = Counter()
    # First include up to half test-mode (if available), then fill.
    for row in ordered:
        if len(chosen) >= n_tasks:
            break
        if row.get("mode") != "test":
            continue
        pkg = str(row["package"])
        if per_pkg[pkg] >= per_package_cap:
            continue
        chosen.append(row)
        per_pkg[pkg] += 1
    for row in ordered:
        if len(chosen) >= n_tasks:
            break
        if row.get("mode") == "test":
            continue
        pkg = str(row["package"])
        if per_pkg[pkg] >= per_package_cap:
            continue
        chosen.append(row)
        per_pkg[pkg] += 1
    # If package cap prevented reaching n_tasks, fill ignoring the cap.
    if len(chosen) < n_tasks:
        existing = {r["task_id"] for r in chosen}
        for row in ordered:
            if len(chosen) >= n_tasks:
                break
            if row["task_id"] in existing:
                continue
            chosen.append(row)
            existing.add(row["task_id"])
    chosen.sort(key=lambda r: str(r["task_id"]))
    return chosen


def _diagnostic_category(verdict: Any) -> List[str]:
    cats: List[str] = []
    fb = verdict.feedback or {}
    for diag in fb.get("diagnostics") or []:
        if isinstance(diag, Mapping):
            code = str(diag.get("code") or "")
            if code:
                cats.append(code)
    for failure in fb.get("failures") or []:
        if isinstance(failure, Mapping):
            code = str(failure.get("code") or "")
            if code:
                cats.append(f"test:{code}")
    for finding in fb.get("findings") or []:
        if isinstance(finding, Mapping) and finding.get("severity") == "error":
            cats.append(str(finding.get("rule") or "lint_error"))
    if not cats:
        cats.append(str(verdict.status))
    return cats


def run_generation(
    *,
    onb_cli: str,
    model_path: str,
    prompt: str,
    max_tokens: int,
    n_ctx: int,
    threads: int,
    timeout_s: float,
) -> Dict[str, Any]:
    cmd = [
        onb_cli,
        "--model",
        model_path,
        "--mode",
        "idle",
        "--prompt",
        prompt,
        "--max-tokens",
        str(max_tokens),
        "--temp",
        "0",
        "--seed",
        "42",
        "--threads",
        str(threads),
        "--n-ctx",
        str(n_ctx),
        "--json",
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        wall = time.perf_counter() - t0
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "error": "generation_timeout",
            "wall_s": time.perf_counter() - t0,
            "text": "",
            "tokens_generated": 0,
            "prompt_tokens_runtime": 0,
        }
    try:
        payload = json.loads(proc.stdout or "{}")
    except ValueError:
        return {
            "ok": False,
            "error": f"invalid_json_stderr={proc.stderr[:300]}",
            "wall_s": wall,
            "text": "",
            "tokens_generated": 0,
            "prompt_tokens_runtime": 0,
        }
    if payload.get("status") != "ok":
        return {
            "ok": False,
            "error": str(payload.get("error") or payload.get("status") or "error"),
            "wall_s": wall,
            "text": "",
            "tokens_generated": 0,
            "prompt_tokens_runtime": 0,
        }
    return {
        "ok": True,
        "error": "",
        "wall_s": wall,
        "text": str(payload.get("text") or ""),
        "tokens_generated": int(payload.get("tokens_generated") or 0),
        "prefill_ms": float(payload.get("prefill_ms") or 0.0),
        "decode_ms": float(payload.get("decode_ms") or 0.0),
        "tok_per_s": float(payload.get("tok_per_s") or 0.0),
        "prompt_tokens_runtime": int(payload.get("prompt_tokens") or 0),
    }


def _root_error_category(rec: Mapping[str, Any]) -> str:
    if abs(float(rec.get("rank") or 0.0) - 1.0) < 1e-9:
        return "pass"
    bl = [str(x) for x in (rec.get("blame_ids") or [])]
    codes = [b.split(":")[0] for b in bl]
    raw = str((rec.get("generated") or {}).get("text") or "")
    if any(b.startswith("test:") for b in bl):
        return "test_assertion_failed"
    if any(
        c in ("syntax_error", "unclosed_delimiter", "old_syntax")
        or c.startswith("parse")
        for c in codes
    ):
        if re.search(r"\blet mut\b", raw) or "old_syntax" in codes:
            return "rust_let_mut_old_syntax"
        if "unclosed_delimiter" in codes:
            return "unclosed_delimiter_or_brace"
        target_tail = str(rec.get("target_name") or "").split(".")[-1]
        if target_tail and re.search(rf"\bfn\s+{re.escape(target_tail)}\b", raw):
            if not re.search(r"\{\s*\n[\s\S]*\}", raw):
                return "echoed_signature_no_body"
        if re.search(r"\b(Vec::new|unwrap\(|impl |struct |String\b)", raw):
            return "rust_std_types_and_impl_hallucination"
        return "other_syntax_error"
    if "type_mismatch" in codes:
        return "type_mismatch_wrong_type_or_return"
    if "moved_read_param" in codes:
        return "moved_read_param_borrow_move"
    if "unsupported_type" in codes:
        return "unsupported_type_closure_or_impl"
    if "unbound_name" in codes:
        diag_text = json.dumps(rec.get("diagnostics") or {})
        if "Ok(x)" in diag_text or "Option" in diag_text or "closure" in diag_text:
            return "unbound_name_placeholder_or_bare_ok"
        return "unbound_name"
    return str(rec.get("status") or "unknown")


def summarize_arm(results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(results)
    ranks = Counter()
    errors = Counter()
    root_causes = Counter()
    mode_ranks: Dict[str, Counter] = defaultdict(Counter)
    for r in results:
        rank = round(float(r.get("rank") or 0.0), 2)
        if rank not in RANK_BUCKETS:
            rank = min(RANK_BUCKETS, key=lambda b: abs(b - rank))
        ranks[f"{rank:.2f}"] += 1
        mode_ranks[str(r.get("mode") or "unknown")][f"{rank:.2f}"] += 1
        if float(r.get("rank") or 0.0) < 1.0:
            for cat in r.get("error_categories") or []:
                errors[cat] += 1
            root_causes[_root_error_category(r)] += 1
    compile_count = sum(1 for r in results if float(r.get("rank") or 0.0) >= 0.60)
    pass_count = sum(1 for r in results if abs(float(r.get("rank") or 0.0) - 1.0) < 1e-9)
    tokens = [
        int((r.get("generated") or {}).get("tokens_generated") or 0) for r in results
    ]
    walls = [float((r.get("generated") or {}).get("wall_s") or 0.0) for r in results]
    prefills = [
        float((r.get("generated") or {}).get("prefill_ms") or 0.0) for r in results
    ]
    decodes = [
        float((r.get("generated") or {}).get("decode_ms") or 0.0) for r in results
    ]
    return {
        "n": n,
        "rank_distribution": {f"{b:.2f}": int(ranks.get(f"{b:.2f}", 0)) for b in RANK_BUCKETS},
        "compile_count": compile_count,
        "compile_rate": compile_count / n if n else 0.0,
        "full_pass_count": pass_count,
        "full_pass_rate": pass_count / n if n else 0.0,
        "mean_tokens_generated": sum(tokens) / n if n else 0.0,
        "total_tokens_generated": sum(tokens),
        "mean_wall_s": sum(walls) / n if n else 0.0,
        "mean_prefill_ms": sum(prefills) / n if n else 0.0,
        "mean_decode_ms": sum(decodes) / n if n else 0.0,
        "token_percentiles": {
            "p50": percentile(tokens, 0.50),
            "p90": percentile(tokens, 0.90),
            "p99": percentile(tokens, 0.99),
        },
        "top_errors": [
            {"category": k, "count": v} for k, v in errors.most_common(10)
        ],
        "top5_errors": [{"category": k, "count": v} for k, v in errors.most_common(5)],
        "root_cause_categories": [
            {"category": k, "count": v} for k, v in root_causes.most_common()
        ],
        "rank_by_mode": {
            mode: {
                f"{b:.2f}": int(cnt.get(f"{b:.2f}", 0)) for b in RANK_BUCKETS
            }
            for mode, cnt in sorted(mode_ranks.items())
        },
    }


def run_baseline(args: argparse.Namespace) -> Dict[str, Any]:
    from transformers import AutoTokenizer

    repo = Path(args.blood_repo).resolve()
    dev_path = Path(args.dev_jsonl).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report_path).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    blood_bin = _resolve_blood_binary(args.blood_bin)
    if not blood_bin:
        raise RuntimeError("blood binary not found")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    rows: List[Dict[str, Any]] = []
    with dev_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    slice_rows = select_dev_slice(rows, n_tasks=args.n_tasks)
    skill_text = Path(args.skill_md).read_text(encoding="utf-8")
    skill_tokens = len(tokenizer(skill_text, add_special_tokens=False)["input_ids"])

    packages = {str(p["prefix"]): p for p in discover_packages(repo)}
    package_files_cache: Dict[str, Dict[str, str]] = {}

    def package_files(prefix: str) -> Dict[str, str]:
        if prefix not in package_files_cache:
            package_files_cache[prefix] = package_sandbox_files(packages[prefix], repo)
        return package_files_cache[prefix]

    def render(prompt: str) -> str:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    results_by_arm: Dict[str, List[Dict[str, Any]]] = {"arm0": [], "arm1": []}
    raw_records: List[Dict[str, Any]] = []
    checkpoint_path = out_dir / "baseline_checkpoint.jsonl"
    done_keys = set()
    if args.resume and checkpoint_path.is_file():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            done_keys.add((rec["arm"], rec["task_id"]))
            raw_records.append(rec)
    oracle = BloodOracle(blood_bin=blood_bin, timeout_s=args.oracle_timeout)

    def evaluate_gen(task: Mapping[str, Any], gen: Mapping[str, Any]):
        extracted = extract_body(gen.get("text", ""), task) if gen.get("ok") else ""
        if gen.get("ok"):
            files = dict(package_files(str(task["package"])))
            src = files[str(task["file"])]
            files[str(task["file"])] = assemble_candidate_source(
                src,
                int(task["target_inner_start"]),
                int(task["target_inner_end"]),
                extracted,
            )
            state: Dict[str, Any] = {
                "files": files,
                "mode": str(task["mode"]),
                "timeout_s": args.oracle_timeout,
            }
            if task.get("test_names"):
                state["tests"] = list(task["test_names"])
            verdict = oracle.check(state)
            rank = float(verdict.rank)
            status = verdict.status
            blame_ids = list(verdict.blame_ids)
            feedback = verdict.feedback
            error_categories = _diagnostic_category(verdict)
            diag_summary = {
                "diagnostics": (feedback.get("diagnostics") or [])[:4],
                "failures": (feedback.get("failures") or [])[:4],
                "findings": (feedback.get("findings") or [])[:4],
            }
        else:
            rank = 0.0
            status = "generation_error"
            blame_ids = ["generation_error"]
            error_categories = ["generation_error"]
            diag_summary = {"error": gen.get("error")}
        return extracted, status, rank, blame_ids, error_categories, diag_summary

    if args.rescore_only:
        full_path = out_dir / "baseline_full_results.json"
        source_path = full_path if full_path.is_file() else checkpoint_path
        if source_path.suffix == ".json":
            existing = json.loads(source_path.read_text(encoding="utf-8"))
        else:
            existing = [
                json.loads(line)
                for line in source_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        task_by_id = {str(t["task_id"]): t for t in slice_rows}
        raw_records = []
        results_by_arm = {"arm0": [], "arm1": []}
        for rec in existing:
            task = task_by_id.get(str(rec.get("task_id")))
            if task is None:
                continue
            gen = rec.get("generated") or {}
            (
                extracted,
                status,
                rank,
                blame_ids,
                error_categories,
                diag_summary,
            ) = evaluate_gen(task, gen)
            rec = dict(rec)
            rec.update(
                {
                    "extracted_body": extracted,
                    "status": status,
                    "rank": rank,
                    "blame_ids": blame_ids,
                    "error_categories": error_categories,
                    "diagnostics": diag_summary,
                }
            )
            raw_records.append(rec)
            results_by_arm[rec["arm"]].append(rec)

    for arm in (() if args.rescore_only else ("arm0", "arm1")):
        for idx, task in enumerate(slice_rows, 1):
            key = (arm, str(task["task_id"]))
            if key in done_keys:
                continue
            arm0_prompt = str(task["prompt"])
            if arm == "arm0":
                user_prompt = arm0_prompt
            else:
                user_prompt = (
                    "Blood language reference (SKILL.md pinned to the benchmark release):\n\n"
                    + skill_text
                    + "\n\n---\n\n"
                    + arm0_prompt
                )
            user_prompt_tokens = len(
                tokenizer(user_prompt, add_special_tokens=False)["input_ids"]
            )
            rendered_prompt = render(user_prompt)
            prompt_tokens = len(
                tokenizer(rendered_prompt, add_special_tokens=False)["input_ids"]
            )
            print(
                f"[run] {arm} {idx}/{len(slice_rows)} {task['task_id']} "
                f"prompt_tokens={prompt_tokens}",
                flush=True,
            )
            gen = run_generation(
                onb_cli=args.onb_cli,
                model_path=args.model_gguf,
                prompt=rendered_prompt,
                max_tokens=args.max_tokens,
                n_ctx=args.n_ctx,
                threads=args.threads,
                timeout_s=args.generation_timeout,
            )
            (
                extracted,
                status,
                rank,
                blame_ids,
                error_categories,
                diag_summary,
            ) = evaluate_gen(task, gen)
            rec = {
                "arm": arm,
                "task_id": str(task["task_id"]),
                "package": task["package"],
                "file": task["file"],
                "mode": task["mode"],
                "target_name": task["target_name"],
                "target_lines": task["target_lines"],
                "prompt_tokens": prompt_tokens,
                "user_prompt_tokens": user_prompt_tokens,
                "max_tokens": args.max_tokens,
                "n_ctx": args.n_ctx,
                "generated": gen,
                "extracted_body": extracted,
                "status": status,
                "rank": rank,
                "blame_ids": blame_ids,
                "error_categories": error_categories,
                "diagnostics": diag_summary,
            }
            raw_records.append(rec)
            results_by_arm[arm].append(rec)
            with checkpoint_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    for rec in raw_records:
        if rec not in results_by_arm[rec["arm"]]:
            results_by_arm[rec["arm"]].append(rec)

    arm_stats = {arm: summarize_arm(results_by_arm[arm]) for arm in ("arm0", "arm1")}
    # Representative failure/success examples (2-3 raw generations per arm).
    examples: Dict[str, List[Dict[str, Any]]] = {"arm0": [], "arm1": []}
    for arm in ("arm0", "arm1"):
        recs = sorted(results_by_arm[arm], key=lambda r: str(r.get("task_id")))
        picked: List[Dict[str, Any]] = []
        for bucket in RANK_BUCKETS:
            for rec in recs:
                if abs(float(rec.get("rank") or 0.0) - bucket) < 1e-9:
                    if rec not in picked:
                        picked.append(rec)
                    break
            if len(picked) >= 3:
                break
        if len(picked) < 3:
            for rec in recs:
                if rec not in picked:
                    picked.append(rec)
                if len(picked) >= 3:
                    break
        for rec in picked:
            examples[arm].append(
                {
                    "task_id": rec["task_id"],
                    "target_name": rec["target_name"],
                    "mode": rec["mode"],
                    "rank": rec["rank"],
                    "status": rec["status"],
                    "raw_generation": rec.get("generated", {}).get("text", ""),
                    "extracted_body": rec.get("extracted_body", ""),
                    "blame_ids": rec.get("blame_ids", []),
                    "diagnostics": rec.get("diagnostics", {}),
                    "tokens_generated": rec.get("generated", {}).get("tokens_generated"),
                    "wall_s": rec.get("generated", {}).get("wall_s"),
                }
            )

    max_prompt_tokens = {
        arm: max(
            (int(r.get("prompt_tokens") or 0) for r in results_by_arm[arm]),
            default=0,
        )
        for arm in ("arm0", "arm1")
    }
    max_user_prompt_tokens = {
        arm: max(
            (int(r.get("user_prompt_tokens") or 0) for r in results_by_arm[arm]),
            default=0,
        )
        for arm in ("arm0", "arm1")
    }
    report = {
        "schema": "onb.blood_cpu_baseline.v1",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {
            "name": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "gguf_path": str(Path(args.model_gguf).resolve()),
            "gguf_quantization": "Q4_K_M",
            "gguf_sha256": _sha256_file(Path(args.model_gguf)),
            "gguf_bytes": Path(args.model_gguf).stat().st_size,
            "tokenizer": args.tokenizer,
            "runtime": args.onb_cli,
            "device": "cpu",
            "threads": int(args.threads),
            "n_ctx": int(args.n_ctx),
            "max_tokens": int(args.max_tokens),
            "temperature": 0.0,
            "seed": 42,
            "decoding": "greedy",
        },
        "blood": {
            "repo": str(repo),
            "blood_bin": blood_bin,
            "skill_md": str(Path(args.skill_md).resolve()),
            "skill_md_tokens": skill_tokens,
        },
        "slice": {
            "dev_jsonl": str(dev_path),
            "dev_total": len(rows),
            "selected_n": len(slice_rows),
            "mode_counts": dict(Counter(str(r["mode"]) for r in slice_rows)),
            "packages": sorted({str(r["package"]) for r in slice_rows}),
            "task_ids": [str(r["task_id"]) for r in slice_rows],
            "max_prompt_tokens": max_prompt_tokens,
            "max_user_prompt_tokens": max_user_prompt_tokens,
            "context_fits": {
                arm: (max_prompt_tokens[arm] + args.max_tokens <= args.n_ctx)
                for arm in ("arm0", "arm1")
            },
        },
        "arms": {
            "arm0": {"description": "bare base model, minimal task prompt only"},
            "arm1": {
                "description": "base model + skills/blood/SKILL.md in prompt",
                "skill_prefix_tokens": skill_tokens,
            },
        },
        "metrics": arm_stats,
        "examples": examples,
        "task_ids": [str(r["task_id"]) for r in slice_rows],
    }
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    # Save full per-task records (local artifact) for audit.
    full_path = out_dir / "baseline_full_results.json"
    full_path.write_text(
        json.dumps(raw_records, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"metrics": arm_stats, "slice": report["slice"]}, indent=2), flush=True)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-jsonl", default=str(REPO_ROOT / "experiments/blood_swarm/data/dev.jsonl"))
    parser.add_argument("--blood-repo", default="/home/vm/.cache/exp010_blood/blood")
    parser.add_argument("--blood-bin", default=None)
    parser.add_argument(
        "--skill-md",
        default="/home/vm/.cache/exp010_blood/blood/skills/blood/SKILL.md",
    )
    parser.add_argument(
        "--model-gguf",
        default="/home/vm/.cache/exp010_blood/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf",
    )
    parser.add_argument(
        "--onb-cli",
        default="/home/vm/repositories/open-neural-bus.cpp/build/onb-cli",
    )
    parser.add_argument("--tokenizer", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--n-tasks", type=int, default=24)
    parser.add_argument("--max-tokens", type=int, default=640)
    parser.add_argument("--n-ctx", type=int, default=16384)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--generation-timeout", type=float, default=1800.0)
    parser.add_argument("--oracle-timeout", type=float, default=30.0)
    parser.add_argument(
        "--out-dir", default=str(REPO_ROOT / "experiments/blood_swarm/out")
    )
    parser.add_argument(
        "--report-path",
        default=str(REPO_ROOT / "experiments/blood_swarm/artifacts/cpu_baseline_report.json"),
    )
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument(
        "--rescore-only",
        action="store_true",
        help="re-extract and re-evaluate saved raw generations without calling the model",
    )
    args = parser.parse_args(argv)
    run_baseline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
