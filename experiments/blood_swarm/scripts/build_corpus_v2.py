#!/usr/bin/env python
"""EXP-010 Phase 1.5 CPU-only corpus expansion (train_tasks_v2 + CPT chunks).

Never modifies ``data/dev.jsonl`` or ``data/test.jsonl``.  Excludes all dev/test
package prefixes and file paths before any extraction, verifies gold targets via
workspace-aware ``blood check``/VM tests, and runs a mandatory zero-leak audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "src"
for p in (str(SRC), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from transformers import AutoTokenizer  # noqa: E402

from experiments.blood_swarm import corpus_v2 as c2  # noqa: E402
from experiments.blood_swarm.dataset import (  # noqa: E402
    discover_packages,
    percentile,
    sha256_file,
    summarize_tasks,
)

DATA_DIR = REPO_ROOT / "experiments/blood_swarm/data"
ARTIFACTS_DIR = REPO_ROOT / "experiments/blood_swarm/artifacts"
PHASE1_MANIFEST = ARTIFACTS_DIR / "split_manifest.json"
V2_MANIFEST = ARTIFACTS_DIR / "split_manifest_v2.json"
AUDIT_CACHE = ARTIFACTS_DIR / "phase15_package_audit.json"
TEST_CACHE = ARTIFACTS_DIR / "phase15_test_verification.json"

# Step 1 time-boxed diagnosis sample (15 of the 68 Phase 1 "unknown"/refused packages).
STEP1_SAMPLE_REASONS: Dict[str, str] = {
    ".": "workspace_root_path: std is not a directory inside checkout",
    "apps/blood-sd": "workspace_refused: dependency 'regex' is not a workspace member",
    "apps/btoml": "workspace_refused: dependency 'toml' is not a workspace member",
    "bench/everyday/etl": "workspace_refused: dependency 'bsqlite' is not a workspace member",
    "bench/ui": "workspace_refused: dependency 'ui' is not a workspace member",
    "examples/easyracer": "workspace_refused: dependency 'http' is not a workspace member",
    "pkg/blas": "workspace_refused: include 'pkg/blas/*.blood' matched no files (root-relative path)",
    "pkg/bsqlite/cabi": "workspace_refused: dependency 'bsqlite' is not a workspace member",
    "pkg/image/cabi": "workspace_refused: dependency 'image' is not a workspace member",
    "pkg/materials": "workspace_refused: dependency 'noise' is not a workspace member",
    "pkg/objc": "workspace_refused: include 'pkg/objc/*.blood' matched no files (root-relative path)",
    "pkg/ratelimit": "workspace_refused: dependency 'verify' is not a workspace member",
    "pkg/sql/sqlite": "workspace_refused: dependency 'sql' is not a workspace member",
    "pkg/ui/desktop": "workspace_refused: include 'pkg/ui/desktop/*.blood' matched no files (root-relative path)",
    "pkg/ui/render_plan": "workspace_refused: dependency 'gpu' is not a workspace member",
}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _token_stats(values: Sequence[int]) -> Dict[str, Any]:
    vals = [int(v) for v in values]
    return {
        "total": sum(vals),
        "p50": round(percentile(vals, 0.50), 3),
        "p90": round(percentile(vals, 0.90), 3),
        "p99": round(percentile(vals, 0.99), 3),
        "max": max(vals) if vals else 0,
        "min": min(vals) if vals else 0,
        "mean": round(sum(vals) / len(vals), 3) if vals else 0.0,
    }


def summarize_tasks_v2(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    modes = Counter(str(r.get("mode")) for r in rows)
    verified = sum(1 for r in rows if bool(r.get("verified")))
    parse_only = sum(1 for r in rows if not bool(r.get("verified")))
    verifications = Counter(str(r.get("verification") or "") for r in rows)
    return {
        "count": len(rows),
        "mode_counts": dict(sorted(modes.items())),
        "verified": verified,
        "verified_fraction": round(verified / len(rows), 6) if rows else 0.0,
        "parse_only": parse_only,
        "parse_only_fraction": round(parse_only / len(rows), 6) if rows else 0.0,
        "verification_methods": dict(sorted(verifications.items())),
        "verified_mode_counts": dict(
            sorted(Counter(str(r.get("mode")) for r in rows if r.get("verified")).items())
        ),
        "packages": len({str(r.get("package")) for r in rows}),
        "package_count_by_mode": {
            m: len({str(r.get("package")) for r in rows if r.get("mode") == m})
            for m in sorted(modes)
        },
        "prompt_tokens": _token_stats([int(r.get("prompt_tokens") or 0) for r in rows]),
        "target_body_tokens": _token_stats(
            [int(r.get("body_tokens") or 0) for r in rows]
        ),
        "total_tokens": _token_stats(
            [
                int(r.get("prompt_tokens") or 0) + int(r.get("body_tokens") or 0)
                for r in rows
            ]
        ),
        "target_lines": _token_stats([int(r.get("target_lines") or 0) for r in rows]),
    }


def summarize_chunks_v2(
    rows: Sequence[Mapping[str, Any]],
    *,
    raw_compiler: bool = False,
) -> Dict[str, Any]:
    by_dir: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        d = str(row.get("source_dir") or "")
        entry = by_dir.setdefault(
            d,
            {
                "chunks": 0,
                "tokens": 0,
                "packages": set(),
                "files": set(),
                "source_package_check_ok": 0,
            },
        )
        entry["chunks"] += 1
        entry["tokens"] += int(row.get("tokens") or 0)
        entry["packages"].add(str(row.get("package") or ""))
        entry["files"].add(str(row.get("repo_path") or row.get("file") or ""))
        if row.get("package_check_ok"):
            entry["source_package_check_ok"] += 1
    dir_out: Dict[str, Any] = {}
    for d in sorted(by_dir):
        e = by_dir[d]
        dir_out[d] = {
            "chunks": e["chunks"],
            "tokens": e["tokens"],
            "packages": len(e["packages"]),
            "files": len(e["files"]),
            "chunk_check_ok_fraction": round(
                e["source_package_check_ok"] / e["chunks"], 6
            )
            if e["chunks"]
            else 0.0,
        }
    tokens = [int(r.get("tokens") or 0) for r in rows]
    check_ok = sum(1 for r in rows if r.get("package_check_ok"))
    return {
        "count": len(rows),
        "total_tokens": sum(tokens),
        "token_stats": _token_stats(tokens),
        "by_source_dir": dir_out,
        "packages": len({str(r.get("package") or "") for r in rows}),
        "files": len({str(r.get("repo_path") or r.get("file") or "") for r in rows}),
        "source_package_check_ok_chunks": check_ok,
        "syntax_check_pass_fraction": round(check_ok / len(rows), 6) if rows else 0.0,
        "syntax_check_note": (
            "raw compiler chunks are parse-only; main CPT chunks come only from "
            "workspace-aware blood check-passing packages"
            if raw_compiler
            else "all chunks come from workspace-aware blood check-passing packages"
        ),
    }


def _candidate_packages(index: c2.PackageIndex, excluded: Sequence[str]) -> List[str]:
    out = []
    for pkg in index.packages:
        prefix = str(pkg["prefix"])
        if prefix in (".", "compiler"):
            continue
        if c2.is_excluded_prefix(prefix, excluded):
            continue
        out.append(prefix)
    return sorted(out)


def _old_step1_summary(
    old_explore_path: Path,
    index: c2.PackageIndex,
    audit_results: Mapping[str, Mapping[str, Any]],
    excluded: Sequence[str],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "sample_n": len(STEP1_SAMPLE_REASONS),
        "sample_reasons": STEP1_SAMPLE_REASONS,
        "sample_reason_categories": dict(
            sorted(
                Counter(
                    "workspace_root_path"
                    if "workspace_root_path" in v
                    else "workspace_dep_missing"
                    if "dependency" in v
                    else "workspace_include_root_relative"
                    for v in STEP1_SAMPLE_REASONS.values()
                ).items()
            )
        ),
        "sample_unblocked_by_workspace_audit": {},
    }
    for prefix in sorted(STEP1_SAMPLE_REASONS):
        if prefix in audit_results:
            out["sample_unblocked_by_workspace_audit"][prefix] = bool(
                audit_results[prefix].get("ok")
            )
        elif prefix == ".":
            out["sample_unblocked_by_workspace_audit"][prefix] = False
    if old_explore_path.is_file():
        try:
            old = json.loads(old_explore_path.read_text(encoding="utf-8"))
            old_unknown = []
            for k, v in old.items():
                rel = k.replace("/home/vm/.cache/exp010_blood/blood", "").lstrip("/") or "."
                if rel in ("std", "compiler") or rel.startswith("std/") or rel.startswith("compiler/"):
                    continue
                if c2.is_excluded_prefix(rel, excluded):
                    continue
                if not v.get("ok") and v.get("code") == "unknown":
                    old_unknown.append(rel)
            old_unknown = sorted(old_unknown)
            now_ok = [p for p in old_unknown if audit_results.get(p, {}).get("ok")]
            out["phase1_unknown_refused_n"] = len(old_unknown)
            out["phase1_unknown_refused_now_check_ok"] = len(now_ok)
            out["phase1_unknown_refused_now_failing"] = len(old_unknown) - len(now_ok)
            out["phase1_unknown_refused_now_ok_prefixes_sample"] = now_ok[:20]
        except Exception as exc:
            out["old_explore_audit_error"] = repr(exc)
    return out


def _load_phase1_exclusions(data_dir: Path) -> tuple[List[str], List[Dict[str, Any]], List[Dict[str, Any]]]:
    dev_rows = _load_jsonl(data_dir / "dev.jsonl")
    test_rows = _load_jsonl(data_dir / "test.jsonl")
    excluded = sorted(
        {str(r["package"]) for r in dev_rows + test_rows}
    )
    return excluded, dev_rows, test_rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blood-repo", default="/home/vm/.cache/exp010_blood/blood")
    parser.add_argument("--blood-bin", default=None)
    parser.add_argument("--tokenizer", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--artifacts-dir", default=str(ARTIFACTS_DIR))
    parser.add_argument("--stage", choices=["audit", "build", "all"], default="all")
    parser.add_argument("--audit-timeout", type=float, default=90.0)
    parser.add_argument("--audit-workers", type=int, default=1)
    parser.add_argument("--test-timeout", type=float, default=120.0)
    parser.add_argument("--include-compiler-raw", action="store_true")
    parser.add_argument("--max-active-audits", type=int, default=0)
    parser.add_argument("--cpt-target-tokens", type=int, default=c2.CPT_TARGET_TOTAL_TOKENS)
    parser.add_argument("--no-test-verify", action="store_true")
    parser.add_argument(
        "--old-explore-audit",
        default="/home/vm/.cache/exp010_blood/explore_pkg_audit.json",
    )
    args = parser.parse_args(argv)

    started = time.time()
    data_dir = Path(args.data_dir).resolve()
    artifacts_dir = Path(args.artifacts_dir).resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    audit_cache = artifacts_dir / "phase15_package_audit.json"
    test_cache = artifacts_dir / "phase15_test_verification.json"
    manifest_path = artifacts_dir / "split_manifest_v2.json"
    phase1_manifest_path = artifacts_dir / "split_manifest.json"

    phase1_manifest = json.loads(phase1_manifest_path.read_text(encoding="utf-8"))
    dev_hash_before = sha256_file(data_dir / "dev.jsonl")
    test_hash_before = sha256_file(data_dir / "test.jsonl")
    if dev_hash_before != phase1_manifest["split_hashes_sha256"]["dev"]:
        raise SystemExit("dev.jsonl hash changed before Phase 1.5 started")
    if test_hash_before != phase1_manifest["split_hashes_sha256"]["test"]:
        raise SystemExit("test.jsonl hash changed before Phase 1.5 started")

    excluded, dev_rows, test_rows = _load_phase1_exclusions(data_dir)
    devtest_body_hashes = {
        str(r["gold_body_sha256"]) for r in dev_rows + test_rows
    }
    repo = Path(args.blood_repo).resolve()
    blood_bin = args.blood_bin or "/home/vm/.cache/exp010_blood/bin/blood"
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    packages = discover_packages(repo)
    index = c2.PackageIndex.build(repo, packages)
    prefixes = _candidate_packages(index, excluded)
    print(
        f"[phase15] packages={len(index.packages)} candidates={len(prefixes)} "
        f"excluded_devtest={len(excluded)}",
        flush=True,
    )

    audit_results = c2.audit_packages_workspace(
        index,
        prefixes,
        blood_bin,
        timeout_s=args.audit_timeout,
        workers=args.audit_workers,
        cache_path=audit_cache,
        progress=True,
    )
    reason_counts = Counter(
        str((audit_results.get(p) or {}).get("reason") or "missing") for p in prefixes
    )
    ok_prefixes = sorted(p for p in prefixes if audit_results.get(p, {}).get("ok"))
    print(
        f"[phase15] audit ok={len(ok_prefixes)}/{len(prefixes)} reasons={dict(sorted(reason_counts.items()))}",
        flush=True,
    )
    step1 = _old_step1_summary(
        Path(args.old_explore_audit), index, audit_results, excluded
    )
    print(f"[phase15] step1={json.dumps(step1, sort_keys=True)[:600]}", flush=True)

    if args.stage == "audit":
        return 0

    # ------------------------------------------------------------------
    # 1) train_tasks_v2.jsonl
    # ------------------------------------------------------------------
    task_packages = [
        p
        for p in prefixes
        if audit_results.get(p, {}).get("reason")
        not in ("closure_too_large", "closure_error", "missing_dep")
    ]
    all_candidates: List[Dict[str, Any]] = []
    per_pkg_stats: Dict[str, Any] = {}
    extract_started = time.time()
    for i, prefix in enumerate(task_packages, 1):
        pkg = index.by_prefix[prefix]
        try:
            cands, stats = c2.build_task_candidates_v2(
                repo, [pkg], tokenizer=tokenizer
            )
        except Exception as exc:
            print(f"[extract-v2] ERROR {prefix}: {exc!r}", flush=True)
            per_pkg_stats[prefix] = {"error": repr(exc)}
            continue
        for c in cands:
            c["package_check_ok"] = bool(audit_results.get(prefix, {}).get("ok"))
            c["package_audit_reason"] = str(
                audit_results.get(prefix, {}).get("reason") or ""
            )
        all_candidates.extend(cands)
        per_pkg_stats[prefix] = stats
        if i % 15 == 0 or i == len(task_packages):
            print(
                f"[extract-v2] {i}/{len(task_packages)} candidates={len(all_candidates)} "
                f"{time.time()-extract_started:.1f}s last={prefix}",
                flush=True,
            )
    print(
        f"[extract-v2] total candidates={len(all_candidates)} in {time.time()-extract_started:.1f}s",
        flush=True,
    )
    deduped_tasks, task_dedup = c2.dedupe_tasks_v2(
        all_candidates, forbidden_hashes=devtest_body_hashes
    )
    print(
        f"[extract-v2] dedupe={task_dedup} kept={len(deduped_tasks)}",
        flush=True,
    )

    # Verify selected test tasks via workspace-aware VM tests per check-passing package.
    test_verification: Dict[str, Any] = {}
    if test_cache.is_file():
        try:
            cached_tv = json.loads(test_cache.read_text(encoding="utf-8"))
            if isinstance(cached_tv, dict):
                test_verification = dict(cached_tv.get("packages") or {})
        except Exception:
            test_verification = {}
    if not args.no_test_verify:
        test_req: Dict[str, set] = defaultdict(set)
        for t in deduped_tasks:
            pkg = str(t["package"])
            if (
                t.get("mode") == "test"
                and audit_results.get(pkg, {}).get("ok")
                and t.get("test_names")
            ):
                test_req[pkg].update(str(n) for n in t["test_names"])
        for pkg in sorted(test_req):
            names = sorted(test_req[pkg])
            cache_key = f"{pkg}::{len(names)}::{hashlib.sha256('|'.join(names).encode()).hexdigest()[:16]}"
            if cache_key in test_verification:
                print(f"[test-verify] cache hit {pkg}", flush=True)
                continue
            res = c2.verify_package_tests_workspace(
                index,
                pkg,
                names,
                blood_bin,
                timeout_s=args.test_timeout,
            )
            test_verification[cache_key] = {
                "package": pkg,
                "n_requested": len(names),
                "executed": res.get("executed"),
                "timed_out": res.get("timed_out"),
                "error": res.get("error"),
                "seconds": res.get("seconds"),
                "returncode": res.get("returncode"),
                "passed": res.get("passed"),
                "failed": res.get("failed"),
                "executed_count": res.get("executed_count"),
                "passed_count": res.get("passed_count"),
                "failed_count": res.get("failed_count"),
            }
            print(
                f"[test-verify] {pkg} requested={len(names)} executed={res.get('executed')} "
                f"passed={res.get('passed_count')} failed={res.get('failed_count')} "
                f"{res.get('seconds')}s err={res.get('error')}",
                flush=True,
            )
            _write_json(
                test_cache,
                {
                    "schema": c2.V2_SCHEMA,
                    "packages": test_verification,
                },
            )

    final_tasks: List[Dict[str, Any]] = []
    drops_test_unverified = 0
    for t in deduped_tasks:
        pkg = str(t["package"])
        audit = audit_results.get(pkg, {})
        t = dict(t)
        t["split"] = "train"
        if audit.get("ok"):
            if t.get("mode") == "compile":
                t["verified"] = True
                t["verification"] = "blood_check_workspace"
                t["gold_verified"] = True
                t["gold_status"] = "verified"
                t["gold_rank"] = 1.0
            else:
                names = [str(n) for n in (t.get("test_names") or [])]
                cache_key = f"{pkg}::{len(set(names))}::{hashlib.sha256('|'.join(sorted(set(names))).encode()).hexdigest()[:16]}"
                res = test_verification.get(cache_key) or {}
                passed = res.get("passed") or {}
                if res.get("executed") and names and all(bool(passed.get(n)) for n in names):
                    t["verified"] = True
                    t["verification"] = "blood_check_workspace+vm_tests"
                    t["gold_verified"] = True
                    t["gold_status"] = "verified"
                    t["gold_rank"] = 1.0
                else:
                    drops_test_unverified += 1
                    continue
        else:
            t["verified"] = False
            t["verification"] = "parse_only"
            t["gold_verified"] = False
            t["gold_status"] = "parse_only"
            t["gold_rank"] = 0.0
        final_tasks.append(t)
    final_tasks.sort(key=lambda r: str(r["task_id"]))
    tasks_path = data_dir / "train_tasks_v2.jsonl"
    _write_jsonl(tasks_path, final_tasks)
    task_summary = summarize_tasks_v2(final_tasks)
    task_summary["file"] = str(tasks_path.relative_to(REPO_ROOT))
    task_summary["sha256"] = sha256_file(tasks_path)
    task_summary["dedupe"] = task_dedup
    task_summary["test_gold_unverified_dropped"] = drops_test_unverified
    task_summary["package_breakdown"] = dict(
        sorted(Counter(str(r["package"]) for r in final_tasks).items())
    )
    task_summary["source_dir_breakdown"] = {
        d: {
            "tasks": sum(1 for r in final_tasks if str(r.get("source_dir")) == d),
            "tokens": sum(
                int(r.get("body_tokens") or 0) + int(r.get("prompt_tokens") or 0)
                for r in final_tasks
                if str(r.get("source_dir")) == d
            ),
        }
        for d in sorted({str(r.get("source_dir")) for r in final_tasks})
    }
    print(
        f"[tasks-v2] rows={len(final_tasks)} modes={task_summary['mode_counts']} "
        f"verified={task_summary['verified']} tokens={task_summary['total_tokens']['total']} "
        f"test_dropped={drops_test_unverified}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2) train_syntax_cpt.jsonl (clean check-passing packages only)
    # ------------------------------------------------------------------
    cpt_chunks: List[Dict[str, Any]] = []
    cpt_chunk_stats: Counter = Counter()
    cpt_pkg_stats: Dict[str, Any] = {}
    chunk_started = time.time()
    for i, prefix in enumerate(ok_prefixes, 1):
        top = prefix.split("/", 1)[0]
        if top not in c2.CPT_DIRS:
            continue
        pkg = index.by_prefix[prefix]
        sandbox_files = c2.package_sandbox_files(pkg, repo)
        for rel, text in sorted(sandbox_files.items()):
            if rel == "package.blood":
                continue
            chunks, st = c2.build_file_chunks(
                f"{prefix}/{rel}", text, tokenizer
            )
            for k, v in st.items():
                cpt_chunk_stats[k] += int(v)
            for chunk_idx, ch in enumerate(chunks):
                cpt_chunks.append(
                    {
                        "chunk_id": f"cpt::{prefix}::{rel}::{chunk_idx}",
                        "schema": c2.V2_CPT_SCHEMA,
                        "package": prefix,
                        "source_dir": top,
                        "file": rel,
                        "repo_path": f"{prefix}/{rel}",
                        "chunk_index": chunk_idx,
                        "item_count": int(ch.get("item_count") or 0),
                        "tokens": int(ch.get("tokens") or 0),
                        "text": ch["text"],
                        "package_check_ok": True,
                        "syntax_check": "blood_check_workspace_package_pass",
                        "split": "train_cpt",
                    }
                )
        cpt_pkg_stats[prefix] = {
            "files_chunked": len([r for r in sandbox_files if r != "package.blood"]),
        }
        if i % 15 == 0 or i == len(ok_prefixes):
            print(
                f"[cpt] {i}/{len(ok_prefixes)} raw_chunks={len(cpt_chunks)} "
                f"tokens={sum(c['tokens'] for c in cpt_chunks)} "
                f"{time.time()-chunk_started:.1f}s",
                flush=True,
            )
    raw_cpt_tokens = sum(c["tokens"] for c in cpt_chunks)
    deduped_chunks, chunk_dedup = c2.dedupe_chunks(cpt_chunks)
    print(
        f"[cpt] raw_chunks={len(cpt_chunks)} raw_tokens={raw_cpt_tokens} "
        f"dedupe={chunk_dedup} kept_chunks={len(deduped_chunks)} "
        f"kept_tokens={sum(c['tokens'] for c in deduped_chunks)}",
        flush=True,
    )
    selected_chunks, selection_stats = c2.select_chunks_to_budget(
        deduped_chunks, target_tokens=args.cpt_target_tokens
    )
    _write_jsonl(data_dir / "train_syntax_cpt.jsonl", selected_chunks)
    cpt_summary = summarize_chunks_v2(selected_chunks)
    cpt_summary["file"] = "experiments/blood_swarm/data/train_syntax_cpt.jsonl"
    cpt_summary["sha256"] = sha256_file(data_dir / "train_syntax_cpt.jsonl")
    cpt_summary["raw_chunk_stats"] = dict(cpt_chunk_stats)
    cpt_summary["raw_chunks"] = len(cpt_chunks)
    cpt_summary["raw_tokens"] = raw_cpt_tokens
    cpt_summary["dedupe"] = chunk_dedup
    cpt_summary["selection"] = selection_stats
    print(
        f"[cpt] selected chunks={len(selected_chunks)} tokens={cpt_summary['total_tokens']} "
        f"by_dir={cpt_summary['by_source_dir']}",
        flush=True,
    )

    # Optional compiler raw-only chunks (separate ablation file, never mixed in).
    compiler_chunks: List[Dict[str, Any]] = []
    compiler_summary: Optional[Dict[str, Any]] = None
    if args.include_compiler_raw:
        comp_dir = repo / "compiler"
        raw_comp: List[Dict[str, Any]] = []
        for p in sorted(comp_dir.rglob("*.blood")):
            rel = p.relative_to(repo).as_posix()
            text = p.read_text(encoding="utf-8", errors="replace")
            chunks, _st = c2.build_file_chunks(rel, text, tokenizer)
            for idx, ch in enumerate(chunks):
                raw_comp.append(
                    {
                        "chunk_id": f"compiler_raw::{rel}::{idx}",
                        "schema": c2.V2_CPT_SCHEMA,
                        "package": "compiler",
                        "source_dir": "compiler",
                        "file": rel,
                        "repo_path": rel,
                        "chunk_index": idx,
                        "item_count": int(ch.get("item_count") or 0),
                        "tokens": int(ch.get("tokens") or 0),
                        "text": ch["text"],
                        "package_check_ok": False,
                        "syntax_check": "parse_only",
                        "split": "train_compiler_raw",
                    }
                )
        compiler_chunks, comp_dedup = c2.dedupe_chunks(raw_comp)
        _write_jsonl(data_dir / "train_compiler_raw.jsonl", compiler_chunks)
        compiler_summary = summarize_chunks_v2(compiler_chunks, raw_compiler=True)
        compiler_summary["file"] = "experiments/blood_swarm/data/train_compiler_raw.jsonl"
        compiler_summary["sha256"] = sha256_file(data_dir / "train_compiler_raw.jsonl")
        compiler_summary["dedupe"] = comp_dedup
        print(
            f"[compiler-raw] chunks={len(compiler_chunks)} tokens={compiler_summary['total_tokens']}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 3) idiom coverage + mandatory zero-leakage audit
    # ------------------------------------------------------------------
    idiom_tasks = c2.count_idioms_tasks(final_tasks)
    idiom_cpt = c2.count_idioms_chunks(selected_chunks)
    idiom_compiler = (
        c2.count_idioms_chunks(compiler_chunks) if compiler_chunks else {}
    )
    idiom_combined = {
        k: int(idiom_tasks.get(k, 0) + idiom_cpt.get(k, 0) + idiom_compiler.get(k, 0))
        for k in idiom_tasks
    }
    idiom_report = {
        "train_tasks_v2": idiom_tasks,
        "train_syntax_cpt": idiom_cpt,
        "train_compiler_raw": idiom_compiler,
        "combined": idiom_combined,
        "stale_rust_patterns": {
            "rust_lifetime": idiom_combined.get("rust_lifetime", 0),
            "rust_impl_trait": idiom_combined.get("rust_impl_trait", 0),
        },
    }
    print(f"[idioms] {json.dumps(idiom_report['combined'], sort_keys=True)}", flush=True)

    leak = c2.zero_leakage_audit_v2(
        data_dir=data_dir,
        train_tasks=final_tasks,
        train_syntax_chunks=selected_chunks,
        compiler_chunks=compiler_chunks,
        phase1_manifest_path=phase1_manifest_path,
        dev_hash_expected=phase1_manifest["split_hashes_sha256"]["dev"],
        test_hash_expected=phase1_manifest["split_hashes_sha256"]["test"],
    )
    _write_json(artifacts_dir / "phase15_leakage_audit.json", leak)
    print(
        f"[leak-audit] pass={leak['zero_leakage_pass']} "
        f"tasks_pkg={leak['train_tasks_package_overlap']['count']} "
        f"tasks_file={leak['train_tasks_file_overlap']['count']} "
        f"tasks_body={leak['train_tasks_body_hash_overlap']['count']} "
        f"tasks_prompt_leaks={leak['train_tasks_prompt_body_leak_failures']} "
        f"cpt_pkg={leak['train_syntax_package_overlap']['count']} "
        f"cpt_file={leak['train_syntax_file_overlap']['count']} "
        f"cpt_substr={leak['train_syntax_devtest_body_substring_hits']['count']}",
        flush=True,
    )
    if not leak["zero_leakage_pass"]:
        _write_json(
            manifest_path,
            {
                "schema": "onb.blood_split_manifest.v2",
                "status": "FAIL",
                "zero_leakage_audit": leak,
                "seconds": round(time.time() - started, 2),
            },
        )
        raise SystemExit("FAIL: Phase 1.5 zero-leakage audit failed (see manifest)")

    # ------------------------------------------------------------------
    # 4) manifest
    # ------------------------------------------------------------------
    phase1_train_summary = {
        "count": phase1_manifest["splits"]["train"]["count"],
        "mode_counts": phase1_manifest["splits"]["train"]["mode_counts"],
        "prompt_tokens": phase1_manifest["splits"]["train"]["prompt_tokens"],
        "target_body_tokens": phase1_manifest["splits"]["train"]["target_body_tokens"],
    }
    audit_summary_by_reason = dict(sorted(reason_counts.items()))
    manifest = {
        "schema": "onb.blood_split_manifest.v2",
        "status": "PASS",
        "phase": "EXP-010 Phase 1.5 CPU corpus expansion (train only)",
        "blood": phase1_manifest.get("blood"),
        "pinned": {
            "blood_commit_sha": phase1_manifest.get("blood", {}).get("commit_sha"),
            "blood_tag": phase1_manifest.get("blood", {}).get("tag"),
            "blood_version": phase1_manifest.get("blood", {}).get("blood_version"),
            "blood_bin_sha256": phase1_manifest.get("blood", {}).get("blood_bin_sha256"),
        },
        "cpu_only": {
            "modal_spend_usd": 0.0,
            "kaggle_gpu_training_launched": False,
            "kaggle_modal_jobs_launched": 0,
        },
        "phase1_reference": {
            "manifest": "experiments/blood_swarm/artifacts/split_manifest.json",
            "dev_sha256": phase1_manifest["split_hashes_sha256"]["dev"],
            "test_sha256": phase1_manifest["split_hashes_sha256"]["test"],
            "train_summary": phase1_train_summary,
        },
        "step1_diagnosis": step1,
        "package_audit_v2": {
            "method": "minimal dependency-closure workspace sandbox preserving repo-relative paths; blood check --json",
            "candidates": len(prefixes),
            "check_ok": len(ok_prefixes),
            "reason_counts": audit_summary_by_reason,
            "excluded_devtest_packages": list(excluded),
            "per_package_cache": "experiments/blood_swarm/artifacts/phase15_package_audit.json",
            "ok_prefixes": ok_prefixes,
        },
        "extraction_rules_v2": {
            "target": (
                f"top-level Blood fn body ({c2.V2_MIN_TARGET_LINES}..{c2.V2_MAX_TARGET_LINES} lines, "
                f"body tokens <= {c2.V2_BODY_TOKEN_CAP})"
            ),
            "prompt_token_cap": c2.V2_PROMPT_TOKEN_CAP,
            "body_token_cap": c2.V2_BODY_TOKEN_CAP,
            "total_prompt_plus_body_token_cap": c2.V2_TOTAL_TOKEN_CAP,
            "min_target_lines": c2.V2_MIN_TARGET_LINES,
            "max_target_lines": c2.V2_MAX_TARGET_LINES,
            "parser": "bounded v2 top-level parser (const/type cannot swallow following fn body)",
            "prompt_strips": "target function body completely; sibling fn bodies elided; zero-body-leak check",
            "dedupe": "whitespace-normalized gold body SHA256",
            "devtest_body_hash_forbidden": True,
            "excluded_before_extraction": list(excluded),
            "compiler_tasks": "excluded",
        },
        "train_tasks_v2": task_summary,
        "train_syntax_cpt": cpt_summary,
        "train_compiler_raw": compiler_summary,
        "idiom_coverage": idiom_report,
        "zero_leakage_audit": leak,
        "pytest_note": "run PYTHONPATH=src pytest -q after build",
        "test_verification_cache": "experiments/blood_swarm/artifacts/phase15_test_verification.json",
        "timing": {
            "build_seconds": round(time.time() - started, 2),
        },
    }
    _write_json(manifest_path, manifest)
    print(f"[done] wrote {manifest_path}", flush=True)
    print(json.dumps(
        {
            "status": manifest["status"],
            "train_tasks_v2": {
                "count": task_summary["count"],
                "mode_counts": task_summary["mode_counts"],
                "verified": task_summary["verified"],
                "total_tokens": task_summary["total_tokens"]["total"],
            },
            "train_syntax_cpt": {
                "chunks": cpt_summary["count"],
                "tokens": cpt_summary["total_tokens"],
                "by_dir": cpt_summary["by_source_dir"],
            },
            "zero_leakage_pass": leak["zero_leakage_pass"],
            "seconds": manifest["timing"]["build_seconds"],
        },
        indent=2,
        sort_keys=True,
    ), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
