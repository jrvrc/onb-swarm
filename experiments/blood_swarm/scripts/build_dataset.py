#!/usr/bin/env python
"""EXP-010 CPU-only Blood dataset audit, gold verification and split builder.

Pins one Blood repository commit from ``--blood-repo``, audits packages with
``--blood-bin``, extracts zero-teacher function-body completion tasks, verifies
gold targets in an isolated temp sandbox via :class:`BloodOracle`, then writes
package-disjoint train/dev/test JSONL splits plus a compact manifest/report.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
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

from onb_swarm.blood_oracle import (  # noqa: E402
    RANK_VERIFIED,
    STATUS_VERIFIED,
    BloodOracle,
    _resolve_blood_binary,
)
from experiments.blood_swarm.dataset import (  # noqa: E402
    DATASET_SCHEMA,
    DEFAULT_BODY_TOKEN_CAP,
    DEFAULT_PROMPT_TOKEN_CAP,
    DEFAULT_SPLIT_SEED,
    MAX_PACKAGE_LINES,
    assemble_candidate_source,
    build_package_disjoint_splits,
    build_task_candidates,
    dedupe_candidates,
    discover_packages,
    inventory_corpus,
    package_sandbox_files,
    sha256_file,
    sha256_text,
    split_overlap_report,
    summarize_tasks,
    write_splits,
)


def _git(repo: Path, *args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), *args], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return ""


def _audit_package(
    pkg: Mapping[str, Any], blood_bin: str, timeout_s: float = 40.0
) -> Dict[str, Any]:
    # Build sandbox directly from package files.
    pkg_dir: Path = pkg["dir"]
    nested_roots = [p.parent for p in pkg_dir.rglob("package.blood") if p.parent != pkg_dir]
    tmp_parent = Path(os.environ.get("BLOOD_ORACLE_TMPDIR") or (Path.home() / ".cache/exp010_blood/tmp"))
    tmp_parent.mkdir(parents=True, exist_ok=True)
    wd = Path(tempfile.mkdtemp(prefix="pkg_audit_", dir=tmp_parent))
    try:
        for f in sorted(pkg_dir.rglob("*.blood")):
            if any(nr == f.parent or nr in f.parents for nr in nested_roots):
                continue
            rel = f.relative_to(pkg_dir)
            dest = wd / "work" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(f.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
        home = wd / "home"
        cache = home / ".cache"
        tmp = wd / "tmp"
        db = wd / "db"
        for d in (home, cache, tmp):
            d.mkdir(parents=True, exist_ok=True)
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(home),
            "TMPDIR": str(tmp),
            "XDG_CACHE_HOME": str(cache),
            "BLOOD_DB": str(db),
            "BLOOD_NO_VERDICT_CACHE": "1",
            "LC_ALL": "C.UTF-8",
            "LANG": "C.UTF-8",
        }
        proc = subprocess.run(
            [blood_bin, "check", "--json", "--db", str(db), "--no-color"],
            cwd=str(wd / "work"),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        try:
            payload = json.loads(proc.stdout or "{}")
        except ValueError:
            return {"ok": False, "reason": "check_json_parse", "returncode": proc.returncode}
        if not payload.get("ok"):
            diags = [str(x) for x in (payload.get("diagnostics") or [])]
            code = "unknown"
            if diags:
                m = re.search(r"rejected\s+([A-Za-z0-9_.-]+)", diags[0])
                if m:
                    code = m.group(1)
            return {
                "ok": False,
                "reason": "check_fail",
                "code": code,
                "first_diag": (diags[0][:300] if diags else ""),
            }
        # List test names (fast, no execution).
        try:
            lproc = subprocess.run(
                [blood_bin, "test", "--list", "--json", "--db", str(db), "--no-color"],
                cwd=str(wd / "work"),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            lpayload = json.loads(lproc.stdout or "{}")
            names = [str(c.get("name")) for c in (lpayload.get("choices") or [])]
        except Exception:
            names = []
        return {"ok": True, "reason": "ok", "tests": len(names), "test_names": names}
    except subprocess.TimeoutExpired:
        return {"ok": False, "reason": "timeout"}
    except Exception as exc:
        return {"ok": False, "reason": "exception", "error": repr(exc)}
    finally:
        shutil.rmtree(wd, ignore_errors=True)


def _verify_gold_task(
    task: Mapping[str, Any],
    package_files: Mapping[str, str],
    blood_bin: str,
    timeout_s: float,
) -> Tuple[str, Dict[str, Any]]:
    files = dict(package_files)
    target_file = str(task["file"])
    source = files[target_file]
    files[target_file] = assemble_candidate_source(
        source,
        int(task["target_inner_start"]),
        int(task["target_inner_end"]),
        str(task["gold_body"]),
    )
    state: Dict[str, Any] = {
        "files": files,
        "mode": str(task["mode"]),
        "timeout_s": timeout_s,
    }
    if task.get("test_names"):
        state["tests"] = list(task["test_names"])
    oracle = BloodOracle(blood_bin=blood_bin, timeout_s=timeout_s)
    verdict = oracle.check(state)
    out = {
        "status": verdict.status,
        "rank": verdict.rank,
        "blame_ids": list(verdict.blame_ids),
        "feedback_stage": verdict.feedback.get("stage"),
        "ok": bool(verdict.status == STATUS_VERIFIED and verdict.rank == RANK_VERIFIED),
    }
    if not out["ok"]:
        out["diagnostics"] = verdict.feedback.get("diagnostics")
        out["failures"] = verdict.feedback.get("failures")
        out["findings"] = verdict.feedback.get("findings")
    return str(task["task_id"]), out


def _pinned_asset_summary(repo: Path, tokenizer: Any) -> Dict[str, Any]:
    assets = {
        "skill_md": repo / "skills/blood/SKILL.md",
        "llms_txt": repo / "site/llms.txt",
        "tree_sitter_grammar": repo / "editors/tree-sitter/grammar.js",
    }
    out: Dict[str, Any] = {}
    for key, path in assets.items():
        item: Dict[str, Any] = {"path": str(path), "exists": path.is_file()}
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            item.update(
                {
                    "size_bytes": path.stat().st_size,
                    "lines": text.count("\n") + 1,
                    "sha256": sha256_file(path),
                }
            )
            if key in ("skill_md", "llms_txt"):
                item["qwen_tokens"] = len(
                    tokenizer(text, add_special_tokens=False)["input_ids"]
                )
        out[key] = item
    return out


def run_build(args: argparse.Namespace) -> Dict[str, Any]:
    from transformers import AutoTokenizer

    started = time.time()
    repo = Path(args.blood_repo).resolve()
    out_dir = Path(args.out_dir).resolve()
    report_path = Path(args.report_path).resolve()
    manifest_path = Path(args.manifest_path).resolve()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    blood_bin = _resolve_blood_binary(args.blood_bin)
    if not blood_bin:
        raise RuntimeError("pinned blood binary not found; pass --blood-bin or BLOOD_BIN")

    inventory = inventory_corpus(repo)
    packages = discover_packages(repo)
    eligible: List[Dict[str, Any]] = []
    package_skip_counts: Counter = Counter()
    for pkg in packages:
        prefix = str(pkg["prefix"])
        if prefix == "std" or prefix.startswith("std/"):
            package_skip_counts["std_or_compiler"] += 1
            continue
        if prefix == "compiler" or prefix.startswith("compiler/"):
            package_skip_counts["std_or_compiler"] += 1
            continue
        if int(pkg["lines"]) > MAX_PACKAGE_LINES:
            package_skip_counts[f"package_over_{MAX_PACKAGE_LINES}_lines"] += 1
            continue
        eligible.append(pkg)

    print(
        f"[audit] files={inventory['blood_files']} lines={inventory['total_lines']} "
        f"packages={len(packages)} eligible={len(eligible)}",
        flush=True,
    )
    package_audit: Dict[str, Any] = {}
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {
            ex.submit(_audit_package, pkg, blood_bin): str(pkg["prefix"])
            for pkg in eligible
        }
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            prefix = futures[fut]
            package_audit[prefix] = fut.result()
            if i % 20 == 0 or i == len(futures):
                print(f"[audit] packages {i}/{len(futures)} {time.time()-t0:.1f}s", flush=True)
    ok_packages = [
        pkg for pkg in eligible if package_audit.get(str(pkg["prefix"]), {}).get("ok")
    ]
    package_fail_counts = Counter()
    for res in package_audit.values():
        if not res.get("ok"):
            package_fail_counts[str(res.get("code") or res.get("reason"))] += 1
    print(
        f"[audit] ok_packages={len(ok_packages)} fail={sum(package_fail_counts.values())}",
        flush=True,
    )

    t0 = time.time()
    candidates, extract_stats = build_task_candidates(
        repo,
        ok_packages,
        tokenizer=tokenizer,
        prompt_token_cap=args.prompt_token_cap,
        body_token_cap=args.body_token_cap,
    )
    print(
        f"[extract] candidates={len(candidates)} drops={extract_stats['drop_counts']} "
        f"({time.time()-t0:.1f}s)",
        flush=True,
    )
    deduped, duplicate_dropped = dedupe_candidates(candidates)
    print(f"[extract] dedup dropped={duplicate_dropped} kept={len(deduped)}", flush=True)

    package_files_map = {str(p["prefix"]): package_sandbox_files(p, repo) for p in ok_packages}
    # Verify every candidate's gold target in an isolated sandbox.
    t0 = time.time()
    verification: Dict[str, Dict[str, Any]] = {}
    gold_drops = Counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [
            ex.submit(
                _verify_gold_task,
                task,
                package_files_map[str(task["package"])],
                blood_bin,
                args.verify_timeout,
            )
            for task in deduped
        ]
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            task_id, res = fut.result()
            verification[task_id] = res
            if not res["ok"]:
                stage = str(res.get("feedback_stage") or res.get("status"))
                gold_drops[f"{res.get('status')}:{stage}"] += 1
            if i % 50 == 0 or i == len(futures):
                print(f"[verify] {i}/{len(futures)} {time.time()-t0:.1f}s", flush=True)
    verified = [t for t in deduped if verification.get(t["task_id"], {}).get("ok")]
    print(
        f"[verify] verified={len(verified)} dropped={sum(gold_drops.values())} "
        f"reasons={dict(gold_drops)}",
        flush=True,
    )

    splits = build_package_disjoint_splits(
        verified,
        seed=args.seed,
        dev_min=args.dev_min,
        dev_max=args.dev_max,
        test_min=args.test_min,
        test_max=args.test_max,
        dev_min_test_mode=args.dev_min_test_mode,
        test_min_test_mode=args.test_min_test_mode,
        train_min_test_mode=args.train_min_test_mode,
    )
    # Annotate verification metadata on rows.
    for split, rows in splits.items():
        for row in rows:
            row["split"] = split
            row["gold_verified"] = True
            row["gold_status"] = verification[row["task_id"]]["status"]
            row["gold_rank"] = verification[row["task_id"]]["rank"]
            # Keep prompts/targets in split files; drop bulky verification internals.
            row.pop("source_file", None)
    overlap = split_overlap_report(splits)
    if not overlap.get("zero_overlap"):
        raise RuntimeError(f"split leakage detected: {json.dumps(overlap, indent=2)}")
    # Explicit zero-leak check: normalized gold body must not appear in its prompt.
    leak_failures = 0
    for rows in splits.values():
        for row in rows:
            norm = re.sub(r"\s+", " ", str(row["gold_body"]).strip())
            if len(norm) >= 16 and norm in re.sub(r"\s+", " ", row["prompt"]):
                leak_failures += 1
    if leak_failures:
        raise RuntimeError(f"prompt body leakage in {leak_failures} tasks")

    written = write_splits(splits, out_dir)
    split_hashes = {s: sha256_file(p) for s, p in written.items()}
    summary = {s: summarize_tasks(rows) for s, rows in splits.items()}
    package_lists = {
        s: sorted({str(t["package"]) for t in rows}) for s, rows in splits.items()
    }

    blood_version = ""
    if blood_bin:
        try:
            blood_version = subprocess.check_output(
                [blood_bin, "--version"], text=True, timeout=10
            ).strip()
        except Exception:
            pass
    assets = _pinned_asset_summary(repo, tokenizer)
    manifest = {
        "schema": "onb.blood_split_manifest.v1",
        "dataset_schema": DATASET_SCHEMA,
        "blood": {
            "repo_url": "https://github.com/anomalyco/blood",
            "tag": _git(repo, "describe", "--tags", "--exact-match") or args.tag,
            "commit_sha": _git(repo, "rev-parse", "HEAD"),
            "commit_date": _git(repo, "log", "-1", "--format=%ci"),
            "license": "MIT",
            "license_sha256": sha256_file(repo / "LICENSE")
            if (repo / "LICENSE").is_file()
            else "",
            "local_repo": str(repo),
            "blood_bin": blood_bin,
            "blood_bin_sha256": sha256_file(Path(blood_bin)),
            "blood_version": blood_version,
            "test_engine": "vm (no Clang required)",
        },
        "tokenizer": {
            "name": args.tokenizer,
            "skill_md_tokens": assets["skill_md"].get("qwen_tokens"),
            "llms_txt_tokens": assets["llms_txt"].get("qwen_tokens"),
        },
        "extraction_rules": {
            "target": "top-level Blood fn body (15..150 lines, body tokens <= cap)",
            "prompt_contains": [
                "instruction",
                "target file namespace, doc comments, types/consts, function signatures (other bodies elided)",
                "referenced sibling package declarations",
                "selected tests (compile+test tasks) or compile-only note",
            ],
            "prompt_strips": "target function body completely; zero-body-leak check",
            "prompt_token_cap": int(args.prompt_token_cap),
            "body_token_cap": int(args.body_token_cap),
            "min_target_lines": 15,
            "max_target_lines": 150,
            "max_package_lines": MAX_PACKAGE_LINES,
            "seed": int(args.seed),
            "split_unit": "package prefix (directory containing package.blood)",
        },
        "assets": assets,
        "inventory": inventory,
        "packages": {
            "total_discovered": len(packages),
            "eligible_non_std_compiler_le_8000_lines": len(eligible),
            "skipped_before_audit": dict(package_skip_counts),
            "audited_ok": len(ok_packages),
            "audited_fail_reasons": dict(package_fail_counts),
            "audit_ok_prefixes": sorted(str(p["prefix"]) for p in ok_packages),
        },
        "extraction_drops": extract_stats["drop_counts"],
        "duplicate_body_dropped": duplicate_dropped,
        "gold_verification": {
            "candidates_checked": len(deduped),
            "verified": len(verified),
            "dropped_reasons": dict(gold_drops),
            "all_verified_tasks_rank": 1.0,
        },
        "splits": summary,
        "split_packages": package_lists,
        "split_hashes_sha256": split_hashes,
        "disjointness": overlap,
        "prompt_body_leak_failures": leak_failures,
        "seconds": round(time.time() - started, 2),
    }
    report = {
        "schema": "onb.blood_dataset_audit.v1",
        "blood": manifest["blood"],
        "assets": assets,
        "inventory": inventory,
        "packages": manifest["packages"],
        "extraction_drops": manifest["extraction_drops"],
        "duplicate_body_dropped": duplicate_dropped,
        "gold_verification": manifest["gold_verification"],
        "splits": summary,
        "disjointness": overlap,
        "prompt_body_leak_failures": leak_failures,
    }
    for path, payload in ((manifest_path, manifest), (report_path, report)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["splits"], indent=2), flush=True)
    print(f"[done] splits written to {out_dir}", flush=True)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blood-repo", default="/home/vm/.cache/exp010_blood/blood")
    parser.add_argument("--blood-bin", default=None)
    parser.add_argument("--tag", default="v0.0.25")
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "experiments/blood_swarm/data"),
    )
    parser.add_argument(
        "--report-path",
        default=str(REPO_ROOT / "experiments/blood_swarm/artifacts/dataset_audit.json"),
    )
    parser.add_argument(
        "--manifest-path",
        default=str(REPO_ROOT / "experiments/blood_swarm/artifacts/split_manifest.json"),
    )
    parser.add_argument("--tokenizer", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--prompt-token-cap", type=int, default=DEFAULT_PROMPT_TOKEN_CAP)
    parser.add_argument("--body-token-cap", type=int, default=DEFAULT_BODY_TOKEN_CAP)
    parser.add_argument("--dev-min", type=int, default=40)
    parser.add_argument("--dev-max", type=int, default=60)
    parser.add_argument("--test-min", type=int, default=100)
    parser.add_argument("--test-max", type=int, default=200)
    parser.add_argument("--dev-min-test-mode", type=int, default=3)
    parser.add_argument("--test-min-test-mode", type=int, default=8)
    parser.add_argument("--train-min-test-mode", type=int, default=2)
    parser.add_argument("--verify-timeout", type=float, default=30.0)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    run_build(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
