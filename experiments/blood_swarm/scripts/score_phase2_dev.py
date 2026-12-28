#!/usr/bin/env python3
"""Score raw EXP-010 Phase 2 ``dev_preds.jsonl`` for both arms with BloodOracle.

The Phase 2 trainer writes greedy predictions to ``dev_preds.jsonl`` on Kaggle.
This companion script runs locally on CPU (no GPU/Modal), verifies every dev
gold body still scores 1.00 in the sandbox, scores each arm's generated body
with the same extraction + BloodOracle protocol as ``run_cpu_baseline.py``, and
writes paired per-task rank results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "src"
for p in (str(SRC), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from onb_swarm.blood_oracle import BloodOracle  # noqa: E402
from experiments.blood_swarm.dataset import (  # noqa: E402
    assemble_candidate_source,
    discover_packages,
    package_sandbox_files,
)
from experiments.blood_swarm.scripts.run_cpu_baseline import (  # noqa: E402
    _diagnostic_category,
    _root_error_category,
    extract_body,
    summarize_arm,
)

ARMS = ("arm_a_fork", "arm_b_full")


def score_arm(
    arm: str,
    preds_path: Path,
    *,
    task_by_id: Mapping[str, Mapping[str, Any]],
    packages: Mapping[str, Mapping[str, Any]],
    blood_repo: Path,
    oracle: BloodOracle,
) -> List[Dict[str, Any]]:
    pkg_files: Dict[str, Dict[str, str]] = {}

    def check(task: Mapping[str, Any], body: str):
        prefix = str(task["package"])
        if prefix not in pkg_files:
            pkg_files[prefix] = package_sandbox_files(packages[prefix], blood_repo)
        files = dict(pkg_files[prefix])
        src = files[str(task["file"])]
        files[str(task["file"])] = assemble_candidate_source(
            src,
            int(task["target_inner_start"]),
            int(task["target_inner_end"]),
            body,
        )
        state: Dict[str, Any] = {
            "files": files,
            "mode": str(task["mode"]),
            "timeout_s": 10.0,
        }
        if task.get("test_names"):
            state["tests"] = list(task["test_names"])
        return oracle.check(state)

    preds = [json.loads(l) for l in preds_path.read_text().splitlines() if l.strip()]
    results: List[Dict[str, Any]] = []
    for idx, pred in enumerate(preds, 1):
        task = task_by_id[str(pred["task_id"])]
        raw = str(pred.get("generated_text_clean") or pred.get("generated_text") or "")
        body = extract_body(raw, task)
        verdict = check(task, body)
        rec = {
            "arm": arm,
            "task_id": str(task["task_id"]),
            "package": task["package"],
            "mode": task["mode"],
            "target_name": task["target_name"],
            "rank": float(verdict.rank),
            "status": verdict.status,
            "blame_ids": list(verdict.blame_ids),
            "error_categories": _diagnostic_category(verdict),
            "generated_tokens": int(pred.get("generated_tokens") or 0),
            "wall_s": float(pred.get("wall_s") or 0.0),
            "generated_text": raw,
            "extracted_body": body,
            "feedback": verdict.feedback,
        }
        rec["root_cause"] = _root_error_category(rec)
        results.append(rec)
        if idx % 10 == 0:
            print(f"[score] {arm} {idx}/{len(preds)}", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--pred-dir",
        default="/home/vm/.cache/exp010_phase2_final/out",
        help="directory containing arm_a_fork/ and arm_b_full/ dev_preds.jsonl",
    )
    ap.add_argument("--dev-jsonl", required=True)
    ap.add_argument("--blood-repo", default="/home/vm/.cache/exp010_blood/blood")
    ap.add_argument("--blood-bin", default="/home/vm/.cache/exp010_blood/bin/blood")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-report", required=True)
    ap.add_argument("--skip-gold-check", action="store_true")
    args = ap.parse_args()

    pred_dir = Path(args.pred_dir)
    dev_path = Path(args.dev_jsonl)
    blood_repo = Path(args.blood_repo)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_report = Path(args.out_report)
    out_report.parent.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in dev_path.read_text().splitlines() if l.strip()]
    task_by_id = {str(r["task_id"]): r for r in rows}
    packages = {str(p["prefix"]): p for p in discover_packages(blood_repo)}
    oracle = BloodOracle(blood_bin=args.blood_bin, timeout_s=10.0)

    if not args.skip_gold_check:
        pkg_files: Dict[str, Dict[str, str]] = {}
        gold_bad = []
        for task in rows:
            prefix = str(task["package"])
            if prefix not in pkg_files:
                pkg_files[prefix] = package_sandbox_files(packages[prefix], blood_repo)
            files = dict(pkg_files[prefix])
            files[str(task["file"])] = assemble_candidate_source(
                files[str(task["file"])],
                int(task["target_inner_start"]),
                int(task["target_inner_end"]),
                str(task["gold_body"]),
            )
            state: Dict[str, Any] = {
                "files": files,
                "mode": str(task["mode"]),
                "timeout_s": 10.0,
            }
            if task.get("test_names"):
                state["tests"] = list(task["test_names"])
            verdict = oracle.check(state)
            if float(verdict.rank) != 1.0:
                gold_bad.append((task["task_id"], verdict.status, float(verdict.rank)))
        print(
            f"gold sanity: {len(rows) - len(gold_bad)}/{len(rows)} rank 1.0; "
            f"bad={gold_bad[:5]}",
            flush=True,
        )
        if gold_bad:
            raise SystemExit("gold sanity failed")

    reports: Dict[str, Any] = {}
    all_results: Dict[str, List[Dict[str, Any]]] = {}
    for arm in ARMS:
        results = score_arm(
            arm,
            pred_dir / arm / "dev_preds.jsonl",
            task_by_id=task_by_id,
            packages=packages,
            blood_repo=blood_repo,
            oracle=oracle,
        )
        all_results[arm] = results
        stats = summarize_arm(results)
        stats["task_ids"] = [r["task_id"] for r in results]
        stats["per_task"] = [
            {
                "task_id": r["task_id"],
                "package": r["package"],
                "mode": r["mode"],
                "target_name": r["target_name"],
                "rank": r["rank"],
                "status": r["status"],
                "blame_ids": r["blame_ids"][:6],
                "generated_tokens": r["generated_tokens"],
                "wall_s": r["wall_s"],
            }
            for r in results
        ]
        reports[arm] = stats
        (out_dir / f"{arm}_scored.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n"
        )

    a_by = {r["task_id"]: r for r in all_results["arm_a_fork"]}
    b_by = {r["task_id"]: r for r in all_results["arm_b_full"]}
    wins_a = wins_b = ties = 0
    diffs = []
    for tid in sorted(a_by):
        ra, rb = a_by[tid]["rank"], b_by[tid]["rank"]
        if ra > rb:
            wins_a += 1
        elif rb > ra:
            wins_b += 1
        else:
            ties += 1
        if ra != rb:
            diffs.append(
                {
                    "task_id": tid,
                    "mode": a_by[tid]["mode"],
                    "target_name": a_by[tid]["target_name"],
                    "arm_a": ra,
                    "arm_b": rb,
                    "a_status": a_by[tid]["status"],
                    "b_status": b_by[tid]["status"],
                }
            )
    report = {
        "schema": "onb.blood_phase2.dev_scoring.v1",
        "blood_repo_commit": "427981f4d5a53da52eaa1f70b75170bd23c2de46",
        "dev_sha256": "10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2",
        "n": len(rows),
        "arms": reports,
        "paired": {
            "arm_a_wins": wins_a,
            "arm_b_wins": wins_b,
            "ties": ties,
            "rank_differences": diffs,
        },
    }
    out_report.write_text(json.dumps(report, indent=2) + "\n")
    summary = {
        arm: {
            k: reports[arm][k]
            for k in (
                "n",
                "rank_distribution",
                "compile_count",
                "compile_rate",
                "full_pass_count",
                "full_pass_rate",
                "rank_by_mode",
                "root_cause_categories",
            )
        }
        for arm in reports
    }
    print(json.dumps({"arms": summary, "paired": report["paired"]}, indent=2))


if __name__ == "__main__":
    main()
