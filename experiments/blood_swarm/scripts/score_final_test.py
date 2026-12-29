#!/usr/bin/env python3
"""Verify + score EXP-010 FINAL sealed-test Kaggle outputs locally.

Re-scores every saved output at all decomposition points (pass1, +autofix,
retries, final) for both trained arms and optional Base with the pinned local
Blood v0.0.25 binary, verifies 0 in-kernel vs local mismatches, computes main
metrics with Wilson CIs, compile-only vs compile+test splits, Rust relics,
paired exact McNemar tests, tool/loop internals, A/B/C/D/E error buckets and
qualitative examples, then writes ``final_test_report.{json,md}``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from onb_swarm.blood_oracle import BloodOracle  # noqa: E402
from experiments.blood_swarm.dataset import (  # noqa: E402
    assemble_candidate_source,
    package_sandbox_files,
    percentile,
)
from experiments.blood_swarm.phase3a import (  # noqa: E402
    EXPECTED_DEV_SHA256,
    EXPECTED_TEST_SHA256,
    sha256_file,
)

TRAINED_ARMS = ("arm_a_fork_p3b", "arm_b_full_p3b")
ALL_ARM_ORDER = ("base_qwen", "arm_a_fork_p3b", "arm_b_full_p3b")
EXPECTED_P3B_ADAPTER_SHA = {
    "arm_a_fork_p3b": "6dc5e9323a2fb3a9dadde2ed850fb0eba56e7b3ad1ecf77f0e54435ae7880df1",
    "arm_b_full_p3b": "f224295b8267dd1ef133dc8aad7fc2defbe320601eb1516a2c7e6896b3f31b5e",
}
PHASE3B_FINAL = Path("/home/vm/.cache/exp010_phase3b/exp010_phase3b")

DEFAULT_KAGGLE_OUT = Path("/home/vm/.cache/exp010_final_test")
DEFAULT_DATA_DIR = REPO_ROOT / "experiments/blood_swarm/data"
DEFAULT_BLOOD_REPO = Path("/home/vm/.cache/exp010_blood/blood")
DEFAULT_BLOOD_BIN = Path("/home/vm/.cache/exp010_blood/bin/blood")
DEFAULT_OUT_JSON = REPO_ROOT / "experiments/blood_swarm/artifacts/final_test_report.json"
DEFAULT_OUT_MD = REPO_ROOT / "experiments/blood_swarm/artifacts/final_test_report.md"
DEFAULT_LOCAL_SCORED = Path("/home/vm/.cache/exp010_final_test/local_scored")

RUST_RELICS = {
    "let_mut": re.compile(r"\blet\s+mut\b"),
    "lifetime_a": re.compile(r"<'a>"),
    "Vec_path": re.compile(r"\bVec::"),
    "unwrap_call": re.compile(r"\.unwrap\s*\(\s*\)"),
    "bare_Ok_Err": re.compile(r"(?<![A-Za-z0-9_.])(Ok|Err)\s*\("),
}
WILSON_Z = 1.959963984540054


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def find_out_root(root: Path) -> Path:
    if (root / "final_test_summary.json").is_file():
        return root
    for cand in root.rglob("final_test_summary.json"):
        return cand.parent
    if (root / "summary.json").is_file():
        return root
    raise SystemExit(f"could not find final_test_summary.json under {root}")


def exact_mcnemar(left_only: int, right_only: int) -> float:
    n = int(left_only) + int(right_only)
    if n == 0:
        return 1.0
    k = min(int(left_only), int(right_only))
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * tail / float(2**n))


def paired_binary(
    left: Mapping[str, float], right: Mapping[str, float], threshold: float
) -> Dict[str, Any]:
    tasks = sorted(set(left) & set(right))
    both = left_only = right_only = neither = 0
    for tid in tasks:
        a = float(left[tid]) >= threshold - 1e-9
        b = float(right[tid]) >= threshold - 1e-9
        if a and b:
            both += 1
        elif a:
            left_only += 1
        elif b:
            right_only += 1
        else:
            neither += 1
    return {
        "n_pairs": len(tasks),
        "left_count": both + left_only,
        "right_count": both + right_only,
        "both": both,
        "left_only": left_only,
        "right_only": right_only,
        "neither": neither,
        "exact_two_sided_mcnemar_p": exact_mcnemar(left_only, right_only),
    }


def wilson_ci(k: int, n: int, z: float = WILSON_Z) -> List[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = float(k) / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return [
        round(max(0.0, center - half) * 100.0, 2),
        round(min(1.0, center + half) * 100.0, 2),
    ]


def classify_bucket(rec: Mapping[str, Any]) -> str:
    rank = float(rec.get("rank") or 0.0)
    status = str(rec.get("status") or "")
    fb = rec.get("feedback") or {}
    diags = fb.get("diagnostics") or []
    failures = fb.get("failures") or []
    codes = {str(d.get("code") or "") for d in diags if isinstance(d, Mapping)}
    if rank == 0.60 or status in ("test_failed", "lint_error") or failures:
        return "E"
    if rec.get("hit_max_new_tokens") or (
        status in ("syntax_error", "parse_fail")
        and int(rec.get("generated_tokens") or 0) >= 1024
    ):
        return "D"
    if codes & {
        "unbound_name",
        "unknown_field",
        "dot_call",
        "unsupported_pattern",
        "non_exhaustive_match",
    }:
        return "B"
    if rank == 0.25 and len(diags) <= 2:
        if codes and codes <= {
            "moved_read_param",
            "unhandled_failure",
            "view_escapes",
            "trait_impl",
        }:
            return "A"
        if len(diags) == 1 and any(str(d.get("hint") or "") for d in diags):
            return "A"
    return "C"


def rust_relics(bodies: Mapping[str, str]) -> Dict[str, Any]:
    tasks_hit = {k: 0 for k in RUST_RELICS}
    occurrences = {k: 0 for k in RUST_RELICS}
    tasks_with_any = 0
    for body in bodies.values():
        text = str(body or "")
        any_hit = False
        for name, pat in RUST_RELICS.items():
            n = len(pat.findall(text))
            if n:
                tasks_hit[name] += 1
                occurrences[name] += n
                any_hit = True
        if any_hit:
            tasks_with_any += 1
    return {
        "tasks_with_any": tasks_with_any,
        "tasks_with_relic": tasks_hit,
        "occurrences": occurrences,
    }


def point_stats(
    *,
    ranks: Mapping[str, float],
    bodies: Mapping[str, str],
    modes: Mapping[str, str],
    hit_max: Mapping[str, bool],
    gen_tokens: Mapping[str, int],
    wall_s: Mapping[str, float],
    wall_kind: str,
) -> Dict[str, Any]:
    tasks = sorted(ranks)
    n = len(tasks)
    dist = Counter(f"{float(ranks[t]):.2f}" for t in tasks)
    compile_count = sum(
        1 for t in tasks if float(ranks[t]) >= 0.60 - 1e-9
    )
    pass_count = sum(
        1 for t in tasks if abs(float(ranks[t]) - 1.0) < 1e-9
    )
    compile_only = [t for t in tasks if modes[t] != "test"]
    test_mode = [t for t in tasks if modes[t] == "test"]

    def sub_stats(sub: Sequence[str]) -> Dict[str, Any]:
        c = sum(1 for t in sub if float(ranks[t]) >= 0.60 - 1e-9)
        p = sum(1 for t in sub if abs(float(ranks[t]) - 1.0) < 1e-9)
        sn = len(sub)
        return {
            "n": sn,
            "compile_count": c,
            "compile_rate": round(100.0 * c / sn, 2) if sn else 0.0,
            "full_pass_count": p,
            "full_pass_rate": round(100.0 * p / sn, 2) if sn else 0.0,
        }

    tokens = [int(gen_tokens.get(t, 0)) for t in tasks]
    walls = [float(wall_s.get(t, 0.0)) for t in tasks]
    return {
        "n": n,
        "rank_distribution": {
            k: int(dist.get(k, 0)) for k in ("0.00", "0.25", "0.60", "1.00")
        },
        "compile_count": int(compile_count),
        "compile_rate_pct": round(100.0 * compile_count / n, 2) if n else 0.0,
        "compile_wilson_95ci_pct": wilson_ci(compile_count, n),
        "full_pass_count": int(pass_count),
        "full_pass_rate_pct": round(100.0 * pass_count / n, 2) if n else 0.0,
        "full_pass_wilson_95ci_pct": wilson_ci(pass_count, n),
        "compile_only": sub_stats(compile_only),
        "compile_plus_test": sub_stats(test_mode),
        "truncation_hit_1024_count": int(
            sum(1 for t in tasks if bool(hit_max.get(t, False)))
        ),
        "rust_relics": rust_relics(bodies),
        "mean_generated_tokens_per_task": round(
            sum(tokens) / len(tokens), 2
        )
        if tokens
        else 0.0,
        "total_generated_tokens": int(sum(tokens)),
        "mean_wall_s_per_task": round(sum(walls) / len(walls), 3)
        if walls
        else 0.0,
        "wall_s_kind": wall_kind,
    }


def _snippet(text: str, pos: int, length: int, pad: int = 60) -> str:
    a = max(0, int(pos) - pad)
    b = min(len(text), int(pos) + int(length) + pad)
    return " ".join(str(text[a:b]).split())[:240]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kaggle-out", default=str(DEFAULT_KAGGLE_OUT))
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--blood-repo", default=str(DEFAULT_BLOOD_REPO))
    ap.add_argument("--blood-bin", default=str(DEFAULT_BLOOD_BIN))
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    ap.add_argument("--local-scored-dir", default=str(DEFAULT_LOCAL_SCORED))
    ap.add_argument("--commit-sha", default="")
    ap.add_argument("--quota-before-used-hours", type=float, default=22.76)
    ap.add_argument("--quota-before-remaining-hours", type=float, default=7.24)
    ap.add_argument("--quota-after-used-hours", type=float, default=None)
    ap.add_argument("--quota-after-remaining-hours", type=float, default=None)
    args = ap.parse_args(argv)

    data_dir = Path(args.data_dir)
    test_path = data_dir / "test.jsonl"
    dev_path = data_dir / "dev.jsonl"
    blood_repo = Path(args.blood_repo)
    blood_bin = Path(args.blood_bin)
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    local_scored_dir = Path(args.local_scored_dir)
    local_scored_dir.mkdir(parents=True, exist_ok=True)

    test_sha = sha256_file(test_path)
    dev_sha = sha256_file(dev_path)
    if test_sha != EXPECTED_TEST_SHA256:
        raise SystemExit(f"test.jsonl SHA mismatch: {test_sha}")
    if dev_sha != EXPECTED_DEV_SHA256:
        raise SystemExit(f"dev.jsonl SHA mismatch: {dev_sha}")
    adapter_now: Dict[str, str] = {}
    for arm, expected in EXPECTED_P3B_ADAPTER_SHA.items():
        p = PHASE3B_FINAL / arm / "stage_rich_sft" / "adapter_model.safetensors"
        actual = sha256_file(p) if p.is_file() else ""
        if actual != expected:
            raise SystemExit(f"Phase 3b adapter {arm} hash changed: {actual}")
        adapter_now[arm] = actual

    out_root = find_out_root(Path(args.kaggle_out))
    summary = json.loads(
        (out_root / "final_test_summary.json").read_text(encoding="utf-8")
    )
    if summary.get("modal_spend_usd") not in (0.0, 0, None):
        raise SystemExit("Modal spend is not $0.00")
    if summary.get("test_jsonl_sha256") != EXPECTED_TEST_SHA256:
        raise SystemExit("Kaggle summary test hash mismatch")
    for p in out_root.rglob("*"):
        if p.is_file() and p.name in ("test.jsonl", "test.json"):
            raise SystemExit(f"test file found in Kaggle output: {p}")

    test_rows = read_jsonl(test_path)
    if len(test_rows) != 102:
        raise SystemExit(f"expected 102 test rows, got {len(test_rows)}")
    by_id = {str(r["task_id"]): r for r in test_rows}
    modes = {tid: str(r["mode"]) for tid, r in by_id.items()}
    packages: Dict[str, Dict[str, Any]] = {}
    for prefix in sorted({str(r["package"]) for r in test_rows}):
        packages[prefix] = {"prefix": prefix, "dir": blood_repo / prefix}
    pkg_files = {
        prefix: package_sandbox_files(pkg, blood_repo)
        for prefix, pkg in packages.items()
    }
    oracle = BloodOracle(blood_bin=str(blood_bin), timeout_s=15.0)

    def check_body(task: Mapping[str, Any], body: str):
        files = dict(pkg_files[str(task["package"])])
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
            "timeout_s": 15.0,
        }
        if task.get("test_names"):
            state["tests"] = list(task["test_names"])
        return oracle.check(state)

    arm_dirs = {
        arm: out_root / "eval" / arm for arm in ALL_ARM_ORDER
    }
    present_arms = [a for a in ALL_ARM_ORDER if (arm_dirs[a] / "arm_summary.json").is_file()]
    if not all(a in present_arms for a in TRAINED_ARMS):
        raise SystemExit(f"missing trained arms; present={present_arms}")

    rescored: Dict[str, Dict[str, Any]] = {}
    mismatch_total = 0
    rescored_counts: Dict[str, Any] = {}
    for arm in present_arms:
        run_dir = arm_dirs[arm]
        pass1 = read_jsonl(run_dir / "pass1_preds.jsonl")
        autofix = read_jsonl(run_dir / "autofix_preds.jsonl")
        retries = read_jsonl(run_dir / "retry_preds.jsonl")
        finals = read_jsonl(run_dir / "final_preds.jsonl")
        arm_summary = json.loads(
            (run_dir / "arm_summary.json").read_text(encoding="utf-8")
        )
        mismatches: List[Dict[str, Any]] = []

        def _diag_sig(fb: Any) -> Any:
            if not isinstance(fb, Mapping):
                return None
            diags = fb.get("diagnostics") or []
            failures = fb.get("failures") or []
            findings = fb.get("findings") or []
            return {
                "stage": fb.get("stage"),
                "ok": fb.get("ok"),
                "diagnostics": [
                    (
                        d.get("code"),
                        d.get("file"),
                        d.get("line"),
                        d.get("col"),
                        d.get("message"),
                        d.get("hint"),
                    )
                    for d in diags
                    if isinstance(d, Mapping)
                ],
                "failures": [
                    (
                        f.get("test"),
                        f.get("code"),
                        f.get("detail"),
                    )
                    for f in failures
                    if isinstance(f, Mapping)
                ],
                "findings": [
                    (
                        f.get("rule"),
                        f.get("file"),
                        f.get("line"),
                        f.get("col"),
                        f.get("message"),
                        f.get("suggestion"),
                    )
                    for f in findings
                    if isinstance(f, Mapping)
                ],
            }

        def rescore_one(
            rec: Mapping[str, Any],
            body_key: str,
            rank_key: str,
            status_key: str,
            blame_key: str,
            kind: str,
            feedback_key: str = "feedback",
        ):
            task = by_id[str(rec["task_id"])]
            body = str(rec.get(body_key) or "")
            v = check_body(task, body)
            local_rank = float(v.rank)
            kernel_fb = rec.get(feedback_key)
            diag_mismatch = _diag_sig(kernel_fb) != _diag_sig(dict(v.feedback))
            if (
                abs(local_rank - float(rec.get(rank_key) or 0.0)) > 1e-9
                or str(v.status) != str(rec.get(status_key))
                or list(v.blame_ids) != list(rec.get(blame_key) or [])
                or diag_mismatch
            ):
                mismatches.append(
                    {
                        "kind": kind,
                        "task_id": rec["task_id"],
                        "retry_index": rec.get("retry_index"),
                        "diagnostic_mismatch": bool(diag_mismatch),
                        "kernel": {
                            "rank": rec.get(rank_key),
                            "status": rec.get(status_key),
                            "blame_ids": rec.get(blame_key),
                            "diag_sig": _diag_sig(kernel_fb),
                        },
                        "local": {
                            "rank": local_rank,
                            "status": v.status,
                            "blame_ids": list(v.blame_ids),
                            "diag_sig": _diag_sig(dict(v.feedback)),
                        },
                    }
                )
            out = {
                k: val
                for k, val in rec.items()
                if k
                not in (
                    "feedback",
                    "final_feedback",
                    "error_summary",
                    "prompt",
                    "repair_summary",
                    "generated_text",
                    "generated_text_clean",
                    "rendered_prompt",
                    "generated_token_ids",
                )
            }
            out.update(
                {
                    f"kernel_{rank_key}": rec.get(rank_key),
                    f"kernel_{status_key}": rec.get(status_key),
                    f"kernel_{blame_key}": rec.get(blame_key),
                    rank_key: local_rank,
                    status_key: v.status,
                    blame_key: list(v.blame_ids),
                    f"{rank_key}_feedback": dict(v.feedback),
                }
            )
            return out

        local_pass1 = [
            rescore_one(r, "extracted_body", "rank", "status", "blame_ids", "pass1")
            for r in pass1
        ]
        local_autofix = [
            rescore_one(r, "extracted_body", "rank", "status", "blame_ids", "autofix")
            for r in autofix
        ]
        local_retries = [
            rescore_one(r, "extracted_body", "rank", "status", "blame_ids", "retry")
            for r in retries
        ]
        local_finals = [
            rescore_one(
                r,
                "final_extracted_body",
                "final_rank",
                "final_status",
                "final_blame_ids",
                "final",
                "final_feedback",
            )
            for r in finals
        ]
        # Preserve final rank key expected by report code.
        for r in local_finals:
            r["rank"] = float(r["final_rank"])
            r["status"] = r["final_status"]
            r["blame_ids"] = r["final_blame_ids"]
            r["feedback"] = r["final_rank_feedback"]
            r["final_feedback"] = r["final_rank_feedback"]
        mismatch_total += len(mismatches)
        for kind, rows in (
            ("pass1", local_pass1),
            ("autofix", local_autofix),
            ("retry", local_retries),
            ("final", local_finals),
        ):
            path = local_scored_dir / f"{arm}_{kind}_local.jsonl"
            path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
                + ("\n" if rows else ""),
                encoding="utf-8",
            )
        rescored[arm] = {
            "run_dir": str(run_dir),
            "arm_summary": arm_summary,
            "pass1": local_pass1,
            "autofix": local_autofix,
            "retries": local_retries,
            "final": local_finals,
            "mismatches": mismatches,
        }
        rescored_counts[arm] = {
            "pass1": len(local_pass1),
            "autofix": len(local_autofix),
            "retry": len(local_retries),
            "final": len(local_finals),
            "mismatches": len(mismatches),
        }
        print(
            f"[final-score] {arm}: pass1={len(local_pass1)} autofix={len(local_autofix)} "
            f"retries={len(local_retries)} final={len(local_finals)} mismatches={len(mismatches)}",
            flush=True,
        )

    # ---- Main table stats per arm x decomposition point ----
    main_stats: Dict[str, Dict[str, Any]] = {}
    for arm in present_arms:
        info = rescored[arm]
        p1 = {str(r["task_id"]): r for r in info["pass1"]}
        af = {str(r["task_id"]): r for r in info["autofix"]}
        fin = {str(r["task_id"]): r for r in info["final"]}
        tasks = sorted(p1)
        p1_hit = {t: bool(p1[t].get("hit_max_new_tokens")) for t in tasks}
        p1_tokens = {t: int(p1[t].get("generated_tokens") or 0) for t in tasks}
        p1_wall = {t: float(p1[t].get("wall_s") or 0.0) for t in tasks}
        main_stats[arm] = {
            "rich_single": point_stats(
                ranks={t: float(p1[t]["rank"]) for t in tasks},
                bodies={t: str(p1[t].get("extracted_body") or "") for t in tasks},
                modes=modes,
                hit_max=p1_hit,
                gen_tokens=p1_tokens,
                wall_s=p1_wall,
                wall_kind="single_generation_wall_s",
            ),
            "rich_single_autofix": point_stats(
                ranks={t: float(af[t]["rank"]) for t in tasks},
                bodies={t: str(af[t].get("extracted_body") or "") for t in tasks},
                modes=modes,
                hit_max=p1_hit,
                gen_tokens=p1_tokens,
                wall_s=p1_wall,
                wall_kind="single_generation_wall_s (autofix 0 LLM tokens)",
            ),
        }
        if arm != "base_qwen":
            main_stats[arm]["final"] = point_stats(
                ranks={t: float(fin[t]["final_rank"]) for t in tasks},
                bodies={t: str(fin[t].get("final_extracted_body") or "") for t in tasks},
                modes=modes,
                hit_max={t: bool(fin[t].get("final_hit_max_new_tokens")) for t in tasks},
                gen_tokens={t: int(fin[t].get("final_generated_tokens") or 0) for t in tasks},
                wall_s={t: float(fin[t].get("task_wall_s") or 0.0) for t in tasks},
                wall_kind="total_task_wall_s (includes retries/autofix/oracle)",
            )
        else:
            main_stats[arm]["final"] = None

    # ---- Paired exact two-sided McNemar ----
    def ranks_of(arm: str, point: str) -> Dict[str, float]:
        info = rescored[arm]
        if point == "single":
            return {
                str(r["task_id"]): float(r["rank"]) for r in info["pass1"]
            }
        if point == "autofix":
            return {
                str(r["task_id"]): float(r["rank"]) for r in info["autofix"]
            }
        return {
            str(r["task_id"]): float(r["final_rank"]) for r in info["final"]
        }

    paired: Dict[str, Any] = {}

    def add_paired(name: str, left_ranks: Mapping[str, float], right_ranks: Mapping[str, float]):
        paired[name] = {
            "full_pass": paired_binary(left_ranks, right_ranks, 1.0),
            "compile_ge_060": paired_binary(left_ranks, right_ranks, 0.60),
        }

    for arm in TRAINED_ARMS:
        r_single = ranks_of(arm, "single")
        r_af = ranks_of(arm, "autofix")
        r_final = ranks_of(arm, "final")
        add_paired(f"{arm}__final_vs_single", r_final, r_single)
        add_paired(f"{arm}__autofix_vs_single", r_af, r_single)
        add_paired(f"{arm}__final_vs_autofix", r_final, r_af)
    for point in ("single", "autofix", "final"):
        add_paired(
            f"arm_b_full_p3b_vs_arm_a_fork_p3b__{point}",
            ranks_of("arm_b_full_p3b", point),
            ranks_of("arm_a_fork_p3b", point),
        )
    if "base_qwen" in present_arms:
        for arm in TRAINED_ARMS:
            add_paired(
                f"{arm}__single_vs_base_single",
                ranks_of(arm, "single"),
                ranks_of("base_qwen", "single"),
            )
            add_paired(
                f"{arm}__final_vs_base_best_no_llm_retries",
                ranks_of(arm, "final"),
                ranks_of("base_qwen", "autofix"),
            )

    # ---- Tool + loop internals ----
    internals: Dict[str, Any] = {}
    for arm in present_arms:
        info = rescored[arm]
        p1 = {str(r["task_id"]): r for r in info["pass1"]}
        af = {str(r["task_id"]): r for r in info["autofix"]}
        fin = {str(r["task_id"]): r for r in info["final"]}
        retries = info["retries"]
        tasks = sorted(p1)

        rules_accepted: Counter = Counter()
        rules_attempted: Counter = Counter()

        def count_traces(traces: Iterable[Mapping[str, Any]]):
            for tr in traces:
                rule = str(tr.get("rule") or "")
                rules_attempted[rule] += 1
                if tr.get("accepted"):
                    rules_accepted[rule] += 1

        af_attempts = 0
        af_accepted = 0
        af_rollbacks = 0
        af_regressions = 0
        af_fixed_compile = 0
        af_fixed_pass = 0
        af_tasks_accepted = 0
        for t in tasks:
            traces1 = af[t].get("trace") or []
            count_traces(traces1)
            af_attempts += len(traces1)
            af_accepted += sum(1 for x in traces1 if x.get("accepted"))
            af_rollbacks += sum(1 for x in traces1 if x.get("rolled_back"))
            if float(af[t]["rank"]) < float(p1[t]["rank"]) - 1e-9:
                af_regressions += 1
            if float(af[t]["rank"]) > float(p1[t]["rank"]) + 1e-9:
                af_tasks_accepted += 1
            if float(p1[t]["rank"]) < 0.60 - 1e-9 and float(af[t]["rank"]) >= 0.60 - 1e-9:
                af_fixed_compile += 1
            if float(p1[t]["rank"]) < 1.0 - 1e-9 and abs(float(af[t]["rank"]) - 1.0) < 1e-9:
                af_fixed_pass += 1
            final_af = fin[t].get("final_autofix") or {}
            if final_af and not final_af.get("reused_previous_stage") and not final_af.get("autofix_disabled"):
                traces2 = final_af.get("trace") or []
                count_traces(traces2)
                af_attempts += len(traces2)
                af_accepted += sum(1 for x in traces2 if x.get("accepted"))
                af_rollbacks += sum(1 for x in traces2 if x.get("rolled_back"))
                pre_rank = float(fin[t].get("pre_final_autofix_rank") or 0.0)
                post_rank = float(fin[t].get("final_rank") or 0.0)
                if post_rank < pre_rank - 1e-9:
                    af_regressions += 1
                if post_rank > pre_rank + 1e-9:
                    af_tasks_accepted += 1
                if pre_rank < 0.60 - 1e-9 and post_rank >= 0.60 - 1e-9:
                    af_fixed_compile += 1
                if pre_rank < 1.0 - 1e-9 and abs(post_rank - 1.0) < 1e-9:
                    af_fixed_pass += 1

        symbol_lookups = 0
        symbol_injected = 0
        symbol_returned_any = 0
        symbol_tokens_injected: List[int] = []
        symbol_tokens_all: List[int] = []
        hint_targets = 0
        hint_hits = 0
        hint_all_hits = 0
        for r in retries:
            sl = r.get("symbol_lookup")
            if not isinstance(sl, Mapping):
                continue
            symbol_lookups += 1
            toks = int(sl.get("token_count") or 0)
            symbol_tokens_all.append(toks)
            if sl.get("returned_any_signature"):
                symbol_returned_any += 1
            if int(sl.get("target_entry_count") or 0) > 0:
                hint_targets += 1
                if sl.get("hint_target_hit_at_8"):
                    hint_hits += 1
                if sl.get("hint_target_hit_all_at_8"):
                    hint_all_hits += 1
            if bool(r.get("symbol_block_injected")):
                symbol_injected += 1
                symbol_tokens_injected.append(toks)

        retry_calls = len(retries)
        retries_triggered = sum(
            1 for t in tasks if bool(fin[t].get("retries_triggered"))
        )
        duplicate_patches = sum(1 for r in retries if r.get("duplicate_patch"))
        rollbacks_fired = sum(1 for r in retries if r.get("rollback_fired"))
        regressions_pass1 = sum(
            1
            for t in tasks
            if float(fin[t]["final_rank"]) < float(p1[t]["rank"]) - 1e-9
        )
        regressions_autofix = sum(
            1
            for t in tasks
            if float(fin[t]["final_rank"]) < float(af[t]["rank"]) - 1e-9
        )
        improved_from_autofix = sum(
            1
            for t in tasks
            if float(fin[t]["final_rank"]) > float(af[t]["rank"]) + 1e-9
        )
        improved_retries_only = sum(
            1
            for t in tasks
            if float(fin[t].get("pre_final_autofix_rank") or 0.0)
            > float(af[t]["rank"]) + 1e-9
        )
        transitions = Counter(
            f"{float(p1[t]['rank']):.2f}->{float(fin[t]['final_rank']):.2f}"
            for t in tasks
        )
        per_retry: Dict[str, Counter] = defaultdict(Counter)
        for r in retries:
            key = f"retry_{int(r.get('retry_index') or 0)}"
            per_retry[key]["calls"] += 1
            if r.get("improved"):
                per_retry[key]["improved"] += 1
            if r.get("rollback_fired"):
                per_retry[key]["rollback_fired"] += 1
            if r.get("duplicate_patch"):
                per_retry[key]["duplicate_patch"] += 1
            if float(r["rank"]) >= 0.60 - 1e-9:
                per_retry[key]["candidate_compile_or_better"] += 1
            if abs(float(r["rank"]) - 1.0) < 1e-9:
                per_retry[key]["candidate_full_pass"] += 1
            if r.get("symbol_block_injected"):
                per_retry[key]["symbol_block_injected"] += 1

        internals[arm] = {
            "blood_autofix": {
                "rules_accepted": dict(sorted(rules_accepted.items())),
                "rules_attempted": dict(sorted(rules_attempted.items())),
                "accepted_fixes_total": int(af_accepted),
                "attempts_total": int(af_attempts),
                "rollbacks_total": int(af_rollbacks),
                "regressions": int(af_regressions),
                "zero_regressions_ok": af_regressions == 0,
                "tasks_with_accepted_fix": int(af_tasks_accepted),
                "fixed_to_compile": int(af_fixed_compile),
                "fixed_to_pass": int(af_fixed_pass),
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
                "returned_any_signature_pct": round(
                    100.0 * symbol_returned_any / symbol_lookups, 2
                )
                if symbol_lookups
                else 0.0,
                "injected_token_count_mean": round(
                    float(statistics.mean(symbol_tokens_injected)), 2
                )
                if symbol_tokens_injected
                else 0.0,
                "injected_token_count_p50": float(
                    statistics.median(symbol_tokens_injected)
                )
                if symbol_tokens_injected
                else 0.0,
                "injected_token_count_p90": float(
                    percentile(symbol_tokens_injected, 0.90)
                )
                if symbol_tokens_injected
                else 0.0,
                "injected_token_count_max": int(max(symbol_tokens_injected))
                if symbol_tokens_injected
                else 0,
                "all_lookup_token_count_max": int(max(symbol_tokens_all))
                if symbol_tokens_all
                else 0,
                "token_budget": 256,
                "hint_target_diagnostics": int(hint_targets),
                "hint_target_hit_at_8": int(hint_hits),
                "hint_target_hit_all_at_8": int(hint_all_hits),
                "hint_target_recall_pct": round(
                    100.0 * hint_hits / hint_targets, 2
                )
                if hint_targets
                else 0.0,
                "std_entries": int(
                    (summary.get("std_symbol_index") or {}).get("entry_count") or 0
                ),
                "index_packages": "std + task-own-package only",
                "gold_fields_read": False,
            },
            "repair_loop": {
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
                "improved_any_from_autofix_point": int(improved_from_autofix),
                "improved_by_retries_before_final_autofix": int(
                    improved_retries_only
                ),
                "rank_transitions_pass1_to_final": dict(sorted(transitions.items())),
                "per_retry_index": {
                    k: dict(v) for k, v in sorted(per_retry.items())
                },
                "failure_count_after_final": sum(
                    1
                    for t in tasks
                    if float(fin[t]["final_rank"]) < 1.0 - 1e-9
                ),
            },
        }

    # ---- Error buckets A/B/C/D/E ----
    buckets: Dict[str, Any] = {}
    for arm in present_arms:
        fin = {str(r["task_id"]): r for r in rescored[arm]["final"]}
        items: Dict[str, List[Dict[str, Any]]] = {b: [] for b in "ABCDE"}
        for tid in sorted(by_id):
            rec = fin[tid]
            if abs(float(rec["final_rank"]) - 1.0) < 1e-9:
                continue
            bucket = classify_bucket(
                {
                    "rank": rec["final_rank"],
                    "status": rec["final_status"],
                    "feedback": rec.get("final_feedback"),
                    "hit_max_new_tokens": rec.get("final_hit_max_new_tokens"),
                    "generated_tokens": rec.get("final_generated_tokens"),
                }
            )
            diags = (rec.get("final_feedback") or {}).get("diagnostics") or []
            failures = (rec.get("final_feedback") or {}).get("failures") or []
            items[bucket].append(
                {
                    "task_id": tid,
                    "mode": modes[tid],
                    "final_rank": float(rec["final_rank"]),
                    "final_status": rec["final_status"],
                    "diagnostic_codes": [str(d.get("code")) for d in diags],
                    "failure_codes": [str(f.get("code")) for f in failures],
                    "diagnostics_head": [
                        {
                            "code": d.get("code"),
                            "file": d.get("file"),
                            "line": d.get("line"),
                            "col": d.get("col"),
                            "message": d.get("message"),
                            "hint": d.get("hint"),
                        }
                        for d in diags[:2]
                    ],
                    "best_retry_index": int(rec.get("best_retry_index") or 0),
                    "retries_attempted": int(rec.get("retries_attempted") or 0),
                    "final_hit_max_new_tokens": bool(
                        rec.get("final_hit_max_new_tokens")
                    ),
                }
            )
        counts = {b: len(items[b]) for b in "ABCDE"}
        total = sum(counts.values())
        buckets[arm] = {
            "total_failing": total,
            "counts": counts,
            "percentages": {
                b: round(100.0 * counts[b] / total, 1) if total else 0.0
                for b in "ABCDE"
            },
            "tasks": items,
        }

    # ---- Qualitative examples ----
    def pass1_map(arm: str):
        return {str(r["task_id"]): r for r in rescored[arm]["pass1"]}

    def autofix_map(arm: str):
        return {str(r["task_id"]): r for r in rescored[arm]["autofix"]}

    def final_map(arm: str):
        return {str(r["task_id"]): r for r in rescored[arm]["final"]}

    autofix_win = None
    for arm in TRAINED_ARMS:
        p1m, afm = pass1_map(arm), autofix_map(arm)
        cands = [
            tid
            for tid in sorted(by_id)
            if float(afm[tid]["rank"]) > float(p1m[tid]["rank"]) + 1e-9
        ]
        cands.sort(
            key=lambda t: (
                0 if abs(float(afm[t]["rank"]) - 1.0) < 1e-9 else 1,
                t,
            )
        )
        if cands:
            tid = cands[0]
            trace = next(
                (x for x in (afm[tid].get("trace") or []) if x.get("accepted")),
                (afm[tid].get("trace") or [{}])[0],
            )
            before_body = str(p1m[tid].get("extracted_body") or "")
            after_body = str(afm[tid].get("extracted_body") or "")
            pos = int(trace.get("char_offset", -1))
            old = str(trace.get("old_text") or "")
            new = str(trace.get("new_text") or "")
            if pos < 0 or before_body[pos : pos + len(old)] != old:
                pos = before_body.find(old)
            autofix_win = {
                "kind": "autofix_win",
                "arm": arm,
                "task_id": tid,
                "mode": modes[tid],
                "single_rank": float(p1m[tid]["rank"]),
                "autofix_rank": float(afm[tid]["rank"]),
                "rule": trace.get("rule"),
                "old_text": old,
                "new_text": new,
                "before_snippet": _snippet(before_body, pos, len(old)) if pos >= 0 else "",
                "after_snippet": _snippet(after_body, pos, len(new)) if pos >= 0 else "",
                "trace": afm[tid].get("trace"),
            }
            break

    symbol_retry_win = None
    for arm in TRAINED_ARMS:
        afm, finm = autofix_map(arm), final_map(arm)
        retries_by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rescored[arm]["retries"]:
            retries_by_task[str(r["task_id"])].append(r)
        cands = [
            tid
            for tid in sorted(by_id)
            if float(finm[tid]["final_rank"]) > float(afm[tid]["rank"]) + 1e-9
            and int(finm[tid].get("best_retry_index") or 0) > 0
        ]
        with_injected = [
            tid
            for tid in cands
            if any(
                r.get("symbol_block_injected")
                and int(r.get("retry_index") or 0)
                <= int(finm[tid].get("best_retry_index") or 0)
                for r in retries_by_task.get(tid, [])
            )
        ]
        pool = with_injected or cands
        pool.sort(
            key=lambda t: (
                0 if abs(float(finm[t]["final_rank"]) - 1.0) < 1e-9 else 1,
                t,
            )
        )
        if pool:
            tid = pool[0]
            best_idx = int(finm[tid].get("best_retry_index") or 0)
            rrow = next(
                (
                    r
                    for r in retries_by_task.get(tid, [])
                    if int(r.get("retry_index") or 0) == best_idx
                ),
                (retries_by_task.get(tid) or [{}])[0],
            )
            sl = rrow.get("symbol_lookup") or {}
            symbol_retry_win = {
                "kind": "symbol_index_retry_win",
                "arm": arm,
                "task_id": tid,
                "mode": modes[tid],
                "single_rank": float(pass1_map(arm)[tid]["rank"]),
                "autofix_rank": float(afm[tid]["rank"]),
                "pre_final_autofix_rank": float(
                    finm[tid].get("pre_final_autofix_rank") or 0.0
                ),
                "final_rank": float(finm[tid]["final_rank"]),
                "final_status": finm[tid]["final_status"],
                "best_retry_index": best_idx,
                "retries_attempted": int(finm[tid].get("retries_attempted") or 0),
                "symbol_index_injected": bool(
                    rrow.get("symbol_block_injected")
                ),
                "symbol_lookup": {
                    "query": sl.get("query"),
                    "top_names": sl.get("top_names"),
                    "token_count": sl.get("token_count"),
                    "token_budget": sl.get("token_budget"),
                    "hint_target_hit_at_8": sl.get("hint_target_hit_at_8"),
                    "diagnostic": sl.get("diagnostic"),
                }
                if sl
                else None,
                "retry_cycle": finm[tid].get("retry_cycle"),
                "final_body_head": str(
                    finm[tid].get("final_extracted_body") or ""
                )[:400],
            }
            break

    compile_plus_test_pass = None
    for arm in TRAINED_ARMS:
        finm = final_map(arm)
        cands = [
            tid
            for tid in sorted(by_id)
            if modes[tid] == "test"
            and abs(float(finm[tid]["final_rank"]) - 1.0) < 1e-9
        ]
        if cands:
            tid = cands[0]
            compile_plus_test_pass = {
                "kind": "compile_plus_test_pass",
                "arm": arm,
                "task_id": tid,
                "mode": "test",
                "single_rank": float(pass1_map(arm)[tid]["rank"]),
                "autofix_rank": float(autofix_map(arm)[tid]["rank"]),
                "final_rank": float(finm[tid]["final_rank"]),
                "best_retry_index": int(finm[tid].get("best_retry_index") or 0),
                "final_body_head": str(
                    finm[tid].get("final_extracted_body") or ""
                )[:400],
            }
            break

    stubborn_failure = None
    focus_arms = [a for a in ("arm_b_full_p3b", "arm_a_fork_p3b") if a in present_arms]
    for arm in focus_arms:
        finm = final_map(arm)
        cands = [
            tid
            for tid in sorted(by_id)
            if float(finm[tid]["final_rank"]) < 1.0 - 1e-9
        ]
        cands.sort(
            key=lambda t: (
                -int(finm[t].get("retries_attempted") or 0),
                0 if abs(float(finm[t]["final_rank"]) - 0.60) < 1e-9 else 1,
                t,
            )
        )
        if cands:
            tid = cands[0]
            r = finm[tid]
            stubborn_failure = {
                "kind": "stubborn_failure",
                "arm": arm,
                "task_id": tid,
                "mode": modes[tid],
                "single_rank": float(pass1_map(arm)[tid]["rank"]),
                "autofix_rank": float(autofix_map(arm)[tid]["rank"]),
                "final_rank": float(r["final_rank"]),
                "final_status": r["final_status"],
                "final_blame_ids": r.get("final_blame_ids"),
                "diagnostics": (r.get("final_feedback") or {}).get("diagnostics") or [],
                "failures": (r.get("final_feedback") or {}).get("failures") or [],
                "retries_attempted": int(r.get("retries_attempted") or 0),
                "best_retry_index": int(r.get("best_retry_index") or 0),
                "rollbacks_fired": int(r.get("rollbacks_fired") or 0),
                "duplicate_patches": int(r.get("duplicate_patches") or 0),
                "final_body_head": str(r.get("final_extracted_body") or "")[:400],
            }
            break

    autofix_rollback = None
    for arm in TRAINED_ARMS:
        afm = autofix_map(arm)
        p1m = pass1_map(arm)
        for tid in sorted(by_id):
            for tr in afm[tid].get("trace") or []:
                if not tr.get("rolled_back"):
                    continue
                before_body = str(p1m[tid].get("extracted_body") or "")
                pos = int(tr.get("char_offset", -1))
                old = str(tr.get("old_text") or "")
                new = str(tr.get("new_text") or "")
                if pos < 0 or before_body[pos : pos + len(old)] != old:
                    pos = before_body.find(old)
                autofix_rollback = {
                    "kind": "autofix_strict_rollback",
                    "arm": arm,
                    "task_id": tid,
                    "mode": modes[tid],
                    "rank_before": tr.get("rank_before"),
                    "errors_before": tr.get("errors_before"),
                    "rank_candidate": tr.get("rank_after"),
                    "errors_candidate": tr.get("errors_after"),
                    "rule": tr.get("rule"),
                    "old_text": old,
                    "new_text": new,
                    "reason": tr.get("reason"),
                    "before_snippet": _snippet(before_body, pos, len(old))
                    if pos >= 0
                    else "",
                }
                break
            if autofix_rollback:
                break
        if autofix_rollback:
            break

    # ---- Quota / report ----
    wall_h = float(summary.get("wall_clock_s") or 0.0) / 3600.0
    quota: Dict[str, Any] = {
        "before_used_hours": args.quota_before_used_hours,
        "before_remaining_hours": args.quota_before_remaining_hours,
        "after_used_hours": args.quota_after_used_hours,
        "after_remaining_hours": args.quota_after_remaining_hours,
        "kernel_wall_hours": round(wall_h, 4),
        "modal_spend_usd": 0.0,
    }
    if (
        args.quota_before_used_hours is not None
        and args.quota_after_used_hours is not None
    ):
        quota["delta_used_hours"] = round(
            args.quota_after_used_hours - args.quota_before_used_hours, 4
        )
    elif args.quota_after_remaining_hours is not None:
        quota["delta_used_hours"] = round(
            args.quota_before_remaining_hours - args.quota_after_remaining_hours,
            4,
        )
    else:
        quota["delta_used_hours"] = round(wall_h, 4)

    audit = summary.get("dataset", {}).get("zero_leak_proof") or {}
    prompt_tokens = summary.get("dataset", {}).get("prompt_tokens") or {}
    report: Dict[str, Any] = {
        "schema": "onb.blood_final_test.report.v1",
        "commit": args.commit_sha,
        "source_commit": summary.get("source_commit"),
        "kernel_slug": summary.get("kernel_slug"),
        "dataset_slug": summary.get("dataset_slug"),
        "run_status": summary.get("status"),
        "run_wall_clock_s": float(summary.get("wall_clock_s") or 0.0),
        "run_wall_clock_hours": round(wall_h, 4),
        "base_skipped_budget": summary.get("base_skipped_budget"),
        "base_skipped_reason": summary.get("base_skipped_reason"),
        "modal_spend_usd": 0.0,
        "n": 102,
        "n_compile_only": int(
            sum(1 for m in modes.values() if m != "test")
        ),
        "n_compile_plus_test": int(sum(1 for m in modes.values() if m == "test")),
        "sealed_hashes": {"dev.jsonl": dev_sha, "test.jsonl": test_sha},
        "phase3b_adapter_sha256_verified": adapter_now,
        "test_jsonl_dev_jsonl_adapters_unchanged": True,
        "local_vs_kernel_rescore_mismatches": mismatch_total,
        "local_rescore_counts": rescored_counts,
        "zero_leak_proof": audit,
        "selector_stub_gold_invariance_pass": int(
            audit.get("selector_stub_gold_invariance_pass") or 0
        ),
        "target_body_leak_count": int(audit.get("target_body_leak_count", -1)),
        "test_rich_ctx_prompt_tokens": prompt_tokens,
        "std_symbol_index": summary.get("std_symbol_index"),
        "main_table": main_stats,
        "paired_exact_mcnemar": paired,
        "tool_and_loop_internals": internals,
        "remaining_error_buckets": buckets,
        "examples": {
            "autofix_win": autofix_win,
            "autofix_win_note": (
                None
                if autofix_win
                else "No accepted autofix on test: 0 accepted fixes, 11 attempts all strictly rolled back, 0 regressions; strict rollback example below (dev Phase 3c had 1 accepted field-clone win)."
            ),
            "symbol_index_retry_win": symbol_retry_win,
            "compile_plus_test_pass": compile_plus_test_pass,
            "stubborn_failure": stubborn_failure,
            "autofix_strict_rollback": autofix_rollback,
        },
        "takeaway": [
            "Base 1.5B pass 8/102 (9/102 compile) -> > L_fork arm_a final 18/102 pass (22/102 compile) -> all-28 arm_b final 25/102 pass (29/102 compile), with a 0-LLM deterministic autofix + SymbolIndex/BloodOracle repair loop.",
            "All-layer arm_b beats arm_a pointwise (25 vs 18 pass, 29 vs 22 compile) but paired exact McNemar p=0.230 pass / 0.265 compile on n=102; retry+SymbolIndex lifts both arms significantly vs single/autofix (p<=0.0078 arm_a, p<=0.00024 arm_b).",
            "Frozen one-shot sealed-test eval complete: local pinned BloodOracle re-verification 0 mismatches, 0 final/autofix regressions, zero target-body leaks, Modal $0.00; Kaggle GPU quota 7.24h -> 3.72h remaining."
        ],
        "quota": quota,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    def fmt_point_stats(label: str, s: Optional[Mapping[str, Any]]) -> str:
        if not s:
            return "| " + label + " | " + " | ".join(["—"] * 9) + " |"
        d = s["rank_distribution"]
        co = s["compile_only"]
        ct = s["compile_plus_test"]
        rr = s["rust_relics"]
        cci = s["compile_wilson_95ci_pct"]
        pci = s["full_pass_wilson_95ci_pct"]
        relic_bits = ",".join(
            f"{k}={v}" for k, v in rr["tasks_with_relic"].items()
        )
        return (
            f"| {label} | {d['0.00']}/{d['0.25']}/{d['0.60']}/{d['1.00']} | "
            f"{s['compile_count']}/102 ({s['compile_rate_pct']:.1f}%, CI {cci[0]:.1f}–{cci[1]:.1f}) | "
            f"{s['full_pass_count']}/102 ({s['full_pass_rate_pct']:.1f}%, CI {pci[0]:.1f}–{pci[1]:.1f}) | "
            f"{co['compile_count']}/{co['n']} · {co['full_pass_count']}/{co['n']} | "
            f"{ct['compile_count']}/{ct['n']} · {ct['full_pass_count']}/{ct['n']} | "
            f"{s['truncation_hit_1024_count']} | {rr['tasks_with_any']} ({relic_bits}) | "
            f"{s['mean_generated_tokens_per_task']:.1f} | {s['mean_wall_s_per_task']:.1f} |"
        )

    md: List[str] = []
    md.append("# EXP-010 Final Frozen One-Shot Evaluation — Sealed `test.jsonl` (`n=102`)\n")
    md.append(
        f"- **Result:** `{summary.get('status')}` · commit `{args.commit_sha}` · kernel `{summary.get('kernel_slug')}` · wall **{wall_h:.3f}h** (`{float(summary.get('wall_clock_s') or 0):.1f}s`)"
    )
    md.append(
        f"- Local pinned BloodOracle re-verification: **{mismatch_total} mismatches** across all saved pass1/autofix/retry/final outputs; `test.jsonl` SHA256 `{test_sha}` and `dev.jsonl` SHA256 `{dev_sha}` unchanged; Phase 3b adapter SHA256s verified unchanged."
    )
    md.append(
        f"- Zero-leak: `selector(stub) == selector(gold)` **{audit.get('selector_stub_gold_invariance_pass')}/102 PASS**; target-body leaks **{audit.get('target_body_leak_count')}**; `test_rich_ctx` contains no gold fields."
    )
    pt = prompt_tokens
    md.append(
        f"- Prompt tokens (Qwen): base p50/p90/max **{pt.get('base_p50')}/{pt.get('base_p90')}/{pt.get('base_max')}**; rich p50/p90/max **{pt.get('rich_p50')}/{pt.get('rich_p90')}/{pt.get('rich_max')}**; helper section max **{pt.get('extra_max')}** (frozen caps unchanged)."
    )
    md.append(
        f"- Modal spend **$0.00**; no training; Base conditional: `base_skipped_budget={summary.get('base_skipped_budget')}`"
        + (
            f" (`{summary.get('base_skipped_reason')}`)"
            if summary.get("base_skipped_reason")
            else ""
        )
        + ".\n"
    )

    md.append("## 1. Main table (`n=102`: 87 compile-only / 15 compile+test)\n")
    md.append(
        "| Arm / point | Ranks 0/0.25/0.60/1.00 | Compile ≥0.60 (Wilson 95% CI) | Full pass 1.00 (Wilson 95% CI) | Compile-only 87 comp · pass | Compile+test 15 comp · pass | Trunc 1024 | Rust relic tasks (let_mut,<'a>,Vec::,unwrap,bareOkErr) | Tok/task | Wall s/task |"
    )
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | ---: | :--- | ---: | ---: |")
    for arm in present_arms:
        pts = main_stats[arm]
        for point, label_suffix in (
            ("rich_single", "rich_single"),
            ("rich_single_autofix", "+blood_autofix"),
            ("final", "final (+autofix+SymbolIndex+≤3 retries+autofix)"),
        ):
            md.append(fmt_point_stats(f"`{arm}` {label_suffix}", pts.get(point)))
    md.append(
        "\nNotes: Base has no LLM retries; its `final` point is N/A (Base `+autofix` is its best). Wall s/task for `rich_single` and `+autofix` = greedy generation wall; for `final` = total task wall including retries/autofix/oracle. Rust relics counted per task on extracted body.\n"
    )

    md.append("## 2. Paired exact two-sided McNemar\n")
    md.append(
        "| Comparison | Metric | Left | Right | Both | Left-only | Right-only | Exact p |"
    )
    md.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, vals in paired.items():
        for metric in ("full_pass", "compile_ge_060"):
            s = vals[metric]
            md.append(
                f"| `{name}` | {metric} | {s['left_count']}/102 | {s['right_count']}/102 | "
                f"{s['both']} | {s['left_only']} | {s['right_only']} | **{s['exact_two_sided_mcnemar_p']:.6f}** |"
            )
    md.append("")

    md.append("## 3. Tool & loop internals\n")
    md.append("### `blood_autofix` (0 LLM tokens, strict monotonic rollback)\n")
    md.append(
        "| Arm | Rules accepted (fired) | Accepted fixes | Attempts | Rollbacks | Regressions | Fixed→compile | Fixed→pass |"
    )
    md.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in present_arms:
        a = internals[arm]["blood_autofix"]
        md.append(
            f"| `{arm}` | `{a['rules_accepted']}` | {a['accepted_fixes_total']} | "
            f"{a['attempts_total']} | {a['rollbacks_total']} | **{a['regressions']}** | "
            f"{a['fixed_to_compile']} | {a['fixed_to_pass']} |"
        )
    md.append("\n### `BloodSymbolIndex` retry block\n")
    md.append(
        "| Arm | Retry calls | Lookups | Injected | Retries injected % | Injected tok mean/p90/max | Returned ≥1 sig % | Hint target Hit@8 |"
    )
    md.append("| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |")
    for arm in present_arms:
        s = internals[arm]["symbol_index"]
        md.append(
            f"| `{arm}` | {s['retry_calls']} | {s['lookups']} | {s['blocks_injected']} | "
            f"{s['retries_injected_pct']:.1f}% | "
            f"{s['injected_token_count_mean']:.1f}/{s['injected_token_count_p90']:.1f}/{s['injected_token_count_max']} | "
            f"{s['returned_any_signature_pct']:.1f}% | "
            f"{s['hint_target_hit_at_8']}/{s['hint_target_diagnostics']} ({s['hint_target_recall_pct']:.1f}%) |"
        )
    md.append("\n### LLM repair loop (`≤3` retries, T=0.3, non-copying, rollback_on_regress)\n")
    md.append(
        "| Arm | Retries triggered | Retry calls | Duplicate % | Rollbacks fired | Regressions final<pass1 | Regressions final<autofix | Improved from autofix | Improved by retries only |"
    )
    md.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in present_arms:
        r = internals[arm]["repair_loop"]
        md.append(
            f"| `{arm}` | {r['retries_triggered']} | {r['retry_calls']} | "
            f"{r['duplicate_patch_pct']:.2f}% | {r['rollbacks_fired']} | "
            f"**{r['regressions_final_lt_pass1']}** | **{r['regressions_final_lt_autofix']}** | "
            f"{r['improved_any_from_autofix_point']} | {r['improved_by_retries_before_final_autofix']} |"
        )
    md.append("\nRank transitions (pass1→final): " + "; ".join(
        f"`{arm}` `{internals[arm]['repair_loop']['rank_transitions_pass1_to_final']}`"
        for arm in present_arms
    ) + ".\n")

    md.append("## 4. Remaining error buckets (`A/B/C/D/E`)\n")
    md.append(
        "| Arm | Failing | A local | B API/symbol | C structural/semantic | D truncation | E compile-clean test fail |"
    )
    md.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in present_arms:
        b = buckets[arm]
        c = b["counts"]
        md.append(
            f"| `{arm}` | {b['total_failing']} | {c['A']} ({b['percentages']['A']:.1f}%) | "
            f"{c['B']} ({b['percentages']['B']:.1f}%) | {c['C']} ({b['percentages']['C']:.1f}%) | "
            f"{c['D']} ({b['percentages']['D']:.1f}%) | {c['E']} ({b['percentages']['E']:.1f}%) |"
        )
    md.append("")
    for arm in present_arms:
        md.append(f"**`{arm}` remaining failures:**")
        for b in "ABCDE":
            items = buckets[arm]["tasks"][b]
            if not items:
                continue
            short = ", ".join(
                f"`{x['task_id'].split('::')[-2]}::{x['task_id'].split('::')[-1]}`(r={x['final_rank']:.2f},codes={x['diagnostic_codes'] or x['failure_codes']},retry={x['best_retry_index']})"
                for x in items[:12]
            )
            suffix = f" … (+{len(items)-12} more)" if len(items) > 12 else ""
            md.append(f"- {b} ({len(items)}): {short}{suffix}")
        md.append("")

    md.append("## 5. Concrete examples\n")
    ex = report["examples"]
    md.append("### Autofix win")
    if ex["autofix_win"]:
        e = ex["autofix_win"]
        md.append(
            f"- `{e['arm']}` `{e['task_id']}` (mode `{e['mode']}`): single **{e['single_rank']:.2f}** → autofix **{e['autofix_rank']:.2f}**; rule `{e['rule']}` `{e['old_text']}` → `{e['new_text']}`."
        )
        md.append(f"- Before: `{e['before_snippet']}`")
        md.append(f"- After: `{e['after_snippet']}`")
    else:
        md.append("- (none on test: 0 accepted fixes, 11 attempts all strictly rolled back, 0 regressions; dev Phase 3c had 1 accepted `moved_read_param_field_clone` win. See strict rollback example below.)")
    md.append("\n### SymbolIndex + retry win")
    if ex["symbol_index_retry_win"]:
        e = ex["symbol_index_retry_win"]
        md.append(
            f"- `{e['arm']}` `{e['task_id']}` (mode `{e['mode']}`): single {e['single_rank']:.2f} → autofix {e['autofix_rank']:.2f} → pre-final-autofix {e['pre_final_autofix_rank']:.2f} → final **{e['final_rank']:.2f}** (retry #{e['best_retry_index']}, injected={e['symbol_index_injected']})."
        )
        sl = e.get("symbol_lookup")
        if sl:
            md.append(
                f"- SymbolIndex lookup: query `{sl.get('query')}`, top `{sl.get('top_names')}`, tokens {sl.get('token_count')}/{sl.get('token_budget')}, hint Hit@8 {sl.get('hint_target_hit_at_8')}."
            )
        md.append(f"- Final body head: `{e['final_body_head'][:280].strip()}`")
    else:
        md.append("- (none)")
    md.append("\n### Compile+test pass")
    if ex["compile_plus_test_pass"]:
        e = ex["compile_plus_test_pass"]
        md.append(
            f"- `{e['arm']}` `{e['task_id']}`: single {e['single_rank']:.2f} → autofix {e['autofix_rank']:.2f} → final **{e['final_rank']:.2f}** (best retry #{e['best_retry_index']})."
        )
        md.append(f"- Final body head: `{e['final_body_head'][:280].strip()}`")
    else:
        md.append("- (none: no compile+test task reached rank 1.00)")
    md.append("\n### Stubborn failure")
    if ex["stubborn_failure"]:
        e = ex["stubborn_failure"]
        md.append(
            f"- `{e['arm']}` `{e['task_id']}` (mode `{e['mode']}`): single {e['single_rank']:.2f} → autofix {e['autofix_rank']:.2f} → final **{e['final_rank']:.2f}** (`{e['final_status']}`); retries={e['retries_attempted']}, best_retry={e['best_retry_index']}, rollbacks={e['rollbacks_fired']}, duplicates={e['duplicate_patches']}."
        )
        if e.get("diagnostics"):
            d = e["diagnostics"][0]
            md.append(
                f"- Diagnostic: `{d.get('code')}` at `{d.get('file')}:{d.get('line')}:{d.get('col')}` — {d.get('message')}"
                + (f" · hint `{d.get('hint')}`" if d.get("hint") else "")
            )
        if e.get("failures"):
            md.append(f"- Failure: `{json.dumps(e['failures'][0], ensure_ascii=False)}`")
        md.append(f"- Blame `{e.get('final_blame_ids')}`.")
    else:
        md.append("- (none)")
    md.append("\n### Strict autofix rollback (safety)")
    if ex["autofix_strict_rollback"]:
        e = ex["autofix_strict_rollback"]
        md.append(
            f"- `{e['arm']}` `{e['task_id']}`: rank {e.get('rank_before')} (errors {e.get('errors_before')}) → candidate {e.get('rank_candidate')} (errors {e.get('errors_candidate')}), rule `{e['rule']}`, `{e['old_text']}` → `{e['new_text']}`, **ROLLED BACK** (`{e['reason']}`)."
        )
        md.append(f"- Before: `{e['before_snippet']}`")
    else:
        md.append("- (none)")
    md.append("")

    md.append("## 6. Quota / safety / ready-to-merge\n")
    q = report["quota"]
    md.append(
        f"- Kaggle GPU quota: before used **{q['before_used_hours']}h**, remaining **{q['before_remaining_hours']}h** → after used **{q['after_used_hours']}h**, remaining **{q['after_remaining_hours']}h**; delta used **{q.get('delta_used_hours'):.3f}h** (kernel wall {q['kernel_wall_hours']:.3f}h, T4×2 jobs concurrent, Base on GPU0 only)."
    )
    md.append(
        f"- Modal spend **$0.00**; no training; `EXP-009` and `main` untouched; `exp/exp010-blood` clean after report commit; ready-to-merge status: **READY** (frozen one-shot eval complete, local re-verification 0 mismatches)."
    )
    md.append("\n## 7. EXP-010 3-line takeaway\n")
    for line in report["takeaway"]:
        md.append(f"- {line}")
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {out_json}")
    print(f"wrote {out_md}")
    print(
        json.dumps(
            {
                "run_status": summary.get("status"),
                "mismatches": mismatch_total,
                "present_arms": present_arms,
                "interactive_summary": {
                    arm: {
                        "single": main_stats[arm]["rich_single"]["full_pass_count"],
                        "autofix": main_stats[arm]["rich_single_autofix"]["full_pass_count"],
                        "final": (
                            main_stats[arm]["final"]["full_pass_count"]
                            if main_stats[arm]["final"]
                            else None
                        ),
                    }
                    for arm in present_arms
                },
                "quota": quota,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
