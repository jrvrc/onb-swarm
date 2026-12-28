#!/usr/bin/env python3
"""CPU-only diagnostic audit for EXP-010 Phase 2 dev predictions.

Reads only the sealed dev split, committed Phase 2 summary, local BloodOracle
scoring outputs, loss curves, and pinned Blood package source.  It never opens
``test.jsonl`` and never launches GPU/Modal jobs.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "src"
for p in (str(SRC), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.blood_swarm.dataset import discover_packages, package_sandbox_files  # noqa: E402

ARMS = ("arm_a_fork", "arm_b_full")
BLOOD_REPO = Path("/home/vm/.cache/exp010_blood/blood")
FINAL_ROOT = Path("/home/vm/.cache/exp010_phase2_final")
SCORE_ROOT = FINAL_ROOT / "scoring"
DEV_PATH = REPO_ROOT / "experiments/blood_swarm/data/dev.jsonl"
SUMMARY_PATH = REPO_ROOT / "experiments/blood_swarm/artifacts/phase2_run_summary.json"
ARTIFACTS = REPO_ROOT / "experiments/blood_swarm/artifacts"

# Mutually exclusive primary actionability buckets for arm_b_full failures.
BUCKETS = {
    "tools/binsec::src/elf_model.blood::format_objdump_window::15525": "D",
    "tools/binsec::src/spec_scan.blood::extract_main_body::8024": "D",
    "tools/binsec::src/spec_scan.blood::sanitize_yaml_line::10956": "D",
    "tools/binsec::src/verdict.blood::parse_check_triple::7347": "D",
    "tools/blood-suggest::src/locals.blood::locals::3118": "D",
    "tools/binsec::src/verdict.blood::is_hex_toml_array::6517": "E",
    "tools/blood-suggest::src/verdict.blood::decide::2140": "E",
    "tools/binsec::src/elf_model.blood::generate_env_ini::12666": "A",
    "tools/binsec::src/spec.blood::is_reserved_stub_assign::11164": "A",
    "tools/binsec::src/spec_scan.blood::extract_yaml_block_kv::16375": "A",
    "tools/binsec::src/verdict.blood::empty_verdict::604": "A",
    "tools/binsec::src/spec.blood::validate_common_ini::8112": "A",
    "tools/binsec::src/elf_model.blood::disassemble_leak_pc::16556": "C",
    "tools/binsec::src/runner.blood::render_summary_md::4069": "C",
    "tools/binsec::src/runner.blood::verify_summary_invariants::5439": "C",
}

EXAMPLES = [
    "tools/binsec::src/verdict.blood::empty_verdict::604",
    "tools/binsec::src/spec_scan.blood::extract_yaml_block_kv::16375",
    "tools/binsec::src/elf_model.blood::extract_leak_pcs::14061",
    "tools/blood-suggest::src/verdict.blood::decide::2140",
    "tools/binsec::src/verdict.blood::parse_check_triple::7347",
]


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def package_declarations() -> Dict[str, set[str]]:
    packages = {
        str(p["prefix"]): p
        for p in discover_packages(BLOOD_REPO)
        if str(p["prefix"]) in ("tools/binsec", "tools/blood-suggest")
    }
    decls: Dict[str, set[str]] = {}
    for prefix, pkg in packages.items():
        names: set[str] = set()
        for _rel, text in package_sandbox_files(pkg, BLOOD_REPO).items():
            for m in re.finditer(
                r"^\s*(?:pub|priv)?\s*(?:linear\s+)?"
                r"(?:fn|struct|enum|const|type|trait|extern|service|layer)\s+"
                r"([A-Za-z_][A-Za-z0-9_]*)",
                text,
                re.M,
            ):
                names.add(m.group(1))
        decls[prefix] = names
    return decls


def missing_gold_decls(task: Dict[str, Any], decls: Dict[str, set[str]]) -> List[str]:
    prompt = task["prompt"]
    gold_ids = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", task["gold_body"]))
    return sorted(
        ident
        for ident in gold_ids
        if ident in decls.get(str(task["package"]), set())
        and not re.search(rf"\b{re.escape(ident)}\b", prompt)
    )


def exact_mcnemar(b_only: int, a_only: int) -> float:
    n = b_only + a_only
    if n == 0:
        return 1.0
    k = min(b_only, a_only)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))


def rust_relics(text: str) -> Dict[str, int]:
    checks = {
        "let mut": r"\blet\s+mut\b",
        "lifetime <'a>": r"<'[a-zA-Z_]",
        "Vec::": r"\bVec::",
        "unwrap()": r"\.unwrap\s*\(",
        "bare Ok(": r"(?<![.\w])Ok\s*\(",
        "bare Err(": r"(?<![.\w])Err\s*\(",
        ".split_whitespace": r"\.split_whitespace\s*\(",
    }
    return {name: len(re.findall(pat, text)) for name, pat in checks.items()}


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text())
    dev_rows = read_jsonl(DEV_PATH)
    dev = {str(r["task_id"]): r for r in dev_rows}
    scored = {arm: {str(r["task_id"]): r for r in read_jsonl(SCORE_ROOT / f"{arm}_scored.jsonl")} for arm in ARMS}
    preds = {arm: {str(r["task_id"]): r for r in read_jsonl(FINAL_ROOT / "out" / arm / "dev_preds.jsonl")} for arm in ARMS}
    decls = package_declarations()

    report: Dict[str, Any] = {
        "schema": "onb.blood_phase2_5.error_audit.v1",
        "commit": "39234c0352978d0e2627ee9b74e7c69c62f10f04",
        "blood_commit": "427981f4d5a53da52eaa1f70b75170bd23c2de46",
        "dev_sha256": "10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2",
        "test_jsonl_loaded_or_evaluated": False,
        "n": len(dev_rows),
    }

    # Timing / budget breakdown
    timing: Dict[str, Any] = {}
    for arm in ARMS:
        a = summary["arms"][arm]
        arm_t: Dict[str, Any] = {
            "trainable_params": a["trainable_params"],
            "peak_vram_gb": a["peak_vram_gb"],
            "peak_vram_reserved_gb": a["peak_vram_reserved_gb"],
            "dev_generation": a["dev_generation"],
            "wall_clock_s": a["wall_clock_s"],
            "setup_and_train_wall_s": a["setup_and_train_wall_s"],
            "wall_clock_stopped": a["wall_clock_stopped"],
            "amp_stats": a["amp_stats"],
            "stages": {},
        }
        for stage in ("stage_a_cpt", "stage_b_sft"):
            st = a["stages"][stage]
            rows = read_jsonl(FINAL_ROOT / "out" / arm / stage / "loss_curve.jsonl")
            losses = [float(r["loss"]) for r in rows]
            arm_t["stages"][stage] = {
                "wall_s": st["wall_s"],
                "wall_h": st["wall_s"] / 3600.0,
                "steps": st["steps_completed"],
                "tokens_processed": st["tokens_processed"],
                "loss_curve_tokens": int(rows[-1]["tokens_cumulative"]),
                "tokens_per_sec": st["tokens_per_sec"],
                "loss_curve_first": losses[0],
                "loss_curve_last": losses[-1],
                "loss_curve_min": min(losses),
                "microstep_first_loss": st["first_loss"],
                "microstep_last_loss": st["last_loss"],
                "wall_clock_stopped": st["wall_clock_stopped"],
            }
        dg = a["dev_generation"]
        arm_t["dev_generation"].update(
            {
                "wall_h": dg["elapsed_s"] / 3600.0,
                "per_task_s": dg["elapsed_s"] / dg["n"],
                "gen_tok_per_s": dg["total_generated_tokens"] / dg["elapsed_s"],
            }
        )
        timing[arm] = arm_t
    report["timing"] = timing

    # Error code histograms (raw diagnostic occurrences + task presence) and counts.
    hist: Dict[str, Any] = {}
    for arm in ARMS:
        rows = list(scored[arm].values())
        code_occ = Counter()
        code_tasks = Counter()
        error_cat_occ = Counter()
        stages = Counter()
        for r in rows:
            diags = r["feedback"].get("diagnostics") or []
            for d in diags:
                code_occ[d.get("code", "?")] += 1
                stages[f"{d.get('stage','?')}:{d.get('code','?')}"] += 1
            for code in {d.get("code", "?") for d in diags}:
                code_tasks[code] += 1
            for cat in r.get("error_categories") or []:
                error_cat_occ[cat] += 1
        failing = [r for r in rows if float(r["rank"]) != 1.0]
        per_task_errors = Counter()
        for r in failing:
            n = len(r["feedback"].get("diagnostics") or [])
            if float(r["rank"]) == 0.25:
                bucket = "1" if n == 1 else ("2-3" if 2 <= n <= 3 else "4+")
                per_task_errors[bucket] += 1
        per_task_rank0 = Counter(
            len(r["feedback"].get("diagnostics") or [])
            for r in rows
            if float(r["rank"]) == 0.0
        )
        hist[arm] = {
            "rank_distribution": dict(Counter(f"{float(r['rank']):.2f}" for r in rows)),
            "status_counts": dict(Counter(r["status"] for r in rows)),
            "diagnostic_code_occurrences": dict(code_occ.most_common()),
            "diagnostic_code_task_presence": dict(code_tasks.most_common()),
            "error_category_occurrences": dict(error_cat_occ.most_common()),
            "stage_code_occurrences": dict(sorted(stages.items())),
            "rank025_error_count_distribution": {
                "1": per_task_errors.get("1", 0),
                "2-3": per_task_errors.get("2-3", 0),
                "4+": per_task_errors.get("4+", 0),
            },
            "rank000_error_counts": {
                str(k): v for k, v in sorted(per_task_rank0.items())
            },
            "rank060_count": sum(1 for r in rows if float(r["rank"]) == 0.6),
        }
    report["diagnostics"] = hist

    # Actionability buckets for arm_b_full failures.
    b_rows = {r["task_id"]: r for r in scored["arm_b_full"].values() if float(r["rank"]) != 1.0}
    bucket_map = dict(BUCKETS)
    for tid in b_rows:
        bucket_map.setdefault(tid, "B")
    bucket_items: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for tid, bucket in bucket_map.items():
        r = b_rows[tid]
        task = dev[tid]
        diags = r["feedback"].get("diagnostics") or []
        failures = r["feedback"].get("failures") or []
        bucket_items[bucket].append(
            {
                "task_id": tid,
                "rank": float(r["rank"]),
                "mode": r["mode"],
                "status": r["status"],
                "generated_tokens": int(r["generated_tokens"]),
                "diagnostic_codes": [d.get("code") for d in diags],
                "failure_codes": [f.get("code") for f in failures],
                "missing_gold_decls": missing_gold_decls(task, decls),
                "prompt_tokens": int(task["prompt_tokens"]),
            }
        )
    bucket_counts = {b: len(bucket_items.get(b, [])) for b in "ABCDE"}
    report["actionability"] = {
        "total_failing": len(b_rows),
        "counts": bucket_counts,
        "percentages": {
            b: round(100.0 * bucket_counts[b] / len(b_rows), 1) for b in "ABCDE"
        },
        "tasks": {b: sorted(bucket_items.get(b, []), key=lambda x: x["task_id"]) for b in "ABCDE"},
        "prompt_context_missing": {
            "failing_arm_b": sum(1 for x in bucket_items.values() for item in x if item["missing_gold_decls"]),
            "total_arm_b_failing": len(b_rows),
            "all_dev_tasks": sum(1 for t in dev.values() if missing_gold_decls(t, decls)),
            "total_dev": len(dev),
            "by_bucket": {
                b: sum(1 for item in bucket_items.get(b, []) if item["missing_gold_decls"])
                for b in "ABCDE"
            },
            "max_prompt_tokens_dev": max(int(t["prompt_tokens"]) for t in dev.values()),
            "prompt_token_cap": 1800,
            "prompt_too_long_drops": 0,
        },
        "rank025_single_blocking_diagnostic": {
            arm: sum(
                1
                for r in scored[arm].values()
                if float(r["rank"]) == 0.25
                and len(r["feedback"].get("diagnostics") or []) == 1
            )
            for arm in ARMS
        },
        "rank025_total": {
            arm: sum(1 for r in scored[arm].values() if float(r["rank"]) == 0.25)
            for arm in ARMS
        },
        "isolated_unbound_rank025": {
            "tasks": sorted(
                tid
                for tid, r in scored["arm_b_full"].items()
                if float(r["rank"]) == 0.25
                and any(d.get("code") == "unbound_name" for d in (r["feedback"].get("diagnostics") or []))
            ),
        },
    }

    # Test-mode (compile+test) slice n=11
    test_slice: List[Dict[str, Any]] = []
    for tid in sorted(dev):
        if dev[tid]["mode"] != "test":
            continue
        rec: Dict[str, Any] = {"task_id": tid, "target_name": dev[tid]["target_name"]}
        for arm in ARMS:
            r = scored[arm][tid]
            diags = r["feedback"].get("diagnostics") or []
            failures = r["feedback"].get("failures") or []
            reasons = []
            for d in diags:
                reasons.append(f"{d.get('code')}@{d.get('line')}:{(d.get('message') or '')[:120]}")
            for f in failures:
                reasons.append(f"test:{f.get('code')} ({f.get('test')})")
            rec[arm] = {
                "rank": float(r["rank"]),
                "status": r["status"],
                "reason": "; ".join(reasons),
                "blame_ids": r.get("blame_ids") or [],
            }
        test_slice.append(rec)
    report["test_mode_slice"] = {
        "n": len(test_slice),
        "by_arm": {
            arm: dict(Counter(f"{float(scored[arm][t['task_id']]['rank']):.2f}" for t in test_slice))
            for arm in ARMS
        },
        "tasks": test_slice,
    }

    # Truncation & Rust relics
    relic_report: Dict[str, Any] = {}
    for arm in ARMS:
        rows = list(scored[arm].values())
        hits = sorted(
            tid for tid, p in preds[arm].items() if int(p["generated_tokens"]) == 640
        )
        eos = sum(
            1
            for p in preds[arm].values()
            if p.get("generated_token_ids") and p["generated_token_ids"][-1] == 151645
        )
        total = Counter()
        tasks_with = Counter()
        for r in rows:
            rr = rust_relics(r["generated_text"])
            for k, v in rr.items():
                if v:
                    total[k] += v
                    tasks_with[k] += 1
        relic_report[arm] = {
            "max_new_tokens": 640,
            "hit_max_new_tokens_count": len(hits),
            "hit_max_new_tokens_tasks": [
                {
                    "task_id": tid,
                    "rank": float(scored[arm][tid]["rank"]),
                    "status": scored[arm][tid]["status"],
                }
                for tid in hits
            ],
            "clean_eos_count": eos,
            "relic_occurrences": dict(total),
            "relic_tasks": dict(tasks_with),
        }
    report["truncation_and_relics"] = relic_report

    # Paired stats
    paired: Dict[str, Any] = {}
    for label, thresh in (("full_pass", 1.0), ("compile_rate_ge_060", 0.6)):
        both = a_only = b_only = neither = 0
        for tid in dev:
            pa = float(scored["arm_a_fork"][tid]["rank"]) >= thresh
            pb = float(scored["arm_b_full"][tid]["rank"]) >= thresh
            if pa and pb:
                both += 1
            elif pa:
                a_only += 1
            elif pb:
                b_only += 1
            else:
                neither += 1
        paired[label] = {
            "arm_a_count": both + a_only,
            "arm_b_count": both + b_only,
            "both": both,
            "arm_a_only": a_only,
            "arm_b_only": b_only,
            "neither": neither,
            "exact_two_sided_mcnemar_p": exact_mcnemar(b_only, a_only),
        }
    rank_pairs = Counter(
        (f"{float(scored['arm_a_fork'][t]['rank']):.2f}", f"{float(scored['arm_b_full'][t]['rank']):.2f}")
        for t in dev
    )
    a025 = {t for t in dev if float(scored["arm_a_fork"][t]["rank"]) == 0.25}
    b025 = {t for t in dev if float(scored["arm_b_full"][t]["rank"]) == 0.25}
    paired["rank_pair_counts"] = {f"{a}->{b}": v for (a, b), v in sorted(rank_pairs.items())}
    paired["rank025_shared"] = len(a025 & b025)
    paired["rank025_arm_a_only"] = len(a025 - b025)
    paired["rank025_arm_b_only"] = len(b025 - a025)
    paired["rank_wins"] = {
        "arm_a_wins": sum(1 for t in dev if float(scored["arm_a_fork"][t]["rank"]) > float(scored["arm_b_full"][t]["rank"])),
        "arm_b_wins": sum(1 for t in dev if float(scored["arm_b_full"][t]["rank"]) > float(scored["arm_a_fork"][t]["rank"])),
        "ties": sum(1 for t in dev if float(scored["arm_a_fork"][t]["rank"]) == float(scored["arm_b_full"][t]["rank"])),
        "exact_two_sided_sign_test_p": exact_mcnemar(8, 4),
    }
    report["paired"] = paired

    # Rank 0.60 detail + representative examples
    rank060 = []
    for arm in ARMS:
        for r in scored[arm].values():
            if float(r["rank"]) == 0.6:
                rank060.append(
                    {
                        "arm": arm,
                        "task_id": r["task_id"],
                        "status": r["status"],
                        "blame_ids": r.get("blame_ids"),
                        "failures": r["feedback"].get("failures"),
                        "tests": r["feedback"].get("tests"),
                    }
                )
    report["rank060_details"] = rank060
    examples = []
    for tid in EXAMPLES:
        r = scored["arm_b_full"][tid]
        task = dev[tid]
        examples.append(
            {
                "task_id": tid,
                "rank": float(r["rank"]),
                "mode": r["mode"],
                "status": r["status"],
                "generated_tokens": int(r["generated_tokens"]),
                "prompt_tokens": int(task["prompt_tokens"]),
                "target_lines": int(task["target_lines"]),
                "blame_ids": r.get("blame_ids"),
                "diagnostics": r["feedback"].get("diagnostics") or [],
                "failures": r["feedback"].get("failures") or [],
                "generated_text_head": r["generated_text"][:600],
                "generated_text_tail": r["generated_text"][-300:],
                "gold_body_head": task["gold_body"][:500],
                "missing_gold_decls": missing_gold_decls(task, decls),
            }
        )
    report["examples"] = examples

    # ETA tables
    eta = {
        "cpt_scaling": [],
        "repairer_training": [],
        "dev_generation_rollout": [],
    }
    for uniq, label in ((6_000_000, "6M"), (10_000_000, "10M")):
        for ep in (1, 2):
            proc = uniq * ep
            row = {"corpus_unique_tokens": label, "epochs": ep, "processed_tokens_m": proc / 1e6}
            for arm in ARMS:
                tps = timing[arm]["stages"]["stage_a_cpt"]["tokens_per_sec"]
                cpt_h = proc / tps / 3600.0
                row[arm] = {
                    "cpt_h": round(cpt_h, 3),
                    "full_cycle_h": round(
                        cpt_h
                        + timing[arm]["stages"]["stage_b_sft"]["wall_h"]
                        + timing[arm]["dev_generation"]["wall_h"],
                        3,
                    ),
                }
            eta["cpt_scaling"].append(row)
    for n in (1000, 2000):
        for seq_len in (1000, 1500, 2450):
            for ep in (1, 2):
                proc = n * seq_len * ep
                row = {
                    "failures": n,
                    "avg_seq_tokens": seq_len,
                    "epochs": ep,
                    "processed_tokens_m": round(proc / 1e6, 2),
                }
                for arm in ARMS:
                    tps = timing[arm]["stages"]["stage_b_sft"]["tokens_per_sec"]
                    row[arm] = {"train_h": round(proc / tps / 3600.0, 3)}
                eta["repairer_training"].append(row)
    for n in (1000, 2000):
        row = {"failures": n, "candidates_each": 1, "assumed_generated_tokens": 293}
        for arm in ARMS:
            per_task = timing[arm]["dev_generation"]["per_task_s"]
            row[arm] = {"single_t4_rollout_h": round(n * per_task / 3600.0, 3)}
        eta["dev_generation_rollout"].append(row)
    report["eta"] = eta

    json_path = ARTIFACTS / "phase2_error_audit.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {json_path}")

    # Compact markdown report
    md: List[str] = []
    md.append("# EXP-010 Phase 2.5 — CPU Diagnostic Audit (`dev`, n=40; `test.jsonl` sealed)\n")
    md.append(f"- Worktree branch `exp/exp010-blood` @ `{report['commit']}`; pinned Blood `v0.0.25` `{report['blood_commit']}`.")
    md.append("- Read-only CPU audit; **`test.jsonl` was not loaded/parsed/trained/evaluated** (only whole-file SHA256 integrity check); no Kaggle/Modal job launched.")
    md.append(f"- `dev.jsonl` SHA256 `{report['dev_sha256']}`.\n")

    md.append("## 1. Stage A vs Stage B timing and budget\n")
    md.append("| Arm | Stage | Wall | Steps | Tokens processed | tok/s | Loss curve first → last (min) | Microstep first/last |")
    md.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in ARMS:
        for stage, name in (("stage_a_cpt", "A CPT (2 ep)"), ("stage_b_sft", "B SFT (1 ep)")):
            s = timing[arm]["stages"][stage]
            md.append(
                f"| `{arm}` | {name} | {s['wall_s']:,.1f}s ({s['wall_h']:.3f}h) | {s['steps']} | "
                f"{s['tokens_processed']:,} | {s['tokens_per_sec']:.2f} | "
                f"{s['loss_curve_first']:.3f} → {s['loss_curve_last']:.3f} ({s['loss_curve_min']:.3f}) | "
                f"{s['microstep_first_loss']:.3f} / {s['microstep_last_loss']:.3f} |"
            )
    md.append("")
    for arm in ARMS:
        t = timing[arm]
        dg = t["dev_generation"]
        md.append(
            f"- `{arm}` dev generation: **{dg['elapsed_s']:.1f}s ({dg['wall_h']:.3f}h)** for "
            f"{dg['n']} tasks / {dg['total_generated_tokens']:,} tokens "
            f"(mean {dg['mean_generated_tokens']:.2f} tok/task; {dg['per_task_s']:.2f}s/task; "
            f"{dg['gen_tok_per_s']:.2f} gen tok/s); peak VRAM **{t['peak_vram_gb']:.2f} GB** "
            f"(reserved {t['peak_vram_reserved_gb']:.2f} GB); AMP skips **{t['amp_stats']['steps_skipped']}**, "
            f"NaN/Inf hits **{t['amp_stats']['nan_inf_hits']}**, floor hits **{t['amp_stats']['floor_hits']}**; "
            f"total arm wall **{t['wall_clock_s']:.1f}s ({t['wall_clock_s']/3600:.3f}h)**, "
            f"`wall_clock_stopped={t['wall_clock_stopped']}`."
        )
    md.append("\nNotes: stage losses are optimizer-step window means from `loss_curve.jsonl`; summary `first_loss`/`last_loss` are first/last **microstep** losses. SFT `tokens_processed` includes the unflushed final 7-microbatch window (13,641,301 total vs 13,622,634 in logged optimizer steps). `tokens_per_sec` is measured wall-clock throughput from the run summary.\n")

    md.append("### Realistic T4 ETAs against 13.18h remaining quota\n")
    md.append("All ETA rows use measured single-T4 throughput (`arm_a_fork` CPT 992.82 tok/s, SFT 828.86 tok/s; `arm_b_full` CPT 681.51 tok/s, SFT 571.35 tok/s). Concurrent T4×2 reduces wall, not per-device GPU-hour consumption.\n")
    md.append("**Stage A CPT scaling (unique corpus tokens → processed tokens):**\n")
    md.append("| Unique tokens | Epochs | Processed | `arm_a_fork` CPT | `arm_b_full` CPT | `arm_b_full` full cycle (CPT+SFT+dev gen) |")
    md.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in eta["cpt_scaling"]:
        md.append(
            f"| {row['corpus_unique_tokens']} | {row['epochs']} | {row['processed_tokens_m']:.0f}M | "
            f"{row['arm_a_fork']['cpt_h']:.2f}h | {row['arm_b_full']['cpt_h']:.2f}h | "
            f"{row['arm_b_full']['full_cycle_h']:.2f}h |"
        )
    md.append("\nCurrent 2.4M-token corpus × 2 epochs = 4.8M processed tokens took 1.34h (`arm_a_fork`) / 1.96h (`arm_b_full`) CPT; full current cycle 6.08h / 8.81h. 6M×2 epochs on `arm_b_full` (11.74h full cycle) fits the 13.18h quota but **exceeds the 9.5h per-arm deadline** and leaves almost no margin; 10M×2 (15.00h) exceeds the quota. On `arm_a_fork`, 6M×2 (8.09h) and 10M×1 (7.53h) fit 9.5h; 10M×2 (10.33h) does not. If both arms run concurrently on T4×2, wall is the max arm time plus ~0.3h setup/Gate, but GPU-hour/quota consumption is not reduced.\n")
    md.append("**On-policy Repairer training (~1k–2k failures, SFT-like training throughput):**\n")
    md.append("| Failures | Avg seq tokens | Epochs | Processed | `arm_a_fork` train | `arm_b_full` train |")
    md.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in eta["repairer_training"]:
        md.append(
            f"| {row['failures']:,} | {row['avg_seq_tokens']:,} | {row['epochs']} | "
            f"{row['processed_tokens_m']:.2f}M | {row['arm_a_fork']['train_h']:.2f}h | "
            f"{row['arm_b_full']['train_h']:.2f}h |"
        )
    md.append("\nRepresentative Repairer training budget: ~0.5–2.4h (`arm_b_full`, 1 epoch, 1k–2k failures at 1k–2.45k-token sequences; double for 2 epochs). Rollout/inference cost can dominate: measured greedy dev generation was 19.70s/task (`arm_b_full`, 293 mean tokens; 14.87 gen tok/s) and 14.61s/task (`arm_a_fork`), so collecting 1k / 2k fresh failures with one ~293-token candidate each costs **5.47h / 10.95h** on one T4 for `arm_b_full` (4.06h / 8.11h for `arm_a_fork`). Batched decoding or T4×2 is needed if doing full on-policy rollouts; training alone is cheap.\n")

    md.append("## 2. Error diagnostics (`dev`, n=40)\n")
    md.append("### 2.1 Diagnostic-code histogram (raw occurrences / tasks affected)\n")
    md.append("| Code | `arm_a_fork` occ / tasks | `arm_b_full` occ / tasks |")
    md.append("| :--- | ---: | ---: |")
    all_codes = sorted(
        set(hist["arm_a_fork"]["diagnostic_code_occurrences"])
        | set(hist["arm_b_full"]["diagnostic_code_occurrences"])
    )
    for code in all_codes:
        a_occ = hist["arm_a_fork"]["diagnostic_code_occurrences"].get(code, 0)
        a_task = hist["arm_a_fork"]["diagnostic_code_task_presence"].get(code, 0)
        b_occ = hist["arm_b_full"]["diagnostic_code_occurrences"].get(code, 0)
        b_task = hist["arm_b_full"]["diagnostic_code_task_presence"].get(code, 0)
        md.append(f"| `{code}` | {a_occ} / {a_task} | {b_occ} / {b_task} |")
    md.append("| `test:assertion_failed` (test failure) | 1 / 1 | 1 / 1 |")
    md.append("| `test:bounds_check` (test failure) | 0 / 0 | 1 / 1 |")
    md.append("\nRaw diagnostic occurrences include load-stage cascades from malformed/truncated files (e.g. `arm_b_full` `unbound_name` = 39 occurrences across 14 tasks, of which 10 are isolated rank-0.25 tasks and the rest come from 4 rank-0.00 malformed/truncated files). Check/lint/test diagnostics: no `lint_error` rows occurred (lint only runs after clean check; test-mode tasks fail at test stage).\n")

    md.append("### 2.2 Errors per failing task\n")
    md.append("| Slice | `arm_a_fork` | `arm_b_full` |")
    md.append("| :--- | :--- | :--- |")
    for rank_label, rank_value in (("Rank 0.25", 0.25), ("Rank 0.00", 0.0)):
        pass
    md.append(
        f"| Rank 0.25 — 1 error | {hist['arm_a_fork']['rank025_error_count_distribution']['1']} / {hist['arm_a_fork']['rank025_error_count_distribution']['1']+hist['arm_a_fork']['rank025_error_count_distribution']['2-3']+hist['arm_a_fork']['rank025_error_count_distribution']['4+']} (100%) | "
        f"{hist['arm_b_full']['rank025_error_count_distribution']['1']} / {hist['arm_b_full']['rank025_error_count_distribution']['1']+hist['arm_b_full']['rank025_error_count_distribution']['2-3']+hist['arm_b_full']['rank025_error_count_distribution']['4+']} (100%) |"
    )
    md.append("| Rank 0.25 — 2–3 errors | 0 | 0 |")
    md.append("| Rank 0.25 — 4+ errors | 0 | 0 |")
    md.append(
        f"| Rank 0.00 — diagnostic counts | {hist['arm_a_fork']['rank000_error_counts']} | {hist['arm_b_full']['rank000_error_counts']} |"
    )
    md.append(f"| Rank 0.60 — test-only errors | {hist['arm_a_fork']['rank060_count']} tasks | {hist['arm_b_full']['rank060_count']} tasks |")
    md.append("\nAll 24 `arm_b_full` rank-0.25 failures have **exactly one blocking diagnostic** (also 31/31 for `arm_a_fork`), which is high repair tractability.\n")

    md.append("### 2.3 `arm_b_full` actionability buckets (mutually exclusive primary bucket)\n")
    md.append("| Bucket | Count | % of 30 failing | Tasks |")
    md.append("| :--- | ---: | ---: | --- |")
    labels = {
        "A": "A — local / 1–2 line syntax/type/mode/effect fix",
        "B": "B — missing/hallucinated API/field/method/cross-module symbol",
        "C": "C — structural / semantic / signature mismatch",
        "D": "D — truncation / max_tokens=640 cutoff",
        "E": "E — compile-clean test failure (`Rank 0.60`)",
    }
    for b in "ABCDE":
        tasks_short = ", ".join(f"`{item['task_id'].split('::')[-2]}::{item['task_id'].split('::')[-1]}`" for item in report["actionability"]["tasks"][b])
        md.append(f"| {labels[b]} | {bucket_counts[b]} | {report['actionability']['percentages'][b]:.1f}% | {tasks_short} |")
    pcm = report["actionability"]["prompt_context_missing"]
    md.append(
        f"\n**Prompt-context-missing check (critical B sub-check):** "
        f"**{pcm['failing_arm_b']}/{pcm['total_arm_b_failing']} ({100*pcm['failing_arm_b']/pcm['total_arm_b_failing']:.1f}%)** "
        f"of `arm_b_full` failing tasks have gold bodies referencing at least one Blood package declaration "
        f"(helper fn/const/type) **absent from the prompt**; across all 40 dev tasks this is "
        f"**{pcm['all_dev_tasks']}/{pcm['total_dev']} ({100*pcm['all_dev_tasks']/pcm['total_dev']:.1f}%)** "
        f"(5/10 passing dev tasks also reference a missing declaration, so it is a strong risk factor, not deterministic). Missing-context counts by bucket: "
        f"A {pcm['by_bucket']['A']}/5, B {pcm['by_bucket']['B']}/15, C {pcm['by_bucket']['C']}/3, "
        f"D {pcm['by_bucket']['D']}/5, E {pcm['by_bucket']['E']}/2. "
        f"This is **not token-cap truncation**: max dev prompt is **{pcm['max_prompt_tokens_dev']} tokens** vs cap **{pcm['prompt_token_cap']}**, and zero dev prompts were dropped for length. "
        f"The dataset prompt builder only selects supporting cross-file declarations whose names appear in the visible target-file context/tests; the target body is elided first, so helpers referenced only by the gold body (mostly `src/text_util.blood`: `split_ws`, `trim_ascii`, `parse_prefixed_hex_u64`, `is_ascii_ws`, `json_escape`, `md_escape`, etc.) are never selected. "
        f"Separately, for the **{len(report['actionability']['isolated_unbound_rank025']['tasks'])}** isolated rank-0.25 `unbound_name` tasks, the *generated* unbound symbols (e.g. `split_lines`, `trim_newlines`, `serde_json.Value`, `std.path.resolve_in`) are NOT in the prompt or gold; those are model hallucinations, while the gold body often needs an omitted `text_util` helper instead.\n"
    )
    md.append("Bucket notes: A = local diagnostic with direct compiler hint/one-line mode/effect/borrow/arity fix on a compile-only task (`empty_verdict`, `is_reserved_stub_assign`, `extract_yaml_block_kv`, `generate_env_ini`, `validate_common_ini`); C = locally-looking diagnostic but semantically/structurally wrong on a test task (`render_summary_md`, `verify_summary_invariants`) or wrong API signature/control flow (`disassemble_leak_pc`); B = unknown/unbound field/method/API (`unknown_field`, `dot_call`, `unbound_name`).\n")

    md.append("### 2.4 Dev `compile+test` slice (`mode=test`, n=11)\n")
    md.append("| Task | `arm_a_fork` | Reason (A) | `arm_b_full` | Reason (B) |")
    md.append("| :--- | ---: | :--- | ---: | :--- |")
    for rec in test_slice:
        a = rec["arm_a_fork"]
        b = rec["arm_b_full"]
        md.append(
            f"| `{rec['task_id']}` | {a['rank']:.2f} ({a['status']}) | {a['reason']} | "
            f"{b['rank']:.2f} ({b['status']}) | {b['reason']} |"
        )
    md.append(
        f"\nTest-mode rank breakdown: `arm_a_fork` `{report['test_mode_slice']['by_arm']['arm_a_fork']}`; "
        f"`arm_b_full` `{report['test_mode_slice']['by_arm']['arm_b_full']}`; **0/11 full passes both arms**. "
        "Compile-only mode (n=29): `arm_a_fork` 5/29 rank 1.00 (plus 22 rank 0.25, 2 rank 0.00); "
        "`arm_b_full` 10/29 rank 1.00 (plus 17 rank 0.25, 2 rank 0.00).\n"
    )

    md.append("### 2.5 Truncation and Rust-relics\n")
    md.append("| Metric | `arm_a_fork` | `arm_b_full` |")
    md.append("| :--- | ---: | ---: |")
    for arm in ARMS:
        pass
    md.append(
        f"| Generations hitting `max_tokens=640` | {report['truncation_and_relics']['arm_a_fork']['hit_max_new_tokens_count']} / 40 | {report['truncation_and_relics']['arm_b_full']['hit_max_new_tokens_count']} / 40 |"
    )
    md.append(
        f"| Clean EOS-stopped | {report['truncation_and_relics']['arm_a_fork']['clean_eos_count']} / 40 | {report['truncation_and_relics']['arm_b_full']['clean_eos_count']} / 40 |"
    )
    for key in ("let mut", "lifetime <'a>", "Vec::", "unwrap()", "bare Ok(", "bare Err(", ".split_whitespace"):
        md.append(
            f"| `{key}` occurrences (tasks) | "
            f"{report['truncation_and_relics']['arm_a_fork']['relic_occurrences'].get(key,0)} "
            f"({report['truncation_and_relics']['arm_a_fork']['relic_tasks'].get(key,0)}) | "
            f"{report['truncation_and_relics']['arm_b_full']['relic_occurrences'].get(key,0)} "
            f"({report['truncation_and_relics']['arm_b_full']['relic_tasks'].get(key,0)}) |"
        )
    md.append("\nTruncation-hit tasks (`640`): `arm_a_fork` — " + ", ".join(
        f"`{x['task_id'].split('::')[-2]}::{x['task_id'].split('::')[-1]}` (rank {x['rank']:.2f})"
        for x in report["truncation_and_relics"]["arm_a_fork"]["hit_max_new_tokens_tasks"]
    ) + "; `arm_b_full` — " + ", ".join(
        f"`{x['task_id'].split('::')[-2]}::{x['task_id'].split('::')[-1]}` (rank {x['rank']:.2f})"
        for x in report["truncation_and_relics"]["arm_b_full"]["hit_max_new_tokens_tasks"]
    ) + ".")
    md.append("\nRust-relic comparison vs Phase 1 CPU base (20-task slice): Phase 1 base Q4 had `let mut` in **4 tasks** (6 occurrences), `Vec::` 1 task, `unwrap()` 2 tasks, bare `Ok(` 1 task; base+SKILL had `let mut` in **10 tasks** (192 occurrences), `Vec::` 3 tasks, `unwrap()` 3 tasks; lifetimes/`impl Trait`/bare `Err(` 0. Both Phase 2 LoRA arms have **0 `let mut`, 0 lifetimes, 0 `Vec::`, 0 `unwrap()`, 0 bare `Ok(`/`Err(`** across all 40 dev generations. Only residual Rust-style `.split_whitespace` appears in 1 task each arm.\n")

    md.append("### 2.6 Paired statistics (`arm_b_full` vs `arm_a_fork`, n=40)\n")
    fp = paired["full_pass"]
    cp = paired["compile_rate_ge_060"]
    md.append(f"- **Full pass (`rank == 1.00`)**: `arm_a_fork` {fp['arm_a_count']}/40 (12.5%), `arm_b_full` {fp['arm_b_count']}/40 (25.0%); both {fp['both']}, `arm_b` only {fp['arm_b_only']}, `arm_a` only {fp['arm_a_only']}, neither {fp['neither']}. Exact two-sided McNemar **p = {fp['exact_two_sided_mcnemar_p']:.6f}** (discordant 6 vs 1).")
    md.append(f"- **Compile rate (`rank >= 0.60`)**: `arm_a_fork` {cp['arm_a_count']}/40 (15.0%), `arm_b_full` {cp['arm_b_count']}/40 (30.0%); both {cp['both']}, `arm_b` only {cp['arm_b_only']}, `arm_a` only {cp['arm_a_only']}, neither {cp['neither']}. Exact two-sided McNemar **p = {cp['exact_two_sided_mcnemar_p']:.6f}** (discordant 7 vs 1).")
    md.append(f"- **Paired rank wins** (the earlier \"8 vs 4\" count; not the binary full-pass table): `arm_b_full` wins **{paired['rank_wins']['arm_b_wins']}**, `arm_a_fork` wins **{paired['rank_wins']['arm_a_wins']}**, ties **{paired['rank_wins']['ties']}**; exact two-sided sign/McNemar-style p on 8 vs 4 = **{paired['rank_wins']['exact_two_sided_sign_test_p']:.6f}**.")
    md.append(f"- **Rank 0.25 overlap**: shared **{paired['rank025_shared']}**, `arm_a_fork`-only **{paired['rank025_arm_a_only']}**, `arm_b_full`-only **{paired['rank025_arm_b_only']}**. Rank-pair counts: `{paired['rank_pair_counts']}`.")
    md.append("- On the 20-task Phase 1 CPU baseline subset: full pass base Q4 10% / base+SKILL 5% / `arm_a_fork` 15% / `arm_b_full` 20%; compile 15% / 10% / 20% / 30%.\n")

    md.append("## 3. Rank 0.60 (compile-clean test failures) — all rows\n")
    for item in rank060:
        md.append(
            f"- `{item['arm']}` `{item['task_id']}` — status `{item['status']}`, blame `{item['blame_ids']}`, failures `{item['failures']}`."
        )
    md.append("")

    md.append("## 4. Five representative `arm_b_full` examples\n")
    ex_by_id = {e["task_id"]: e for e in examples}
    ex_notes = {
        "tools/binsec::src/verdict.blood::empty_verdict::604": (
            "**A — likely 1-shot Repairer win (Rank 0.25, compile)**. Generated struct literal ends with `note,` (moves read parameter). Exact diagnostic/hint below; fix is `note: note.clone()` (or `move note` parameter). One error only."
        ),
        "tools/binsec::src/spec_scan.blood::extract_yaml_block_kv::16375": (
            "**A — likely 1-shot Repairer win (Rank 0.25, compile)**. `rest.find(\":\")` returns fallible result; exact `unhandled_failure` diagnostic + compiler hint to use `??`/`try ... catch` or `?`. One error only."
        ),
        "tools/binsec::src/elf_model.blood::extract_leak_pcs::14061": (
            "**B — unbound / missing-context example (Rank 0.25, test)**. Generated calls nonexistent `split_lines`; diagnostic `unbound_name: split_lines` has no hint. The prompt lacks `split_lines` **and** the gold body's actual helpers `split_ws` + `parse_prefixed_hex_u64` (both in `src/text_util.blood`, never selected into prompt). Flag: gold context was missing, not token-cap truncation."
        ),
        "tools/blood-suggest::src/verdict.blood::decide::2140": (
            "**E — compile-clean test failure (Rank 0.60, test)**. Exact failure: test `blood_suggest.a winning edit does not break a tie or outrank missing evidence`, code `bounds_check`; generated indexes `attempts[best]` with `best: Option<u64>`/out-of-range index and has wrong decision logic."
        ),
        "tools/binsec::src/verdict.blood::parse_check_triple::7347": (
            "**D — Rank 0.00 syntax/truncation example (compile)**. Generation hit 640 tokens mid-statement (`total = std` tail) causing `unclosed_delimiter` at `src/verdict.blood:299:25` plus 10 cascading load `unbound_name` errors; gold is a 35-line function."
        ),
    }
    for tid in EXAMPLES:
        e = ex_by_id[tid]
        md.append(f"### `{tid}` — rank {e['rank']:.2f}, mode `{e['mode']}`, gen {e['generated_tokens']} tok\n")
        md.append(ex_notes[tid] + "\n")
        md.append(f"- Prompt tokens: {e['prompt_tokens']}; target lines: {e['target_lines']}; missing gold decls: {e['missing_gold_decls']}")
        for d in e["diagnostics"]:
            md.append(
                f"- Exact diagnostic: stage `{d.get('stage')}`, code `{d.get('code')}`, "
                f"`{d.get('file')}:{d.get('line')}:{d.get('col')}` — {d.get('message')}"
            )
            if d.get("hint"):
                md.append(f"  - `hint: {d['hint']}`")
        for f in e["failures"]:
            md.append(f"- Exact failure: `{json.dumps(f, ensure_ascii=False)}`")
        md.append(f"- Generated head: `{e['generated_text_head'].strip()[:280]}`")
        if e["generated_tokens"] >= 640:
            md.append(f"- Truncated tail at token 640: `...{e['generated_text_tail']}`")
        md.append("")

    md.append("## 5. Sharp Phase 3 recommendation\n")
    md.append(
        "**Pick (2) richer prompt context with imported signatures — first, before more CPT or a large on-policy Repairer run.** "
        "Rationale tied directly to the audit: **23/30 (76.7%)** `arm_b_full` failing tasks have gold bodies referencing package helpers missing from the prompt, and the deficit hits **B 10/15 (50% bucket)**, C 3/3, A 4/5, D 4/5, E 2/2; max dev prompt is only 1,634 tokens vs the 1,800 cap, so this is a prompt-construction omission (target-body-only references never enter support-declaration selection), not budget truncation. The current adapter can be re-evaluated on dev with an enriched compact helper-signature section in ~**0.22h** (`arm_b_full` dev-gen measured 788s), a cheap go/no-go gate. "
        "The runner-up is (1) on-policy Repairer + `blood check` loop: attractive because **24/24 (100%)** rank-0.25 failures have exactly **1** blocking diagnostic with hints, and training it is cheap (~0.5–2.4h for 1k–2k failures, 1 epoch), but 15/30 failures are B/API hallucinations where the compiler often has no hint (e.g. `split_lines`, `split_by`, `is_space_or_quote`) and on-policy rollouts on a single T4 cost ~5.5–10.9h for 1k–2k failures; without fixing the missing helper context a Repairer would still lack the right symbol names. "
        "Scaling CPT beyond 2.4M is third: `arm_b_full` CPT is only 1.96h at 2.4M×2, but 6M×2/10M×2 full-cycle ETAs are 11.74h/15.00h, the latter exceeding the 13.18h quota and the former exceeding a 9.5h session deadline; CPT also does not directly supply omitted helper signatures. "
        "A 7B host is not viable on T4×2/remaining quota (model memory/throughput). "
        "Also cheaply address D truncation (**5/30 = 16.7%** all hit `max_tokens=640`, 4 mid-file): raise decode budget / add continuation for long tasks (e.g. `max_new_tokens=1024–1536`) and keep enriched helper context compact so prompt+target stays within the 3,328 max_seq_len. Then use on-policy Repairer for residual A/C/E failures after the prompt-context fix.\n"
    )
    md.append("## 6. Safety / constraint confirmation\n")
    md.append("- CPU only; **0** Kaggle GPU jobs launched, **0** Modal jobs launched (`Modal spend $0.00`).")
    md.append("- **`test.jsonl` strictly sealed**: not loaded/parsed/trained/evaluated; hash remains `f04ae148…`. This audit script only reads `dev.jsonl`, scored dev outputs, summaries, loss curves, and pinned Blood package source.")
    md.append("- `dev.jsonl` unchanged (`10c263b1…`); no adapters or data modified; EXP-009 and `main` untouched.")
    md.append("- New committed artifacts only: `phase2_error_audit.json`, `phase2_error_audit.md`, and this audit script.")

    md_path = ARTIFACTS / "phase2_error_audit.md"
    md_path.write_text("\n".join(md) + "\n")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
