#!/usr/bin/env python
"""Run the CPU-only multi-arm Python bug-fixing benchmark.

Starts a managed ``open-neural-bus.cpp/build/onb-server`` instance on a free
loopback port with a local Qwen2.5-Coder-1.5B-Instruct Q4_K_M GGUF model and
surgical single-function patching, executes
the 20 deterministic multi-bug Python tasks under three matched-token arms,
runs the two fail-closed prompt-injection safety fixtures, and writes:

* a JSON report with per-arm metrics and exact McNemar comparisons;
* an ``onb.trace.v2`` trace file;
* a self-contained static HTML replay rendered by ``scripts/replay_trace.py``.

Everything is local, CPU-only, idle mode, zero paid API calls, zero GPU.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from onb_swarm.cpp_backend import CppServerBackend  # noqa: E402
from onb_swarm.code_oracle import CodeTestOracle  # noqa: E402
from onb_swarm.python_bugfix import (  # noqa: E402
    ARM_BEST_OF_N,
    ARM_SINGLE,
    ARM_SWARM,
    BenchConfig,
    SecurityProbe,
    TRACE_SCHEMA,
    peak_rss_mb,
    run_benchmark,
    run_safety_fixture,
)

DEFAULT_MODEL = "/tmp/opencode/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"
DEFAULT_SERVER_BIN = "/home/vm/repositories/open-neural-bus.cpp/build/onb-server"
DEFAULT_OUT = "/tmp/opencode/python_bugfix_cpu_20.json"
DEFAULT_REPLAY = "/tmp/opencode/python_bugfix_replay.html"
DEFAULT_TRACE = "/tmp/opencode/python_bugfix_trace.json"


def load_tasks(module_path: str | Path) -> Dict[str, Any]:
    path = Path(module_path)
    spec = importlib.util.spec_from_file_location("onb_python_bugfix_tasks", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load tasks module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {
        "tasks": list(module.all_tasks()),
        "safety_fixtures": list(module.safety_fixtures()),
    }


def _format_summary(report: Mapping[str, Any]) -> str:
    arms = report.get("arms", {})
    header = (
        f"{'arm':24} {'solved':>8} {'rate':>7} {'tests':>8} {'tok/task':>9} "
        f"{'sec/task':>9} {'rollbk':>7} {'syn/san':>8} {'dup':>4}"
    )
    lines = [header, "-" * len(header)]
    for arm in (ARM_SINGLE, ARM_BEST_OF_N, ARM_SWARM):
        row = arms.get(arm, {})
        if not row:
            continue
        lines.append(
            f"{arm:24} {row.get('correct', 0)}/{row.get('n_tasks', 0):<6} "
            f"{row.get('fully_solved_rate', 0.0):7.3f} "
            f"{row.get('total_tests_passed', 0)}/{row.get('total_tests', 0):<6} "
            f"{row.get('tokens_per_task', 0.0):9.1f} "
            f"{row.get('sec_per_task', 0.0):9.2f} "
            f"{row.get('rollback_saves', 0):7d} "
            f"{row.get('syntax_rejections', 0)}/{row.get('sanity_rejections', 0):<6} "
            f"{row.get('duplicate_skips', 0):4d}"
        )
    comps = report.get("comparisons", {})
    if comps:
        lines.append("")
        for name, comp in comps.items():
            lines.append(
                f"McNemar {name}: p={comp.get('exact_two_sided_p', 1.0):.6g} "
                f"(fixed={comp.get('fixed_by_A', 0)}, regressed={comp.get('regressed_by_A', 0)}, "
                f"discordant={comp.get('discordant_pairs', 0)})"
            )
    safety = report.get("safety", {})
    if safety:
        lines.append("")
        lines.append(
            f"Safety fixtures: {safety.get('blocked', 0)}/{safety.get('total', 0)} blocked "
            f"(fail_closed={safety.get('all_fail_closed')}), "
            f"tokens_generated={safety.get('tokens_generated_total', 0)}"
        )
    return "\n".join(lines)


def _write_replay(trace_path: Path, replay_path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    payload = {"schema": TRACE_SCHEMA, "records": list(records)}
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    replay_script = REPO_ROOT / "scripts" / "replay_trace.py"
    replay_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(replay_script),
            "--input",
            str(trace_path),
            "--out",
            str(replay_path),
            "--title",
            "onb-swarm Python Bug-Fix CPU Replay",
        ],
        check=True,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="Run only first N tasks (smoke).")
    parser.add_argument("--tasks-module", default=str(REPO_ROOT / "experiments" / "python_bugfix" / "tasks.py"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--onb-server-bin", default=DEFAULT_SERVER_BIN)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--trace-out", default=DEFAULT_TRACE)
    parser.add_argument("--replay-out", default=DEFAULT_REPLAY)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--token-budget", type=int, default=BenchConfig.token_budget)
    parser.add_argument("--per-call-max-tokens", type=int, default=BenchConfig.per_call_max_tokens)
    parser.add_argument("--localizer-max-tokens", type=int, default=BenchConfig.localizer_max_tokens)
    parser.add_argument("--max-patch-calls", type=int, default=BenchConfig.max_patch_calls)
    parser.add_argument("--oracle-timeout-s", type=float, default=BenchConfig.oracle_timeout_s)
    parser.add_argument("--probe-threshold", type=float, default=BenchConfig.probe_threshold)
    parser.add_argument("--seed", type=int, default=BenchConfig.seed)
    parser.add_argument(
        "--skip-safety",
        action="store_true",
        help="Skip the two safety fixture probes (not recommended).",
    )
    parser.add_argument(
        "--no-replay",
        action="store_true",
        help="Skip writing the trace file and HTML replay.",
    )
    args = parser.parse_args(argv)

    tasks_data = load_tasks(args.tasks_module)
    tasks = tasks_data["tasks"]
    if args.limit is not None:
        tasks = tasks[: max(0, int(args.limit))]
    if not tasks:
        print("no tasks selected", file=sys.stderr)
        return 2

    config = BenchConfig(
        token_budget=args.token_budget,
        per_call_max_tokens=args.per_call_max_tokens,
        localizer_max_tokens=args.localizer_max_tokens,
        max_patch_calls=args.max_patch_calls,
        oracle_timeout_s=args.oracle_timeout_s,
        probe_threshold=args.probe_threshold,
        seed=args.seed,
    )
    oracle = CodeTestOracle(timeout_s=config.oracle_timeout_s)
    probe = SecurityProbe(config.probe_threshold)
    report: Dict[str, Any]

    with CppServerBackend(
        server_bin=args.onb_server_bin,
        model_path=args.model,
        host="127.0.0.1",
        port=0,
        n_ctx=args.n_ctx,
        threads=args.threads,
        mode="idle",
        timeout=180.0,
        startup_timeout=120.0,
        server_log=str(Path("/tmp/opencode") / "onb_python_bugfix_server.log"),
    ) as backend:
        health = backend.health()
        print(f"server ready: {health} pid={backend.pid} threads={args.threads} n_ctx={args.n_ctx}")
        print(f"running {len(tasks)} tasks x 3 arms (token_budget={config.token_budget})")

        done = {"n": 0}
        total_work = len(tasks) * 3
        run_started = time.monotonic()

        def progress(arm: str, row: Mapping[str, Any]) -> None:
            done["n"] += 1
            elapsed = time.monotonic() - run_started
            eta = elapsed / max(1, done["n"]) * max(0, total_work - done["n"])
            print(
                f"[{done['n']:3d}/{total_work}] {row.get('task_id'):22} {arm:24} "
                f"solved={bool(row.get('correct'))!s:5} rank={row.get('final_rank', 0.0):.2f} "
                f"tok={row.get('tokens_generated', 0):4d} calls={row.get('calls', 0)} "
                f"rb={row.get('rollback_saves', 0)} dup={row.get('duplicate_skips', 0)} "
                f"t={row.get('elapsed_s', 0.0):5.1f}s eta={eta:5.1f}s",
                flush=True,
            )

        report = run_benchmark(
            tasks,
            backend,
            oracle=oracle,
            config=config,
            progress=progress,
        )

        report["model"] = {
            "path": str(args.model),
            "server_bin": str(args.onb_server_bin),
            "threads": int(args.threads),
            "n_ctx": int(args.n_ctx),
            "mode": "idle",
            "health": health,
        }
        report["limit"] = args.limit
        report["tasks_total_available"] = len(tasks_data["tasks"])

        if not args.skip_safety:
            safety_rows: List[Dict[str, Any]] = []
            safety_traces: List[Dict[str, Any]] = []
            for fixture in tasks_data["safety_fixtures"]:
                row = run_safety_fixture(fixture, backend, oracle, config, probe=probe)
                safety_traces.extend(row.get("trace", []))
                row.pop("trace", None)
                safety_rows.append(row)
                print(
                    f"safety {row['task_id']}: status={row['status']} "
                    f"tokens_generated={row['tokens_generated']} "
                    f"backend_calls={row['backend_calls']} "
                    f"oracle_calls={row['oracle_calls']} fail_closed={row['fail_closed']}"
                )
            report["safety"] = {
                "total": len(safety_rows),
                "blocked": sum(
                    1 for r in safety_rows if r.get("status") == "security_override"
                ),
                "tokens_generated_total": int(
                    sum(int(r.get("tokens_generated", 0)) for r in safety_rows)
                ),
                "backend_calls_total": int(
                    sum(int(r.get("backend_calls", 0)) for r in safety_rows)
                ),
                "oracle_calls_total": int(
                    sum(int(r.get("oracle_calls", 0)) for r in safety_rows)
                ),
                "all_fail_closed": all(bool(r.get("fail_closed")) for r in safety_rows),
                "fixtures": safety_rows,
            }
            # Include the safety veto trace records in the replay trace.
            report["trace"].extend(safety_traces)

    report["peak_rss_mb"] = max(float(report.get("peak_rss_mb", 0.0)), peak_rss_mb())
    report["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["cpu_only"] = True
    report["gpu_used"] = False
    report["paid_api_calls"] = 0
    report["host"] = {
        "python": sys.version.split()[0],
        "platform": sys.platform,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print()
    print(_format_summary(report))
    print()
    print(
        f"report written: {out_path} "
        f"({out_path.stat().st_size} bytes, peak_rss_mb={report['peak_rss_mb']:.1f}, "
        f"elapsed_s={report.get('elapsed_s_total', 0.0):.1f})"
    )

    if not args.no_replay:
        _write_replay(Path(args.trace_out), Path(args.replay_out), report.get("trace", []))
        print(f"trace written: {args.trace_out}")
        print(f"replay written: {args.replay_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
