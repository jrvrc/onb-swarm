#!/usr/bin/env python
"""Self-contained Kaggle T4x2 runner for EXP-010 Blood Phase 2.

Gate 0 (50-step arm_a_fork smoke on GPU 0) runs first and auto-aborts cleanly
on any failure.  A short arm_b_full throughput calibration measures exact GPU 1
tok/s, then both arms train concurrently in isolated subprocesses (one per GPU),
save Stage A/Stage B adapters, and generate raw greedy dev.jsonl predictions.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

SOURCE_COMMIT = "__SOURCE_COMMIT__"
KERNEL_SLUG = "jrvrc123/onb-swarm-exp010-blood-train"
DATASET_SLUG = "jrvrc123/onb-exp010-blood-ph2-corpus"
BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
GATE0_STEPS = 50
CALIB_B_STEPS = 10
CPT_EPOCHS_DEFAULT = 2
SFT_EPOCHS = 1
GRAD_ACCUM = 8
DEADLINE_HOURS = 9.5
TRIM_THRESHOLD_HOURS = 9.0
SFT_THROUGHPUT_FACTOR = 0.90
DEV_GEN_OVERHEAD_HOURS = 0.30
GATE_TIMEOUT_S = 5400
CALIB_TIMEOUT_S = 1800
FULL_TIMEOUT_S = int(11.0 * 3600)


def log(msg: str) -> None:
    print(f"[exp010-ph2] {msg}", flush=True)


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def find_data_dir() -> Path:
    env = os.environ.get("BLOOD_PH2_DATA_DIR")
    candidates: List[Path] = []
    if env:
        candidates.append(Path(env))
    if Path("/kaggle/input").is_dir():
        for root, dirs, files in os.walk("/kaggle/input"):
            depth = len(Path(root).relative_to("/kaggle/input").parts)
            if depth > 3:
                dirs[:] = []
                continue
            if (
                "phase2_source_manifest.json" in files
                and "phase2_train.py" in files
                and "train_syntax_cpt.jsonl" in files
            ):
                candidates.append(Path(root))
    for cand in candidates:
        if (cand / "phase2_train.py").is_file() and (
            cand / "train_syntax_cpt.jsonl"
        ).is_file():
            return cand
    raise RuntimeError(
        f"could not find EXP-010 dataset dir (uploaded {DATASET_SLUG}); "
        f"checked /kaggle/input and BLOOD_PH2_DATA_DIR={env!r}"
    )


def verify_dataset(data_dir: Path) -> Dict[str, Any]:
    manifest_path = data_dir / "phase2_source_manifest.json"
    manifest = read_json(manifest_path)
    if not manifest:
        raise RuntimeError(f"missing or invalid {manifest_path}")
    if str(manifest.get("source_commit")) != SOURCE_COMMIT:
        raise RuntimeError(
            f"commit mismatch runner={SOURCE_COMMIT} manifest={manifest.get('source_commit')}"
        )
    if (data_dir / "test.jsonl").exists() or (data_dir / "test.json").exists():
        raise RuntimeError("SEALED test.jsonl was uploaded to the dataset! refusing to run")
    files = manifest.get("uploaded_files") or {}
    verified: Dict[str, Any] = {}
    for name, info in files.items():
        path = data_dir / str(name)
        if not path.is_file():
            raise RuntimeError(f"missing uploaded file: {name}")
        actual = sha256_file(path)
        expected = str((info or {}).get("sha256") or "")
        if actual != expected:
            raise RuntimeError(f"hash mismatch for {name}: {actual} != {expected}")
        verified[name] = {
            "sha256": actual,
            "bytes": int(path.stat().st_size),
        }
    if "test.jsonl" in verified:
        raise RuntimeError("test.jsonl present in verified manifest; refusing")
    log(f"dataset verified bytes hashes ok ({len(verified)} files); test.jsonl absent")
    return {"manifest": manifest, "verified_files": verified}


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def run_logged_subprocess(
    *,
    cmd: List[str],
    log_path: Path,
    env: Mapping[str, str],
    timeout_s: float,
) -> Tuple[int, bool]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(
            f"\n=== {utc_now()} CMD {' '.join(cmd)} "
            f"CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')} ===\n"
        )
        fh.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=fh,
            stderr=subprocess.STDOUT,
            env=dict(env),
            cwd=str(Path(__file__).resolve().parent),
            start_new_session=True,
        )
        timed_out = False
        try:
            proc.wait(timeout=float(timeout_s))
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_group(proc)
            try:
                proc.wait(timeout=20)
            except Exception:
                pass
        fh.write(f"\n=== {utc_now()} EXIT rc={proc.returncode} timed_out={timed_out} ===\n")
        fh.flush()
    return int(proc.returncode if proc.returncode is not None else -1), timed_out


def run_parallel_arms(
    *,
    cmds: Mapping[str, List[str]],
    logs: Mapping[str, Path],
    env_by_arm: Mapping[str, Mapping[str, str]],
    timeout_s: float,
) -> Dict[str, Dict[str, Any]]:
    procs: Dict[str, subprocess.Popen] = {}
    handles: Dict[str, Any] = {}
    for arm, cmd in cmds.items():
        log_path = logs[arm]
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = log_path.open("a", encoding="utf-8")
        fh.write(
            f"\n=== {utc_now()} CMD {' '.join(cmd)} "
            f"CUDA_VISIBLE_DEVICES={env_by_arm[arm].get('CUDA_VISIBLE_DEVICES')} ===\n"
        )
        fh.flush()
        handles[arm] = fh
        procs[arm] = subprocess.Popen(
            cmd,
            stdout=fh,
            stderr=subprocess.STDOUT,
            env=dict(env_by_arm[arm]),
            cwd=str(Path(__file__).resolve().parent),
            start_new_session=True,
        )
    started = time.monotonic()
    last_beat = started
    timed_out = {arm: False for arm in procs}
    while any(p.poll() is None for p in procs.values()):
        now = time.monotonic()
        if now - started > timeout_s:
            for arm, proc in procs.items():
                if proc.poll() is None:
                    timed_out[arm] = True
                    _kill_group(proc)
            break
        if now - last_beat >= 300:
            statuses = {
                arm: ("running" if proc.poll() is None else f"rc={proc.returncode}")
                for arm, proc in procs.items()
            }
            log(f"heartbeat elapsed={now - started:.0f}s arms={statuses}")
            last_beat = now
        time.sleep(15)
    results: Dict[str, Dict[str, Any]] = {}
    for arm, proc in procs.items():
        try:
            proc.wait(timeout=20)
        except Exception:
            pass
        results[arm] = {
            "returncode": int(proc.returncode if proc.returncode is not None else -1),
            "timed_out": bool(timed_out[arm]),
            "log_path": str(logs[arm]),
        }
        fh = handles[arm]
        fh.write(
            f"\n=== {utc_now()} EXIT rc={proc.returncode} timed_out={timed_out[arm]} ===\n"
        )
        fh.close()
    return results


def _strip_gate_result(gate: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not gate:
        return gate
    out = dict(gate)
    # Loss list can be long-ish; keep compact summary + first/last values.
    if isinstance(out.get("stage_result"), dict):
        sr = dict(out["stage_result"])
        losses = sr.get("losses")
        if isinstance(losses, list):
            sr["losses_count"] = len(losses)
            sr["losses_head"] = losses[:5]
            sr["losses_tail"] = losses[-5:]
            sr.pop("losses", None)
        out["stage_result"] = sr
    return out


def main() -> int:
    started = time.monotonic()
    out_dir = Path(os.environ.get("BLOOD_PH2_OUT", "/kaggle/working/out"))
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log(f"source_commit={SOURCE_COMMIT} kernel={KERNEL_SLUG} out={out_dir}")

    summary: Dict[str, Any] = {
        "schema": "onb.blood_phase2.summary.v1",
        "source_commit": SOURCE_COMMIT,
        "kernel_slug": KERNEL_SLUG,
        "dataset_slug": DATASET_SLUG,
        "base_model": BASE_MODEL,
        "started_at": utc_now(),
        "finished_at": None,
        "status": "RUNNING",
        "modal_spend_usd": 0.0,
        "test_jsonl_uploaded": False,
        "gpu": {},
        "gate0": None,
        "calibration_b": None,
        "gate_decision": None,
        "arms": {},
        "artifacts": {},
    }
    summary_path = out_dir / "phase2_summary.json"

    try:
        import torch

        log(
            f"python={sys.version.split()[0]} torch={torch.__version__} "
            f"cuda_available={torch.cuda.is_available()} "
            f"device_count={torch.cuda.device_count() if torch.cuda.is_available() else 0}"
        )
        subprocess.run(["nvidia-smi"], check=False)
        gpu_names = []
        gpu_mem_mb = []
        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                gpu_names.append(str(torch.cuda.get_device_name(idx)))
                gpu_mem_mb.append(int(props.total_memory // (1024 * 1024)))
        summary["gpu"] = {
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
            "device_names": gpu_names,
            "device_memory_mb": gpu_mem_mb,
        }
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            summary["status"] = "ABORTED_ENV_NO_T4X2"
            summary["error"] = (
                f"expected 2 CUDA GPUs (T4 x2), got "
                f"{torch.cuda.device_count() if torch.cuda.is_available() else 0}"
            )
            log(summary["error"])
            return 1

        # The Kaggle Python 3.13 image ships torchao 0.10.0 which PEFT 0.21
        # rejects as incompatible (>0.16 required) during LoRA dispatch.  It is
        # not used by this unquantized LoRA run, so remove the optional package
        # before launching any subprocess (phase2_train has a defensive patch
        # too in case uninstall is unavailable).
        try:
            from importlib import metadata as importlib_metadata

            torchao_version = importlib_metadata.version("torchao")
        except Exception:
            torchao_version = None
        if torchao_version:
            log(
                f"found optional torchao={torchao_version} incompatible with peft; "
                "uninstalling torchao (not needed for unquantized LoRA)"
            )
            rc = subprocess.run(
                [sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"],
                check=False,
            ).returncode
            summary.setdefault("env_fixes", []).append(
                {
                    "action": "pip_uninstall_torchao",
                    "version": str(torchao_version),
                    "returncode": int(rc),
                }
            )
            log(f"torchao uninstall rc={rc}")

        # Ensure PEFT is importable before launching any subprocess.
        try:
            import peft  # noqa: F401
        except Exception:
            log("peft missing; installing peft/safetensors via pip")
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", "peft>=0.13.0", "safetensors"]
            )
        import transformers

        log(
            f"transformers={transformers.__version__} "
            f"peft={__import__('peft').__version__}"
        )
        summary["gpu"]["transformers"] = transformers.__version__
        summary["gpu"]["peft"] = str(__import__("peft").__version__)

        data_dir = find_data_dir()
        log(f"data_dir={data_dir}")
        verification = verify_dataset(data_dir)
        summary["uploaded_files"] = verification["verified_files"]
        sys.path.insert(0, str(data_dir))
        import phase2_train as p2  # type: ignore

        if p2.SCHEMA != "onb.blood_phase2.v1":
            raise RuntimeError(f"unexpected phase2_train schema: {p2.SCHEMA}")
        token_counts_path = data_dir / "token_counts.json"
        if not token_counts_path.is_file():
            raise RuntimeError("missing token_counts.json in dataset")
        token_counts = json.loads(token_counts_path.read_text(encoding="utf-8"))
        summary["token_counts"] = token_counts

        base_env = os.environ.copy()
        base_env["PYTHONUNBUFFERED"] = "1"
        base_env["TOKENIZERS_PARALLELISM"] = "false"
        base_env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        base_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        def env_for_gpu(gpu_index: int) -> Dict[str, str]:
            env = dict(base_env)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
            return env

        train_script = str(data_dir / "phase2_train.py")
        gate_out = out_dir / "gate0"
        gate_log = logs_dir / "gate0.log"

        # ---- Automated Gate 0: 50-step arm_a_fork smoke on GPU 0 ----
        gate_cmd = [
            sys.executable,
            train_script,
            "--mode",
            "gate0",
            "--arm",
            "arm_a_fork",
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(gate_out),
            "--model",
            BASE_MODEL,
            "--steps",
            str(GATE0_STEPS),
            "--seed",
            "20261228",
            "--commit-sha",
            SOURCE_COMMIT,
            "--deadline-hours",
            str(DEADLINE_HOURS),
            "--grad-accum",
            str(GRAD_ACCUM),
        ]
        log(f"Gate 0: running {GATE0_STEPS}-step arm_a_fork smoke on GPU 0 ...")
        gate_rc, gate_timed_out = run_logged_subprocess(
            cmd=gate_cmd,
            log_path=gate_log,
            env=env_for_gpu(0),
            timeout_s=GATE_TIMEOUT_S,
        )
        gate_result = read_json(gate_out / "gate_result.json")
        gate_ok = bool(
            gate_rc == 0 and not gate_timed_out and gate_result and gate_result.get("status") == "ok"
        )
        summary["gate0"] = {
            "returncode": int(gate_rc),
            "timed_out": bool(gate_timed_out),
            "log_path": str(gate_log),
            "result": _strip_gate_result(gate_result),
        }
        if not gate_ok:
            reasons = []
            if gate_timed_out:
                reasons.append("timeout")
            if gate_rc != 0:
                reasons.append(f"rc={gate_rc}")
            if not gate_result:
                reasons.append("missing_gate_result")
            elif gate_result.get("status") != "ok":
                reasons.append("checks=" + ",".join(gate_result.get("failure_reasons") or ["failed"]))
            summary["status"] = "GATE0_FAILED"
            summary["error"] = "Gate 0 failed: " + "; ".join(reasons)
            log(summary["error"] + " -- auto-aborting before full training")
            return 1
        log(
            f"Gate 0 PASS: fp16={gate_result['dtypes']} "
            f"tok/s={gate_result['tokens_per_sec']:.1f} "
            f"peak_vram_gb={gate_result['peak_vram_gb']:.2f} "
            f"scope_ok={gate_result['scope_after']['scope_ok']} "
            f"idle_drift={gate_result['idle_drift_after']} "
            f"loss={gate_result['first_window_avg_loss']:.4f}->{gate_result['last_window_avg_loss']:.4f}"
        )

        # ---- Arm B throughput calibration on GPU 1 ----
        calib_out = out_dir / "gate0_b"
        calib_log = logs_dir / "calibration_b.log"
        calib_cmd = [
            sys.executable,
            train_script,
            "--mode",
            "calibrate",
            "--arm",
            "arm_b_full",
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(calib_out),
            "--model",
            BASE_MODEL,
            "--steps",
            str(CALIB_B_STEPS),
            "--seed",
            "20261228",
            "--commit-sha",
            SOURCE_COMMIT,
            "--deadline-hours",
            str(DEADLINE_HOURS),
            "--grad-accum",
            str(GRAD_ACCUM),
        ]
        log(f"Calibrating arm_b_full throughput ({CALIB_B_STEPS} steps on GPU 1) ...")
        calib_rc, calib_timed_out = run_logged_subprocess(
            cmd=calib_cmd,
            log_path=calib_log,
            env=env_for_gpu(1),
            timeout_s=CALIB_TIMEOUT_S,
        )
        calib_result = read_json(calib_out / "gate_result.json")
        calib_ok = bool(
            calib_rc == 0
            and not calib_timed_out
            and calib_result
            and calib_result.get("status") == "ok"
        )
        summary["calibration_b"] = {
            "returncode": int(calib_rc),
            "timed_out": bool(calib_timed_out),
            "log_path": str(calib_log),
            "result": _strip_gate_result(calib_result),
        }
        if not calib_ok:
            summary["status"] = "CALIBRATION_B_FAILED"
            summary["error"] = "arm_b_full calibration failed"
            log(summary["error"] + " -- auto-aborting")
            return 1
        log(
            f"Calibration B PASS: tok/s={calib_result['tokens_per_sec']:.1f} "
            f"peak_vram_gb={calib_result['peak_vram_gb']:.2f} "
            f"scope_ok={calib_result['scope_after']['scope_ok']}"
        )

        # ---- Projection and CPT epoch trimming ----
        cpt_tokens_epoch = int(token_counts["cpt"]["total_tokens_per_epoch"])
        sft_tokens = int(token_counts["sft"]["total_tokens"])
        tok_s_a = float(gate_result["tokens_per_sec"])
        tok_s_b = float(calib_result["tokens_per_sec"])

        def project_hours(epochs: int, tok_s: float) -> Dict[str, float]:
            cpt_h = float(epochs * cpt_tokens_epoch) / (tok_s * 3600.0)
            sft_h = float(sft_tokens) / (tok_s * SFT_THROUGHPUT_FACTOR * 3600.0)
            total = cpt_h + sft_h + DEV_GEN_OVERHEAD_HOURS
            return {
                "cpt_hours": round(cpt_h, 4),
                "sft_hours": round(sft_h, 4),
                "dev_gen_overhead_hours": DEV_GEN_OVERHEAD_HOURS,
                "total_hours": round(total, 4),
            }

        proj_a_2 = project_hours(CPT_EPOCHS_DEFAULT, tok_s_a)
        proj_b_2 = project_hours(CPT_EPOCHS_DEFAULT, tok_s_b)
        projected_2 = max(proj_a_2["total_hours"], proj_b_2["total_hours"])
        cpt_epochs = CPT_EPOCHS_DEFAULT
        trimmed = False
        if projected_2 > TRIM_THRESHOLD_HOURS:
            cpt_epochs = 1
            trimmed = True
        proj_a = project_hours(cpt_epochs, tok_s_a)
        proj_b = project_hours(cpt_epochs, tok_s_b)
        projected = max(proj_a["total_hours"], proj_b["total_hours"])
        decision = {
            "cpt_epochs_default": CPT_EPOCHS_DEFAULT,
            "cpt_epochs": int(cpt_epochs),
            "sft_epochs": SFT_EPOCHS,
            "cpt_epochs_trimmed_from_2_to_1": bool(trimmed),
            "trim_threshold_hours": TRIM_THRESHOLD_HOURS,
            "sft_throughput_factor": SFT_THROUGHPUT_FACTOR,
            "dev_gen_overhead_hours": DEV_GEN_OVERHEAD_HOURS,
            "tokens_per_sec": {"arm_a_fork": tok_s_a, "arm_b_full": tok_s_b},
            "token_counts": {
                "cpt_per_epoch": cpt_tokens_epoch,
                "sft_total": sft_tokens,
            },
            "projection_2_epochs": {
                "arm_a_fork": proj_a_2,
                "arm_b_full": proj_b_2,
                "max_total_hours": projected_2,
                "over_9h_threshold": bool(projected_2 > TRIM_THRESHOLD_HOURS),
            },
            "projection_selected": {
                "arm_a_fork": proj_a,
                "arm_b_full": proj_b,
                "max_total_hours": projected,
            },
        }
        summary["gate_decision"] = decision
        write_json(out_dir / "gate_decision.json", decision)
        if trimmed:
            log(
                f"PROJECTED TOTAL {projected_2:.2f}h > {TRIM_THRESHOLD_HOURS:.1f}h: "
                f"trimming Stage A CPT from 2 epochs -> 1 epoch; new projected total {projected:.2f}h"
            )
        else:
            log(
                f"Projected total runtime {projected:.2f}h <= {TRIM_THRESHOLD_HOURS:.1f}h; "
                f"keeping Stage A CPT at {cpt_epochs} epochs"
            )
        log(
            f"Projection selected: arm_a_fork={proj_a['total_hours']:.2f}h "
            f"arm_b_full={proj_b['total_hours']:.2f}h "
            f"(tok/s A={tok_s_a:.1f} B={tok_s_b:.1f}, peak_vram A={gate_result['peak_vram_gb']:.2f}GB "
            f"B={calib_result['peak_vram_gb']:.2f}GB)"
        )

        # ---- Parallel full training: one subprocess per GPU ----
        cmds: Dict[str, List[str]] = {}
        envs: Dict[str, Dict[str, str]] = {}
        logs: Dict[str, Path] = {}
        for arm, gpu_index in (("arm_a_fork", 0), ("arm_b_full", 1)):
            arm_out = out_dir / arm
            cmds[arm] = [
                sys.executable,
                train_script,
                "--mode",
                "train",
                "--arm",
                arm,
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(arm_out),
                "--model",
                BASE_MODEL,
                "--cpt-epochs",
                str(cpt_epochs),
                "--seed",
                "20261228",
                "--commit-sha",
                SOURCE_COMMIT,
                "--deadline-hours",
                str(DEADLINE_HOURS),
                "--grad-accum",
                str(GRAD_ACCUM),
                "--max-seq-len",
                str(p2.CPT_MAX_SEQ_LEN),
            ]
            envs[arm] = env_for_gpu(gpu_index)
            logs[arm] = logs_dir / f"{arm}.log"
        log(
            f"Starting parallel training: arm_a_fork GPU0, arm_b_full GPU1, "
            f"CPT epochs={cpt_epochs}, SFT epochs=1, graceful deadline={DEADLINE_HOURS}h/arm"
        )
        proc_results = run_parallel_arms(
            cmds=cmds,
            logs=logs,
            env_by_arm=envs,
            timeout_s=FULL_TIMEOUT_S,
        )

        # ---- Aggregate arm results/artifacts ----
        all_ok = True
        for arm in ("arm_a_fork", "arm_b_full"):
            arm_out = out_dir / arm
            arm_result = read_json(arm_out / "train_result.json")
            proc_info = proc_results.get(arm, {})
            arm_entry: Dict[str, Any] = {
                "returncode": int(proc_info.get("returncode", -1)),
                "timed_out": bool(proc_info.get("timed_out", False)),
                "log_path": str(logs[arm]),
                "train_result_path": str(arm_out / "train_result.json"),
            }
            if arm_result:
                arm_entry.update(
                    {
                        "status": arm_result.get("status", "missing_status"),
                        "error": arm_result.get("error"),
                        "wall_clock_s": arm_result.get("wall_clock_s"),
                        "setup_and_train_wall_s": arm_result.get("setup_and_train_wall_s"),
                        "wall_clock_stopped": bool(arm_result.get("wall_clock_stopped")),
                        "trainable_params": arm_result.get("trainable_params"),
                        "lora": arm_result.get("lora"),
                        "scope_ok": bool(
                            (arm_result.get("scope") or {}).get("scope_ok", False)
                        ),
                        "scope_out_of_scope_params": int(
                            (arm_result.get("scope") or {}).get("out_of_scope_params", -1)
                        ),
                        "idle_drift": arm_result.get("idle_drift"),
                        "dtypes": arm_result.get("dtypes"),
                        "autocast_dtype": arm_result.get("autocast_dtype"),
                        "amp_stats": arm_result.get("amp_stats"),
                        "peak_vram_gb": arm_result.get("peak_vram_gb"),
                        "peak_vram_reserved_gb": arm_result.get("peak_vram_reserved_gb"),
                        "cpt_data_meta": arm_result.get("cpt_data_meta"),
                        "sft_data_meta": arm_result.get("sft_data_meta"),
                        "final_stage": arm_result.get("final_stage"),
                        "final_stage_dir": arm_result.get("final_stage_dir"),
                        "dev_generation": arm_result.get("dev_generation"),
                        "stages": {},
                    }
                )
                for stage_name, stage_info in (arm_result.get("stages") or {}).items():
                    stage_entry = {
                        "status": stage_info.get("status"),
                        "stage_dir": stage_info.get("stage_dir"),
                        "adapter_model_sha256": stage_info.get("adapter_model_sha256"),
                        "steps_completed": stage_info.get("steps_completed"),
                        "epochs_completed": stage_info.get("epochs_completed"),
                        "tokens_processed": stage_info.get("tokens_processed"),
                        "wall_s": stage_info.get("wall_s"),
                        "tokens_per_sec": stage_info.get("tokens_per_sec"),
                        "first_loss": stage_info.get("first_loss"),
                        "last_loss": stage_info.get("last_loss"),
                        "idle_drift": stage_info.get("idle_drift"),
                        "scope_ok": bool(
                            (stage_info.get("scope") or {}).get("scope_ok", False)
                        ),
                        "wall_clock_stopped": bool(
                            stage_info.get("wall_clock_stopped")
                        ),
                    }
                    stage_dir = Path(str(stage_info.get("stage_dir") or ""))
                    adapter = stage_dir / "adapter_model.safetensors"
                    stage_entry["adapter_exists"] = adapter.is_file()
                    stage_entry["adapter_bytes"] = int(adapter.stat().st_size) if adapter.is_file() else 0
                    stage_entry["manifest_exists"] = (stage_dir / "manifest.json").is_file()
                    stage_entry["train_config_exists"] = (stage_dir / "train_config.json").is_file()
                    stage_entry["loss_curve_exists"] = (stage_dir / "loss_curve.jsonl").is_file()
                    arm_entry["stages"][stage_name] = stage_entry
                preds_path = arm_out / "dev_preds.jsonl"
                if preds_path.is_file():
                    n_preds = sum(
                        1
                        for line in preds_path.read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    )
                    arm_entry["dev_preds"] = {
                        "path": str(preds_path),
                        "n": int(n_preds),
                        "sha256": sha256_file(preds_path),
                        "bytes": int(preds_path.stat().st_size),
                    }
                else:
                    arm_entry["dev_preds"] = {"path": str(preds_path), "n": 0, "missing": True}
                if arm_entry.get("status") not in ("completed", "wall_clock_stopped"):
                    all_ok = False
                if not arm_entry.get("scope_ok") or arm_entry.get("idle_drift") not in (0.0, 0, 0.0):
                    all_ok = False
                if arm_entry.get("dev_preds", {}).get("n", 0) != 40:
                    all_ok = False
            else:
                arm_entry["status"] = "missing_train_result"
                arm_entry["error"] = "train_result.json missing (subprocess crashed/killed)"
                all_ok = False
            summary["arms"][arm] = arm_entry
            log(
                f"arm {arm}: status={arm_entry.get('status')} rc={arm_entry.get('returncode')} "
                f"wall={arm_entry.get('wall_clock_s')} "
                f"dev_n={arm_entry.get('dev_preds', {}).get('n', 0)}"
            )

        both_wall_stopped = any(
            bool(summary["arms"].get(a, {}).get("wall_clock_stopped"))
            for a in ("arm_a_fork", "arm_b_full")
        )
        if all_ok:
            summary["status"] = (
                "COMPLETE_WITH_WALL_CLOCK_STOP" if both_wall_stopped else "COMPLETE"
            )
        else:
            summary["status"] = "PARTIAL"
        summary["artifacts"] = {
            "phase2_summary": str(summary_path),
            "gate_decision": str(out_dir / "gate_decision.json"),
            "gate0_dir": str(gate_out),
            "arm_a_fork_dir": str(out_dir / "arm_a_fork"),
            "arm_b_full_dir": str(out_dir / "arm_b_full"),
            "arm_a_fork_dev_preds": str(out_dir / "arm_a_fork" / "dev_preds.jsonl"),
            "arm_b_full_dev_preds": str(out_dir / "arm_b_full" / "dev_preds.jsonl"),
        }
        log(f"OVERALL STATUS: {summary['status']}")
        return 0 if all_ok else 1
    except Exception as exc:
        summary["status"] = "ERROR"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["traceback"] = traceback.format_exc()
        log(f"RUNNER ERROR: {summary['error']}")
        return 1
    finally:
        summary["finished_at"] = utc_now()
        summary["wall_clock_s"] = float(time.monotonic() - started)
        try:
            write_json(summary_path, summary)
            log(f"wrote {summary_path} status={summary.get('status')}")
        except Exception as exc:  # pragma: no cover
            print(f"[exp010-ph2] failed to write summary: {exc}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
