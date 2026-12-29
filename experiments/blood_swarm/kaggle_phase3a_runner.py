#!/usr/bin/env python
"""Self-contained Kaggle T4x2 runner for EXP-010 Blood Phase 3a.

Zero training.  Verifies the sealed DEV-only dataset manifest (test.jsonl is
never uploaded/loaded), downloads + SHA256-verifies pinned Blood v0.0.25 and
runs a BloodOracle --engine vm preflight, then launches both arms concurrently
on GPU 0/1 using the exact saved Phase 2 Stage-B adapters:

* arm_a_fork (layers 14..27) on dev_rich_ctx.jsonl: greedy pass-1 + up to 2
  BloodOracle repair retries (T=0.3, rollback_on_regress).
* arm_b_full (layers 0..27) same.
* Optional fast control: arm_b_full on the original Phase 2 prompt with
  max_new_tokens=1024 only (no repair), if wall budget allows.

Hard wall-clock cap: 2.0h.  Modal spend: $0.00.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

SOURCE_COMMIT = "__SOURCE_COMMIT__"
KERNEL_SLUG = "jrvrc123/onb-swarm-exp010-phase3a-dev"
DATASET_SLUG = "jrvrc123/onb-exp010-blood-phase3a-ctx"
BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
BLOOD_RELEASE_URL = (
    "https://github.com/anomalyco/blood/releases/download/v0.0.25/"
    "blood-0.0.25-linux-x86_64.tar.gz"
)
BLOOD_TARBALL_SHA256 = "0c5e90877eda2a174500dbe02f37b35b0c5e771a7e60919b3eb42cb517fd7e84"
BLOOD_BIN_SHA256 = "1b4f8035447afe307ce1c48239579948ddab8b0014e09f44661e7eafd63192de"
EXPECTED_DEV_SHA256 = "10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2"
EXPECTED_ADAPTER_SHA = {
    "arm_a_fork": "3f0fdb48dd6f67af0af56038a9da62af697257e11f45e54dac7a1839354570b0",
    "arm_b_full": "99e84ac4d18781a6016ef9e33258f8016c1508a3a9332c5bd57a61ee91d488a4",
}
WALL_CLOCK_CAP_S = int(2.0 * 3600)
ARM_TIMEOUT_S = int(1.5 * 3600)
CONTROL_TIMEOUT_S = 1500
CONTROL_START_CUTOFF_S = int(1.35 * 3600)
MAX_NEW_TOKENS = 1024
HEARTBEAT_S = 60

HELLO_TEST = """namespace hello

pub fn add(a: u64, b: u64) -> u64 {
    a + b
}

test "adds" {
    assert add(2u64, 3u64) == 5u64
}
"""


def log(msg: str) -> None:
    print(f"[exp010-ph3a] {msg}", flush=True)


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
    env = os.environ.get("BLOOD_PH3_DATA_DIR")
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
                "phase3a_source_manifest.json" in files
                and "phase3a_eval.py" in files
                and "dev_rich_ctx.jsonl" in files
            ):
                candidates.append(Path(root))
    for cand in candidates:
        if (cand / "phase3a_eval.py").is_file() and (cand / "phase3a_source_manifest.json").is_file():
            return cand
    raise RuntimeError(
        f"could not find EXP-010 Phase 3a dataset dir (uploaded {DATASET_SLUG}); "
        f"checked /kaggle/input and BLOOD_PH3_DATA_DIR={env!r}"
    )


def verify_dataset(data_dir: Path, logical_root: Path) -> Dict[str, Any]:
    manifest_path = data_dir / "phase3a_source_manifest.json"
    manifest = read_json(manifest_path)
    if not manifest:
        raise RuntimeError(f"missing or invalid {manifest_path}")
    if str(manifest.get("source_commit")) != SOURCE_COMMIT:
        raise RuntimeError(
            f"commit mismatch runner={SOURCE_COMMIT} manifest={manifest.get('source_commit')}"
        )
    if manifest.get("test_jsonl_uploaded") is not False:
        raise RuntimeError("manifest does not assert test_jsonl_uploaded=False")
    for p in data_dir.rglob("*"):
        if p.is_file() and p.name in ("test.jsonl", "test.json"):
            raise RuntimeError(f"SEALED test file present in dataset: {p}")
    files = manifest.get("uploaded_files") or {}
    verified: Dict[str, Any] = {}
    if logical_root.exists():
        shutil.rmtree(logical_root)
    logical_root.mkdir(parents=True, exist_ok=True)
    for name, info in files.items():
        logical_name = str(name)
        if (
            logical_name.startswith("/")
            or ".." in Path(logical_name).parts
            or logical_name in ("test.jsonl", "test.json")
        ):
            raise RuntimeError(f"unsafe logical dataset path: {logical_name}")
        staged_name = str((info or {}).get("staged_name") or logical_name)
        if "/" in staged_name or staged_name in ("test.jsonl", "test.json"):
            raise RuntimeError(f"unsafe staged dataset filename: {staged_name}")
        path = data_dir / staged_name
        if not path.is_file():
            raise RuntimeError(f"missing uploaded file: {staged_name} (logical {logical_name})")
        actual = sha256_file(path)
        expected = str((info or {}).get("sha256") or "")
        if actual != expected:
            raise RuntimeError(f"hash mismatch for {logical_name}: {actual} != {expected}")
        dest = logical_root / logical_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(path)
        verified[logical_name] = {
            "sha256": actual,
            "bytes": int(path.stat().st_size),
            "staged_name": staged_name,
        }
    if "test.jsonl" in verified or "test.json" in verified:
        raise RuntimeError("test file present in verified manifest; refusing")
    dev_sha = sha256_file(logical_root / "dev.jsonl")
    if dev_sha != EXPECTED_DEV_SHA256:
        raise RuntimeError(f"dev.jsonl hash mismatch: {dev_sha}")
    rich_sha = sha256_file(logical_root / "dev_rich_ctx.jsonl")
    if rich_sha != str((files.get("dev_rich_ctx.jsonl") or {}).get("sha256") or ""):
        raise RuntimeError("dev_rich_ctx.jsonl hash mismatch")
    for arm, expected_sha in EXPECTED_ADAPTER_SHA.items():
        adapter = logical_root / arm / "stage_b_sft" / "adapter_model.safetensors"
        actual = sha256_file(adapter)
        if actual != expected_sha:
            raise RuntimeError(f"{arm} adapter SHA mismatch: {actual} != {expected_sha}")
    rich_rows = [
        json.loads(line)
        for line in (logical_root / "dev_rich_ctx.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rich_rows) != 40:
        raise RuntimeError(f"expected 40 dev_rich_ctx rows, got {len(rich_rows)}")
    if any("gold_body" in r or "gold_body_sha256" in r for r in rich_rows):
        raise RuntimeError("dev_rich_ctx.jsonl contains gold fields; refusing")
    log(f"dataset verified ({len(verified)} files); dev/rich/adapter hashes OK; test.jsonl absent")
    return {
        "manifest": manifest,
        "verified_files": verified,
        "logical_root": str(logical_root),
        "dev_sha256": dev_sha,
        "dev_rich_sha256": rich_sha,
        "dev_rich_rows": len(rich_rows),
    }


def ensure_blood(out_dir: Path) -> Tuple[Path, Dict[str, Any]]:
    downloads = out_dir / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    tarball = downloads / "blood-0.0.25-linux-x86_64.tar.gz"
    runtime = out_dir / "blood_runtime"
    info: Dict[str, Any] = {
        "url": BLOOD_RELEASE_URL,
        "tarball_path": str(tarball),
        "expected_tarball_sha256": BLOOD_TARBALL_SHA256,
        "expected_bin_sha256": BLOOD_BIN_SHA256,
        "download_attempts": 0,
        "downloaded": False,
        "extracted": False,
    }

    def tarball_ok() -> bool:
        return tarball.is_file() and sha256_file(tarball) == BLOOD_TARBALL_SHA256

    if not tarball_ok():
        last_err = ""
        for attempt in range(1, 5):
            info["download_attempts"] = attempt
            log(f"downloading pinned Blood tarball attempt {attempt}/4 ...")
            try:
                req = urllib.request.Request(
                    BLOOD_RELEASE_URL,
                    headers={"User-Agent": "Mozilla/5.0 onb-exp010-phase3a"},
                )
                tmp = tarball.with_suffix(".part")
                with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as fh:
                    shutil.copyfileobj(resp, fh, length=1024 * 1024)
                if sha256_file(tmp) != BLOOD_TARBALL_SHA256:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError("tarball SHA256 mismatch")
                tmp.replace(tarball)
                info["downloaded"] = True
                last_err = ""
                break
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                log(f"download attempt {attempt} failed: {last_err}")
                time.sleep(min(20, 3 * attempt))
        if not tarball_ok():
            raise RuntimeError(f"Blood download failed: {last_err}")
    else:
        info["downloaded"] = False
        info["tarball_reused"] = True

    info["tarball_sha256"] = sha256_file(tarball)
    if info["tarball_sha256"] != BLOOD_TARBALL_SHA256:
        raise RuntimeError(f"Blood tarball SHA mismatch: {info['tarball_sha256']}")

    if runtime.exists():
        shutil.rmtree(runtime)
    runtime.mkdir(parents=True, exist_ok=True)
    log("extracting pinned Blood tarball ...")
    with tarfile.open(tarball, "r:gz") as tf:
        for member in tf.getmembers():
            name = member.name
            if name.startswith("/") or ".." in Path(name).parts:
                raise RuntimeError(f"unsafe tar member: {name}")
        tf.extractall(runtime)
    blood_bin = runtime / "blood"
    if not blood_bin.is_file():
        raise RuntimeError(f"missing extracted blood binary: {blood_bin}")
    os.chmod(blood_bin, 0o755)
    bin_sha = sha256_file(blood_bin)
    info["bin_path"] = str(blood_bin)
    info["bin_sha256"] = bin_sha
    if bin_sha != BLOOD_BIN_SHA256:
        raise RuntimeError(f"Blood binary SHA mismatch: {bin_sha} != {BLOOD_BIN_SHA256}")
    info["extracted"] = True
    log(f"Blood binary verified sha256={bin_sha}")
    return blood_bin, info


def blood_preflight(blood_bin: Path, data_dir: Path, out_dir: Path, summary: Dict[str, Any]) -> None:
    tmp_dir = out_dir / "oracle_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["BLOOD_ORACLE_TMPDIR"] = str(tmp_dir)
    if str(data_dir) not in sys.path:
        sys.path.insert(0, str(data_dir))
    from phase3a_blood_oracle import BloodOracle  # type: ignore

    oracle = BloodOracle(blood_bin=str(blood_bin), timeout_s=20.0)
    verdict = oracle.check(
        {"files": {"main.blood": HELLO_TEST}, "mode": "test", "timeout_s": 20.0}
    )
    ok = bool(float(verdict.rank) == 1.0 and verdict.status == "verified")
    summary["blood_preflight"] = {
        "ok": ok,
        "status": verdict.status,
        "rank": float(verdict.rank),
        "blame_ids": list(verdict.blame_ids),
        "engine": "vm",
    }
    if not ok:
        raise RuntimeError(
            f"BloodOracle preflight failed: status={verdict.status} rank={verdict.rank} blame={verdict.blame_ids}"
        )
    log("BloodOracle --engine vm preflight PASS (rank 1.00)")


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def run_parallel_arms(
    *,
    cmds: Mapping[str, List[str]],
    logs: Mapping[str, Path],
    env_by_arm: Mapping[str, Mapping[str, str]],
    timeout_s: float,
    global_deadline: float,
) -> Tuple[Dict[str, Dict[str, Any]], bool]:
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
    deadline = min(started + float(timeout_s), float(global_deadline))
    last_beat = started
    wall_stopped = False
    timed_out = {arm: False for arm in procs}
    while any(p.poll() is None for p in procs.values()):
        now = time.monotonic()
        if now >= deadline:
            wall_stopped = now >= float(global_deadline)
            for arm, proc in procs.items():
                if proc.poll() is None:
                    timed_out[arm] = True
                    log(f"timeout: killing {arm} pid={proc.pid} wall_stopped={wall_stopped}")
                    _kill_group(proc)
            break
        if now - last_beat >= HEARTBEAT_S:
            statuses = {
                arm: ("running" if proc.poll() is None else f"rc={proc.returncode}")
                for arm, proc in procs.items()
            }
            log(f"heartbeat elapsed={now - started:.0f}s arms={statuses}")
            last_beat = now
        time.sleep(5)
    results: Dict[str, Dict[str, Any]] = {}
    for arm, proc in procs.items():
        try:
            proc.wait(timeout=20)
        except Exception:
            _kill_group(proc)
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
    return results, wall_stopped


def main() -> int:
    started = time.monotonic()
    global_deadline = started + WALL_CLOCK_CAP_S
    out_root = Path(os.environ.get("BLOOD_PH3_OUT", "/kaggle/working/exp010_phase3a"))
    out_root.mkdir(parents=True, exist_ok=True)
    logs_dir = out_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log(f"source_commit={SOURCE_COMMIT} kernel={KERNEL_SLUG} out={out_root}")

    summary: Dict[str, Any] = {
        "schema": "onb.blood_phase3a.kaggle_summary.v1",
        "source_commit": SOURCE_COMMIT,
        "kernel_slug": KERNEL_SLUG,
        "dataset_slug": DATASET_SLUG,
        "base_model": BASE_MODEL,
        "started_at": utc_now(),
        "finished_at": None,
        "status": "RUNNING",
        "modal_spend_usd": 0.0,
        "test_jsonl_uploaded": False,
        "test_jsonl_loaded_or_evaluated": False,
        "wall_clock_cap_s": WALL_CLOCK_CAP_S,
        "max_new_tokens": MAX_NEW_TOKENS,
        "gpu": {},
        "dataset": {},
        "blood": {},
        "runs": {},
        "wall_clock_s": None,
        "wall_clock_stopped": False,
    }
    summary_path = out_root / "summary.json"
    write_json(summary_path, summary)

    try:
        import torch

        log(
            f"python={sys.version.split()[0]} torch={torch.__version__} "
            f"cuda_available={torch.cuda.is_available()} "
            f"device_count={torch.cuda.device_count() if torch.cuda.is_available() else 0}"
        )
        subprocess.run(["nvidia-smi"], check=False)
        gpu_names: List[str] = []
        gpu_mem_mb: List[int] = []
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

        try:
            import peft  # noqa: F401
        except Exception:
            log("peft missing; installing peft/safetensors via pip")
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", "peft>=0.13.0", "safetensors"]
            )
        import transformers

        peft_version = str(__import__("peft").__version__)
        log(f"transformers={transformers.__version__} peft={peft_version}")
        summary["gpu"]["transformers"] = transformers.__version__
        summary["gpu"]["peft"] = peft_version

        input_data_dir = find_data_dir()
        log(f"input_data_dir={input_data_dir}")
        data_dir = Path("/tmp/exp010_phase3a_dataset_recon")
        verification = verify_dataset(input_data_dir, data_dir)
        log(f"reconstructed logical dataset dir={data_dir}")
        summary["dataset"] = {
            "input_data_dir": str(input_data_dir),
            "data_dir": str(data_dir),
            "source_commit": verification["manifest"].get("source_commit"),
            "dev_sha256": verification["dev_sha256"],
            "dev_rich_sha256": verification["dev_rich_sha256"],
            "dev_rich_rows": verification["dev_rich_rows"],
            "verified_file_count": len(verification["verified_files"]),
            "sealed_test_sha256_from_manifest": (
                verification["manifest"].get("sealed_hashes") or {}
            ).get("test.jsonl"),
            "test_jsonl_uploaded": False,
            "test_jsonl_loaded_or_evaluated": False,
        }
        write_json(summary_path, summary)

        blood_bin, blood_info = ensure_blood(out_root)
        summary["blood"] = blood_info
        write_json(summary_path, summary)
        blood_preflight(blood_bin, data_dir, out_root, summary)
        write_json(summary_path, summary)

        base_env = os.environ.copy()
        base_env["PYTHONUNBUFFERED"] = "1"
        base_env["TOKENIZERS_PARALLELISM"] = "false"
        base_env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        base_env["BLOOD_ORACLE_TMPDIR"] = str(out_root / "oracle_tmp")
        base_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        def env_for_gpu(gpu_index: int) -> Dict[str, str]:
            env = dict(base_env)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
            return env

        def build_cmd(
            *,
            arm: str,
            run_mode: str,
            dev_jsonl: Path,
            out_dir: Path,
            repair: bool,
        ) -> List[str]:
            cmd = [
                sys.executable,
                str(data_dir / "phase3a_eval.py"),
                "--arm",
                arm,
                "--run-mode",
                run_mode,
                "--dev-jsonl",
                str(dev_jsonl),
                "--blood-repo",
                str(data_dir / "blood_repo"),
                "--blood-bin",
                str(blood_bin),
                "--adapter-dir",
                str(data_dir / arm / "stage_b_sft"),
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(out_dir),
                "--model",
                BASE_MODEL,
                "--device-index",
                "0",
                "--max-new-tokens",
                str(MAX_NEW_TOKENS),
                "--max-retries",
                "2",
                "--repair-temperature",
                "0.3",
                "--repair-top-p",
                "0.95",
                "--oracle-timeout",
                "15.0",
            ]
            cmd.append("--repair" if repair else "--no-repair")
            return cmd

        rich_dev = data_dir / "dev_rich_ctx.jsonl"
        arm_out = {
            "arm_a_fork": out_root / "arm_a_fork" / "rich_repair",
            "arm_b_full": out_root / "arm_b_full" / "rich_repair",
        }
        cmds = {
            "arm_a_fork": build_cmd(
                arm="arm_a_fork",
                run_mode="rich_repair",
                dev_jsonl=rich_dev,
                out_dir=arm_out["arm_a_fork"],
                repair=True,
            ),
            "arm_b_full": build_cmd(
                arm="arm_b_full",
                run_mode="rich_repair",
                dev_jsonl=rich_dev,
                out_dir=arm_out["arm_b_full"],
                repair=True,
            ),
        }
        logs = {
            "arm_a_fork": logs_dir / "arm_a_fork_rich_repair.log",
            "arm_b_full": logs_dir / "arm_b_full_rich_repair.log",
        }
        envs = {"arm_a_fork": env_for_gpu(0), "arm_b_full": env_for_gpu(1)}
        log("launching both arms concurrently: rich pass-1 + BloodOracle repair loop (<=2 retries)")
        results, wall_stopped = run_parallel_arms(
            cmds=cmds,
            logs=logs,
            env_by_arm=envs,
            timeout_s=ARM_TIMEOUT_S,
            global_deadline=global_deadline,
        )
        summary["wall_clock_stopped"] = bool(wall_stopped)
        for arm in ("arm_a_fork", "arm_b_full"):
            sub = read_json(arm_out[arm] / "arm_summary.json")
            summary["runs"][f"{arm}_rich_repair"] = {
                **results[arm],
                "out_dir": str(arm_out[arm]),
                "arm_summary_path": str(arm_out[arm] / "arm_summary.json"),
                "arm_summary_status": (sub or {}).get("status"),
                "pass1": (sub or {}).get("pass1"),
                "final": (sub or {}).get("final"),
                "repair": (sub or {}).get("repair"),
                "elapsed_s": (sub or {}).get("elapsed_s"),
            }
        write_json(summary_path, summary)

        arms_ok = all(
            summary["runs"][f"{arm}_rich_repair"]["returncode"] == 0
            and summary["runs"][f"{arm}_rich_repair"]["arm_summary_status"] == "completed"
            for arm in ("arm_a_fork", "arm_b_full")
        )

        # Optional fast control: arm_b_full on original Phase 2 prompt, 1024 tokens only.
        elapsed = time.monotonic() - started
        if (
            arms_ok
            and elapsed < CONTROL_START_CUTOFF_S
            and (global_deadline - time.monotonic()) > 900
        ):
            control_out = out_root / "arm_b_old_prompt_1024"
            control_cmd = build_cmd(
                arm="arm_b_full",
                run_mode="old_single",
                dev_jsonl=data_dir / "dev.jsonl",
                out_dir=control_out,
                repair=False,
            )
            control_log = logs_dir / "arm_b_old_prompt_1024.log"
            log("running fast control: arm_b_full old prompt max_new_tokens=1024 (no repair)")
            c_res, c_stopped = run_parallel_arms(
                cmds={"arm_b_full_old_1024": control_cmd},
                logs={"arm_b_full_old_1024": control_log},
                env_by_arm={"arm_b_full_old_1024": env_for_gpu(0)},
                timeout_s=min(CONTROL_TIMEOUT_S, max(60, int(global_deadline - time.monotonic()))),
                global_deadline=global_deadline,
            )
            summary["wall_clock_stopped"] = bool(summary["wall_clock_stopped"] or c_stopped)
            sub_c = read_json(control_out / "arm_summary.json")
            res_c = c_res["arm_b_full_old_1024"]
            summary["runs"]["arm_b_old_prompt_1024"] = {
                **res_c,
                "out_dir": str(control_out),
                "arm_summary_path": str(control_out / "arm_summary.json"),
                "arm_summary_status": (sub_c or {}).get("status"),
                "pass1": (sub_c or {}).get("pass1"),
                "final": (sub_c or {}).get("final"),
                "elapsed_s": (sub_c or {}).get("elapsed_s"),
            }
            write_json(summary_path, summary)
        else:
            summary["runs"]["arm_b_old_prompt_1024"] = {
                "skipped": True,
                "reason": (
                    "arms_failed"
                    if not arms_ok
                    else "wall_budget_cutoff"
                ),
            }

        if not arms_ok:
            summary["status"] = "ARMS_FAILED"
        elif summary["wall_clock_stopped"]:
            summary["status"] = "COMPLETED_WALL_STOPPED"
        else:
            summary["status"] = "COMPLETED"
        summary["wall_clock_s"] = float(time.monotonic() - started)
        summary["finished_at"] = utc_now()
        write_json(summary_path, summary)
        log(
            f"DONE status={summary['status']} wall={summary['wall_clock_s']:.1f}s "
            f"runs={ {k: v.get('returncode', v.get('skipped')) for k, v in summary['runs'].items()} }"
        )
        return 0 if arms_ok else 1
    except Exception as exc:
        summary["status"] = "ERROR"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["traceback"] = traceback.format_exc()[-4000:]
        summary["wall_clock_s"] = float(time.monotonic() - started)
        summary["finished_at"] = utc_now()
        write_json(summary_path, summary)
        log(f"ERROR {summary['error']}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
