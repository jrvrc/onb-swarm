#!/usr/bin/env python
"""Self-contained Kaggle T4x2 runner for EXP-010 Blood Phase 3b.

Pipeline:
1. Verify flat DEV-only dataset (test.jsonl never uploaded/loaded); verify
   Phase 2 adapter SHA256s and new train file hashes; download + SHA256-verify
   pinned Blood v0.0.25; run BloodOracle --engine vm preflight.
2. Automated Gate 0: 40-step smoke on arm_a_fork_p3b (GPU 0) + 8-step
   arm_b_full_p3b throughput calibration (GPU 1), concurrently.  Auto-abort
   cleanly on any Gate 0 failure.
3. Project runtime from measured tok/s; trim rich train rows deterministically
   if projected total exceeds target (always keeping std refresh + all 33
   compile+test rows).
4. Parallel warm-start training, one subprocess per GPU:
   GPU0 arm_a_fork_p3b (14..27), GPU1 arm_b_full_p3b (0..27):
   saved Phase 2 adapter -> std refresh (1 ep) -> rich-context SFT (1 ep).
5. Parallel in-kernel dev_rich_ctx.jsonl (n=40) evaluation on both arms:
   greedy rich single pass (T=0) + BloodOracle closed loop (<=3 retries,
   non-copying diagnostics-only prompt, T=0.3, rollback_on_regress),
   max_new_tokens=1024.

Target wall-clock <= 5.0h; graceful deadline = 6.0h.  Modal spend $0.00.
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
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

SOURCE_COMMIT = "__SOURCE_COMMIT__"
KERNEL_SLUG = "jrvrc123/onb-swarm-exp010-phase3b"
DATASET_SLUG = "jrvrc123/onb-exp010-blood-phase3b-ctx"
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
P3B_ARMS = ("arm_a_fork_p3b", "arm_b_full_p3b")
P3B_SOURCE_ARM = {"arm_a_fork_p3b": "arm_a_fork", "arm_b_full_p3b": "arm_b_full"}
GATE0_STEPS = 40
CALIB_B_STEPS = 8
GATE_TIMEOUT_S = 3000
GRACEFUL_DEADLINE_S = int(6.0 * 3600)
WALL_CLOCK_TARGET_S = int(5.0 * 3600)
EVAL_RESERVE_S = int(1.35 * 3600)
TRIM_THRESHOLD_H = 5.0
TRIM_TARGET_H = 4.85
SFT_THROUGHPUT_FACTOR = 0.75
MAX_NEW_TOKENS = 1024
MAX_RETRIES = 3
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
    print(f"[exp010-ph3b] {msg}", flush=True)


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
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def find_data_dir() -> Path:
    env = os.environ.get("BLOOD_PH3B_DATA_DIR")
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
                "phase3b_source_manifest.json" in files
                and "phase3b_train.py" in files
                and "train_tasks_rich_p3b.jsonl" in files
            ):
                candidates.append(Path(root))
    for cand in candidates:
        if (cand / "phase3b_source_manifest.json").is_file() and (
            cand / "phase3b_train.py"
        ).is_file():
            return cand
    raise RuntimeError(
        f"could not find EXP-010 Phase 3b dataset dir (uploaded {DATASET_SLUG}); "
        f"checked /kaggle/input and BLOOD_PH3B_DATA_DIR={env!r}"
    )


def verify_dataset(data_dir: Path, logical_root: Path) -> Dict[str, Any]:
    manifest_path = data_dir / "phase3b_source_manifest.json"
    manifest = read_json(manifest_path)
    if not manifest:
        raise RuntimeError(f"missing or invalid {manifest_path}")
    if str(manifest.get("source_commit")) != SOURCE_COMMIT:
        raise RuntimeError(
            f"commit mismatch runner={SOURCE_COMMIT} manifest={manifest.get('source_commit')}"
        )
    if manifest.get("test_jsonl_uploaded") is not False:
        raise RuntimeError("manifest does not assert test_jsonl_uploaded=False")
    if manifest.get("zero_leakage_pass") is not True:
        raise RuntimeError("manifest does not assert zero_leakage_pass=True")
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
    rich_dev_rows = read_jsonl(logical_root / "dev_rich_ctx.jsonl")
    if len(rich_dev_rows) != 40:
        raise RuntimeError(f"expected 40 dev_rich_ctx rows, got {len(rich_dev_rows)}")
    if any("gold_body" in r or "gold_body_sha256" in r for r in rich_dev_rows):
        raise RuntimeError("dev_rich_ctx.jsonl contains gold fields; refusing")
    for arm, expected_sha in EXPECTED_ADAPTER_SHA.items():
        adapter = (
            logical_root
            / "phase2_adapters"
            / arm
            / "stage_b_sft"
            / "adapter_model.safetensors"
        )
        if not adapter.is_file():
            raise RuntimeError(f"missing Phase 2 adapter: {adapter}")
        actual = sha256_file(adapter)
        if actual != expected_sha:
            raise RuntimeError(f"{arm} adapter SHA mismatch: {actual} != {expected_sha}")
    rich_train_rows = read_jsonl(logical_root / "train_tasks_rich_p3b.jsonl")
    std_rows = read_jsonl(logical_root / "train_std_refresh_p3b.jsonl")
    if len(rich_train_rows) != int(manifest.get("train_rich_rows") or -1):
        raise RuntimeError(
            f"rich train rows mismatch: {len(rich_train_rows)} != {manifest.get('train_rich_rows')}"
        )
    if len(std_rows) != int(manifest.get("train_std_rows") or -1):
        raise RuntimeError(
            f"std refresh rows mismatch: {len(std_rows)} != {manifest.get('train_std_rows')}"
        )
    if any("gold_body" not in r for r in rich_train_rows):
        raise RuntimeError("rich train row missing gold_body")
    if sum(int(r.get("sft_total_tokens") or 0) for r in rich_train_rows) != int(
        manifest.get("rich_sft_total_tokens") or -1
    ):
        raise RuntimeError("rich sft total tokens mismatch vs manifest")
    audit = read_json(logical_root / "phase3b_data_audit.json")
    if not audit or audit.get("zero_leak_audit", {}).get("zero_leakage_pass") is not True:
        raise RuntimeError("Phase 3b data audit missing or zero-leak gate failed")
    log(
        f"dataset verified ({len(verified)} files); dev/rich/adapters/train hashes OK; "
        f"rich_rows={len(rich_train_rows)} std_rows={len(std_rows)} test.jsonl absent"
    )
    return {
        "manifest": manifest,
        "verified_files": verified,
        "logical_root": str(logical_root),
        "dev_sha256": dev_sha,
        "rich_train_rows": len(rich_train_rows),
        "std_rows": len(std_rows),
        "audit": audit,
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
                    headers={"User-Agent": "Mozilla/5.0 onb-exp010-phase3b"},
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


def run_parallel_processes(
    *,
    cmds: Mapping[str, List[str]],
    logs: Mapping[str, Path],
    env_by_key: Mapping[str, Mapping[str, str]],
    timeout_s: float,
    global_deadline: Optional[float] = None,
) -> Tuple[Dict[str, Dict[str, Any]], bool]:
    procs: Dict[str, subprocess.Popen] = {}
    handles: Dict[str, Any] = {}
    for key, cmd in cmds.items():
        log_path = logs[key]
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = log_path.open("a", encoding="utf-8")
        fh.write(
            f"\n=== {utc_now()} CMD {' '.join(cmd)} "
            f"CUDA_VISIBLE_DEVICES={env_by_key[key].get('CUDA_VISIBLE_DEVICES')} ===\n"
        )
        fh.flush()
        handles[key] = fh
        procs[key] = subprocess.Popen(
            cmd,
            stdout=fh,
            stderr=subprocess.STDOUT,
            env=dict(env_by_key[key]),
            cwd=str(Path(__file__).resolve().parent),
            start_new_session=True,
        )
    started = time.monotonic()
    deadline = started + float(timeout_s)
    if global_deadline is not None:
        deadline = min(deadline, float(global_deadline))
    last_beat = started
    wall_stopped = False
    timed_out = {key: False for key in procs}
    while any(p.poll() is None for p in procs.values()):
        now = time.monotonic()
        if now >= deadline:
            wall_stopped = global_deadline is not None and now >= float(global_deadline)
            for key, proc in procs.items():
                if proc.poll() is None:
                    timed_out[key] = True
                    log(f"timeout: killing {key} pid={proc.pid} wall_stopped={wall_stopped}")
                    _kill_group(proc)
            break
        if now - last_beat >= HEARTBEAT_S:
            statuses = {
                key: ("running" if proc.poll() is None else f"rc={proc.returncode}")
                for key, proc in procs.items()
            }
            log(f"heartbeat elapsed={now - started:.0f}s procs={statuses}")
            last_beat = now
        time.sleep(5)
    results: Dict[str, Dict[str, Any]] = {}
    for key, proc in procs.items():
        try:
            proc.wait(timeout=20)
        except Exception:
            _kill_group(proc)
        results[key] = {
            "returncode": int(proc.returncode if proc.returncode is not None else -1),
            "timed_out": bool(timed_out[key]),
            "log_path": str(logs[key]),
        }
        handles[key].write(
            f"\n=== {utc_now()} EXIT rc={proc.returncode} timed_out={timed_out[key]} ===\n"
        )
        handles[key].close()
    return results, wall_stopped


def _loss_curve_summary(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {"exists": False}
    rows = read_jsonl(path)
    losses = [float(r.get("loss")) for r in rows if r.get("loss") is not None]
    if not losses:
        return {"exists": True, "points": len(rows), "losses": 0}
    window = min(5, max(1, len(losses) // 5))
    return {
        "exists": True,
        "points": len(rows),
        "steps": int(rows[-1].get("step") or 0),
        "first_window_avg_loss": sum(losses[:window]) / window,
        "last_window_avg_loss": sum(losses[-window:]) / window,
        "min_loss": min(losses),
        "max_loss": max(losses),
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "first_scaler_scale": rows[0].get("scaler_scale"),
        "last_scaler_scale": rows[-1].get("scaler_scale"),
    }


def main() -> int:
    started = time.monotonic()
    global_deadline = started + GRACEFUL_DEADLINE_S
    out_root = Path(os.environ.get("BLOOD_PH3B_OUT", "/kaggle/working/exp010_phase3b"))
    out_root.mkdir(parents=True, exist_ok=True)
    logs_dir = out_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log(f"source_commit={SOURCE_COMMIT} kernel={KERNEL_SLUG} out={out_root}")

    summary: Dict[str, Any] = {
        "schema": "onb.blood_phase3b.kaggle_summary.v1",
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
        "wall_clock_target_s": WALL_CLOCK_TARGET_S,
        "graceful_deadline_s": GRACEFUL_DEADLINE_S,
        "max_new_tokens": MAX_NEW_TOKENS,
        "max_retries": MAX_RETRIES,
        "gpu": {},
        "dataset": {},
        "blood": {},
        "gate0": None,
        "calibration_b": None,
        "gate_decision": None,
        "training": {},
        "eval": {},
        "wall_clock_s": None,
        "wall_clock_stopped": False,
    }
    summary_path = out_root / "phase3b_summary.json"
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
        data_dir = Path("/tmp/exp010_phase3b_dataset_recon")
        verification = verify_dataset(input_data_dir, data_dir)
        log(f"reconstructed logical dataset dir={data_dir}")
        manifest = verification["manifest"]
        summary["dataset"] = {
            "input_data_dir": str(input_data_dir),
            "data_dir": str(data_dir),
            "source_commit": manifest.get("source_commit"),
            "dev_sha256": verification["dev_sha256"],
            "train_rich_rows": verification["rich_train_rows"],
            "train_std_rows": verification["std_rows"],
            "std_tokens_per_epoch": int(manifest.get("std_tokens_per_epoch") or 0),
            "rich_sft_total_tokens": int(manifest.get("rich_sft_total_tokens") or 0),
            "verified_file_count": len(verification["verified_files"]),
            "sealed_test_sha256_from_manifest": (
                manifest.get("sealed_hashes") or {}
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

        train_script = str(data_dir / "phase3b_train.py")
        eval_script = str(data_dir / "phase3a_eval.py")
        rich_train_path = data_dir / "train_tasks_rich_p3b.jsonl"
        std_train_path = data_dir / "train_std_refresh_p3b.jsonl"

        def adapter_src(arm_p3b: str) -> str:
            src_arm = P3B_SOURCE_ARM[arm_p3b]
            return str(data_dir / "phase2_adapters" / src_arm / "stage_b_sft")

        def train_cmd(*, arm_p3b: str, out_dir: Path, rich_path: Path, steps: int, deadline_h: float, mode: str, rich_arg: Optional[Path] = None) -> List[str]:
            return [
                sys.executable,
                train_script,
                "--mode",
                mode,
                "--arm",
                arm_p3b,
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(out_dir),
                "--model",
                BASE_MODEL,
                "--steps",
                str(steps),
                "--seed",
                "20261228",
                "--commit-sha",
                SOURCE_COMMIT,
                "--deadline-hours",
                f"{deadline_h:.4f}",
                "--grad-accum",
                "8",
                "--source-adapter-dir",
                adapter_src(arm_p3b),
                "--std-jsonl",
                str(std_train_path),
                "--rich-jsonl",
                str(rich_arg or rich_path),
            ]

        # ---- Gate 0 (GPU0) + arm_b calibration (GPU1) concurrently ----
        gate_out = out_root / "gate0"
        calib_out = out_root / "gate0_b"
        remaining_for_smoke_h = min(
            2.0, max(0.5, (global_deadline - time.monotonic()) / 3600.0)
        )
        smoke_cmds = {
            "gate0": train_cmd(
                arm_p3b="arm_a_fork_p3b",
                out_dir=gate_out,
                rich_path=rich_train_path,
                steps=GATE0_STEPS,
                deadline_h=remaining_for_smoke_h,
                mode="gate0",
            ),
            "calib_b": train_cmd(
                arm_p3b="arm_b_full_p3b",
                out_dir=calib_out,
                rich_path=rich_train_path,
                steps=CALIB_B_STEPS,
                deadline_h=remaining_for_smoke_h,
                mode="calibrate",
            ),
        }
        smoke_logs = {
            "gate0": logs_dir / "gate0.log",
            "calib_b": logs_dir / "calibration_b.log",
        }
        smoke_envs = {"gate0": env_for_gpu(0), "calib_b": env_for_gpu(1)}
        log(
            f"Gate 0: {GATE0_STEPS}-step arm_a_fork_p3b smoke on GPU 0 + "
            f"{CALIB_B_STEPS}-step arm_b_full_p3b calibration on GPU 1"
        )
        smoke_results, _ = run_parallel_processes(
            cmds=smoke_cmds,
            logs=smoke_logs,
            env_by_key=smoke_envs,
            timeout_s=GATE_TIMEOUT_S,
            global_deadline=global_deadline,
        )
        gate_result = read_json(gate_out / "gate_result.json")
        calib_result = read_json(calib_out / "gate_result.json")
        gate_ok = bool(
            smoke_results["gate0"]["returncode"] == 0
            and not smoke_results["gate0"]["timed_out"]
            and gate_result
            and gate_result.get("status") == "ok"
        )
        calib_ok = bool(
            smoke_results["calib_b"]["returncode"] == 0
            and not smoke_results["calib_b"]["timed_out"]
            and calib_result
            and calib_result.get("status") == "ok"
        )
        summary["gate0"] = {
            **smoke_results["gate0"],
            "result": gate_result,
        }
        summary["calibration_b"] = {
            **smoke_results["calib_b"],
            "result": calib_result,
        }
        if not gate_ok:
            reasons: List[str] = []
            if smoke_results["gate0"]["timed_out"]:
                reasons.append("timeout")
            if smoke_results["gate0"]["returncode"] != 0:
                reasons.append(f"rc={smoke_results['gate0']['returncode']}")
            if not gate_result:
                reasons.append("missing_gate_result")
            elif gate_result.get("status") != "ok":
                reasons.append(
                    "checks=" + ",".join(gate_result.get("failure_reasons") or ["failed"])
                )
            summary["status"] = "GATE0_FAILED"
            summary["error"] = "Gate 0 failed: " + "; ".join(reasons)
            log(summary["error"] + " -- auto-aborting before full training")
            return 1
        log(
            f"Gate 0 PASS: fp16={gate_result['dtypes']} tok/s={gate_result['tokens_per_sec']:.1f} "
            f"peak_vram_gb={gate_result['peak_vram_gb']:.2f} scope_ok={gate_result['scope_after']['scope_ok']} "
            f"warm_start={gate_result['warm_start']['verified']} idle_drift={gate_result['idle_drift_after']} "
            f"loss={gate_result['first_window_avg_loss']:.4f}->{gate_result['last_window_avg_loss']:.4f}"
        )
        if not calib_ok:
            summary["status"] = "CALIBRATION_B_FAILED"
            summary["error"] = "arm_b_full_p3b throughput calibration failed"
            log(summary["error"] + " -- auto-aborting before full training")
            return 1
        log(
            f"Calibration B PASS: tok/s={calib_result['tokens_per_sec']:.1f} "
            f"peak_vram_gb={calib_result['peak_vram_gb']:.2f} "
            f"scope_ok={calib_result['scope_after']['scope_ok']}"
        )

        # ---- Projection + clean trimming of rich rows if needed ----
        rich_rows = read_jsonl(rich_train_path)
        std_tokens = int(manifest.get("std_tokens_per_epoch") or 0)
        rich_tokens_all = int(sum(int(r.get("sft_total_tokens") or 0) for r in rich_rows))
        if rich_tokens_all != int(manifest.get("rich_sft_total_tokens") or -1):
            raise RuntimeError("rich token sum mismatch during projection")
        tok_s_a = float(gate_result["tokens_per_sec"])
        tok_s_b = float(calib_result["tokens_per_sec"])
        elapsed_h_at_proj = (time.monotonic() - started) / 3600.0

        def project(rich_tokens: int, tok_s_a_: float, tok_s_b_: float) -> Dict[str, Any]:
            per_arm: Dict[str, Any] = {}
            for name, tok_s in (("arm_a_fork_p3b", tok_s_a_), ("arm_b_full_p3b", tok_s_b_)):
                std_h = std_tokens / (max(1e-9, tok_s) * 3600.0)
                rich_h = rich_tokens / (
                    max(1e-9, tok_s) * SFT_THROUGHPUT_FACTOR * 3600.0
                )
                total_h = elapsed_h_at_proj + std_h + rich_h + EVAL_RESERVE_S / 3600.0
                per_arm[name] = {
                    "tokens_per_sec": tok_s,
                    "std_refresh_hours": round(std_h, 4),
                    "rich_sft_hours": round(rich_h, 4),
                    "eval_reserve_hours": round(EVAL_RESERVE_S / 3600.0, 4),
                    "projected_total_hours": round(total_h, 4),
                }
            max_total = max(v["projected_total_hours"] for v in per_arm.values())
            return {
                "per_arm": per_arm,
                "max_projected_total_hours": float(max_total),
            }

        proj_all = project(rich_tokens_all, tok_s_a, tok_s_b)
        trimmed = False
        trimmed_info: Dict[str, Any] = {
            "trimmed": False,
            "trim_threshold_hours": TRIM_THRESHOLD_H,
            "target_hours": TRIM_TARGET_H,
            "elapsed_at_projection_hours": round(elapsed_h_at_proj, 4),
            "sft_throughput_factor": SFT_THROUGHPUT_FACTOR,
            "eval_reserve_hours": EVAL_RESERVE_S / 3600.0,
            "rich_rows_original": len(rich_rows),
            "rich_tokens_original": rich_tokens_all,
            "rich_jsonl_used": str(rich_train_path),
        }
        if proj_all["max_projected_total_hours"] > TRIM_THRESHOLD_H:
            # Compute allowed rich tokens so both arms project <= TRIM_TARGET_H,
            # keeping std refresh + all 33 compile+test rows mandatory.
            allowed_list: List[int] = []
            for tok_s in (tok_s_a, tok_s_b):
                std_h = std_tokens / (max(1e-9, tok_s) * 3600.0)
                avail_h = (
                    TRIM_TARGET_H
                    - elapsed_h_at_proj
                    - EVAL_RESERVE_S / 3600.0
                    - std_h
                )
                allowed_list.append(
                    int(max(0.0, avail_h) * 3600.0 * tok_s * SFT_THROUGHPUT_FACTOR)
                )
            allowed_tokens = min(allowed_list)
            test_rows = [r for r in rich_rows if r.get("is_compile_plus_test")]
            non_test_rows = [r for r in rich_rows if not r.get("is_compile_plus_test")]
            test_rows.sort(key=lambda r: (int(r.get("keep_priority") or 0), str(r.get("sample_id"))))
            non_test_rows.sort(key=lambda r: (int(r.get("keep_priority") or 0), str(r.get("sample_id"))))
            selected: List[Dict[str, Any]] = list(test_rows)
            used_tokens = int(sum(int(r.get("sft_total_tokens") or 0) for r in selected))
            if used_tokens > allowed_tokens:
                summary["status"] = "BUDGET_TRIM_IMPOSSIBLE"
                summary["error"] = (
                    f"compile+test rows alone need {used_tokens} tokens > allowed {allowed_tokens}"
                )
                log(summary["error"])
                return 1
            for r in non_test_rows:
                rt = int(r.get("sft_total_tokens") or 0)
                if used_tokens + rt > allowed_tokens:
                    continue
                selected.append(r)
                used_tokens += rt
            selected.sort(key=lambda r: (int(r.get("keep_priority") or 0), str(r.get("sample_id"))))
            trimmed_path = out_root / "train_tasks_rich_p3b_trimmed.jsonl"
            trimmed_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in selected)
                + "\n",
                encoding="utf-8",
            )
            trimmed = True
            trimmed_info.update(
                {
                    "trimmed": True,
                    "allowed_tokens": int(allowed_tokens),
                    "rich_rows_selected": len(selected),
                    "rich_rows_dropped": len(rich_rows) - len(selected),
                    "rich_tokens_selected": int(used_tokens),
                    "compile_plus_test_rows_kept": len(test_rows),
                    "trimmed_jsonl": str(trimmed_path),
                    "trimmed_jsonl_sha256": sha256_file(trimmed_path),
                }
            )
            rich_train_path_used = trimmed_path
            proj_selected = project(used_tokens, tok_s_a, tok_s_b)
            log(
                f"PROJECTED TOTAL {proj_all['max_projected_total_hours']:.2f}h > "
                f"{TRIM_THRESHOLD_H:.1f}h: trimmed rich rows {len(rich_rows)} -> {len(selected)} "
                f"(tokens {rich_tokens_all} -> {used_tokens}, test rows kept={len(test_rows)}); "
                f"new projected total {proj_selected['max_projected_total_hours']:.2f}h"
            )
        else:
            rich_train_path_used = rich_train_path
            proj_selected = proj_all
            log(
                f"Projected total runtime {proj_all['max_projected_total_hours']:.2f}h <= "
                f"{TRIM_THRESHOLD_H:.1f}h; keeping all {len(rich_rows)} rich rows"
            )
        gate_decision = {
            "projection_all_rows": proj_all,
            "projection_selected": proj_selected,
            "trim": trimmed_info,
            "tokens_per_sec": {"arm_a_fork_p3b": tok_s_a, "arm_b_full_p3b": tok_s_b},
            "token_counts": {
                "std_tokens_per_epoch": std_tokens,
                "rich_sft_total_tokens_all": rich_tokens_all,
            },
            "thresholds": {
                "wall_clock_target_s": WALL_CLOCK_TARGET_S,
                "graceful_deadline_s": GRACEFUL_DEADLINE_S,
                "trim_threshold_hours": TRIM_THRESHOLD_H,
                "trim_target_hours": TRIM_TARGET_H,
                "eval_reserve_hours": EVAL_RESERVE_S / 3600.0,
                "sft_throughput_factor": SFT_THROUGHPUT_FACTOR,
            },
        }
        summary["gate_decision"] = gate_decision
        write_json(out_root / "gate_decision.json", gate_decision)
        write_json(summary_path, summary)

        # ---- Parallel warm-start training (GPU0 arm_a, GPU1 arm_b) ----
        train_deadline_s = max(
            600.0,
            (global_deadline - EVAL_RESERVE_S) - time.monotonic(),
        )
        train_deadline_h = train_deadline_s / 3600.0
        train_cmds: Dict[str, List[str]] = {}
        train_out_dirs: Dict[str, Path] = {}
        train_logs: Dict[str, Path] = {}
        train_envs: Dict[str, Dict[str, str]] = {}
        for arm_p3b, gpu_idx in (("arm_a_fork_p3b", 0), ("arm_b_full_p3b", 1)):
            arm_out = out_root / arm_p3b
            train_out_dirs[arm_p3b] = arm_out
            train_cmds[arm_p3b] = train_cmd(
                arm_p3b=arm_p3b,
                out_dir=arm_out,
                rich_path=rich_train_path,
                steps=0,
                deadline_h=train_deadline_h,
                mode="train",
                rich_arg=rich_train_path_used,
            )
            train_logs[arm_p3b] = logs_dir / f"{arm_p3b}_train.log"
            train_envs[arm_p3b] = env_for_gpu(gpu_idx)
        log(
            f"Starting parallel warm-start training: arm_a_fork_p3b GPU0, arm_b_full_p3b GPU1; "
            f"std refresh 1ep + rich SFT 1ep; deadline={train_deadline_h:.2f}h"
        )
        train_results, train_wall_stopped = run_parallel_processes(
            cmds=train_cmds,
            logs=train_logs,
            env_by_key=train_envs,
            timeout_s=train_deadline_s + 300.0,
            global_deadline=global_deadline - EVAL_RESERVE_S + 900.0,
        )
        summary["wall_clock_stopped"] = bool(summary["wall_clock_stopped"] or train_wall_stopped)
        train_ok = True
        for arm_p3b in P3B_ARMS:
            arm_out = train_out_dirs[arm_p3b]
            tr = read_json(arm_out / "train_result.json")
            proc_info = train_results.get(arm_p3b, {})
            entry: Dict[str, Any] = {
                **proc_info,
                "out_dir": str(arm_out),
                "train_result_path": str(arm_out / "train_result.json"),
            }
            if tr:
                entry.update(
                    {
                        "status": tr.get("status"),
                        "error": tr.get("error"),
                        "wall_clock_s": tr.get("wall_clock_s"),
                        "wall_clock_stopped": bool(tr.get("wall_clock_stopped")),
                        "scope_ok": bool((tr.get("scope") or {}).get("scope_ok")),
                        "idle_drift": tr.get("idle_drift"),
                        "warm_start": tr.get("warm_start"),
                        "dtypes": tr.get("dtypes"),
                        "autocast_dtype": tr.get("autocast_dtype"),
                        "trainable_params": tr.get("trainable_params"),
                        "amp_stats": tr.get("amp_stats"),
                        "peak_vram_gb": tr.get("peak_vram_gb"),
                        "peak_vram_reserved_gb": tr.get("peak_vram_reserved_gb"),
                        "std_data_meta": tr.get("std_data_meta"),
                        "rich_sft_data_meta": tr.get("rich_sft_data_meta"),
                        "final_stage": tr.get("final_stage"),
                        "final_stage_dir": tr.get("final_stage_dir"),
                        "final_adapter": tr.get("final_adapter"),
                        "dataset_sha256": tr.get("dataset_sha256"),
                        "settings": tr.get("settings"),
                        "stages": {},
                    }
                )
                for stage_name, stage_info in (tr.get("stages") or {}).items():
                    stage_dir = Path(str(stage_info.get("stage_dir") or ""))
                    adapter = stage_dir / "adapter_model.safetensors"
                    stage_entry = {
                        "status": stage_info.get("status"),
                        "stage_dir": str(stage_dir),
                        "adapter_model_sha256": stage_info.get("adapter_model_sha256"),
                        "adapter_exists": adapter.is_file(),
                        "adapter_bytes": int(adapter.stat().st_size) if adapter.is_file() else 0,
                        "scope_ok": bool((stage_info.get("scope") or {}).get("scope_ok")),
                        "idle_drift": stage_info.get("idle_drift"),
                        "steps_completed": stage_info.get("steps_completed"),
                        "microsteps": stage_info.get("microsteps"),
                        "epochs_completed": stage_info.get("epochs_completed"),
                        "tokens_processed": stage_info.get("tokens_processed"),
                        "wall_s": stage_info.get("wall_s"),
                        "tokens_per_sec": stage_info.get("tokens_per_sec"),
                        "first_loss": stage_info.get("first_loss"),
                        "last_loss": stage_info.get("last_loss"),
                        "window_loss": stage_info.get("window_loss"),
                        "wall_clock_stopped": bool(stage_info.get("wall_clock_stopped")),
                        "peak_vram_gb": stage_info.get("peak_vram_gb"),
                        "loss_curve_path": stage_info.get("loss_curve_path"),
                        "loss_curve_summary": _loss_curve_summary(
                            Path(str(stage_info.get("loss_curve_path") or ""))
                        ),
                        "manifest_exists": (stage_dir / "manifest.json").is_file(),
                        "train_config_exists": (stage_dir / "train_config.json").is_file(),
                    }
                    entry["stages"][stage_name] = stage_entry
                if entry["status"] not in ("completed", "wall_clock_stopped"):
                    train_ok = False
                if not entry["scope_ok"] or not (entry.get("warm_start") or {}).get("verified"):
                    train_ok = False
                if not entry.get("final_adapter", {}).get("adapter_model_sha256"):
                    train_ok = False
                amp = entry.get("amp_stats") or {}
                if int(amp.get("nan_inf_hits") or 0) != 0 or int(amp.get("floor_hits") or 0) != 0:
                    train_ok = False
            else:
                entry["status"] = "missing_train_result"
                entry["error"] = "train_result.json missing (subprocess crashed/killed)"
                train_ok = False
            summary["training"][arm_p3b] = entry
            log(
                f"training {arm_p3b}: status={entry.get('status')} rc={entry.get('returncode')} "
                f"wall={entry.get('wall_clock_s')} final={entry.get('final_stage')}"
            )
        write_json(summary_path, summary)
        if not train_ok:
            summary["status"] = "TRAINING_FAILED"
            summary["error"] = "one or both warm-start training arms failed validation"
            summary["wall_clock_s"] = float(time.monotonic() - started)
            summary["finished_at"] = utc_now()
            write_json(summary_path, summary)
            log(summary["error"])
            return 1

        # Verify source Phase 2 adapter copies were not modified.
        for arm, expected_sha in EXPECTED_ADAPTER_SHA.items():
            p = data_dir / "phase2_adapters" / arm / "stage_b_sft" / "adapter_model.safetensors"
            actual = sha256_file(p)
            if actual != expected_sha:
                raise RuntimeError(f"Phase 2 adapter modified at {p}: {actual}")
        summary["phase2_adapters_unchanged"] = True

        # ---- Parallel in-kernel dev evaluation (rich single + <=3 repair) ----
        eval_cmds: Dict[str, List[str]] = {}
        eval_out_dirs: Dict[str, Path] = {}
        eval_logs: Dict[str, Path] = {}
        eval_envs: Dict[str, Dict[str, str]] = {}
        for arm_p3b, gpu_idx in (("arm_a_fork_p3b", 0), ("arm_b_full_p3b", 1)):
            arm_out = train_out_dirs[arm_p3b]
            final_adapter_dir = Path(
                str(summary["training"][arm_p3b].get("final_stage_dir") or "")
            )
            if not (final_adapter_dir / "adapter_model.safetensors").is_file():
                raise RuntimeError(f"missing final adapter for {arm_p3b}: {final_adapter_dir}")
            eval_out = arm_out / "rich_repair"
            eval_out_dirs[arm_p3b] = eval_out
            eval_cmds[arm_p3b] = [
                sys.executable,
                eval_script,
                "--arm",
                arm_p3b,
                "--run-mode",
                "rich_repair",
                "--dev-jsonl",
                str(data_dir / "dev_rich_ctx.jsonl"),
                "--blood-repo",
                str(data_dir / "blood_repo"),
                "--blood-bin",
                str(blood_bin),
                "--adapter-dir",
                str(final_adapter_dir),
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(eval_out),
                "--model",
                BASE_MODEL,
                "--device-index",
                "0",
                "--max-new-tokens",
                str(MAX_NEW_TOKENS),
                "--max-retries",
                str(MAX_RETRIES),
                "--repair-temperature",
                "0.3",
                "--repair-top-p",
                "0.95",
                "--repair-top-k",
                "50",
                "--repair-seed-base",
                "20261228",
                "--oracle-timeout",
                "15.0",
                "--repair",
            ]
            eval_logs[arm_p3b] = logs_dir / f"{arm_p3b}_eval.log"
            eval_envs[arm_p3b] = env_for_gpu(gpu_idx)
        eval_timeout_s = max(120.0, global_deadline - time.monotonic())
        log(
            f"Starting parallel dev eval (n=40, rich single + <= {MAX_RETRIES} BloodOracle retries): "
            f"arm_a_fork_p3b GPU0, arm_b_full_p3b GPU1; timeout={eval_timeout_s:.0f}s"
        )
        eval_results, eval_wall_stopped = run_parallel_processes(
            cmds=eval_cmds,
            logs=eval_logs,
            env_by_key=eval_envs,
            timeout_s=eval_timeout_s,
            global_deadline=global_deadline,
        )
        summary["wall_clock_stopped"] = bool(summary["wall_clock_stopped"] or eval_wall_stopped)
        eval_ok = True
        for arm_p3b in P3B_ARMS:
            eval_out = eval_out_dirs[arm_p3b]
            asum = read_json(eval_out / "arm_summary.json")
            proc_info = eval_results.get(arm_p3b, {})
            entry = {
                **proc_info,
                "out_dir": str(eval_out),
                "arm_summary_path": str(eval_out / "arm_summary.json"),
                "arm_summary_status": (asum or {}).get("status"),
                "pass1": (asum or {}).get("pass1"),
                "final": (asum or {}).get("final"),
                "repair": (asum or {}).get("repair"),
                "elapsed_s": (asum or {}).get("elapsed_s"),
                "adapter_model_sha256": (asum or {}).get("adapter_model_sha256"),
                "n": (asum or {}).get("n"),
                "output_files": (asum or {}).get("output_files"),
            }
            if proc_info.get("returncode") != 0 or not asum or asum.get("status") != "completed":
                eval_ok = False
            if int(entry.get("n") or 0) != 40:
                eval_ok = False
            summary["eval"][arm_p3b] = entry
            log(
                f"eval {arm_p3b}: status={entry.get('arm_summary_status')} rc={proc_info.get('returncode')} "
                f"pass1={((entry.get('pass1') or {}).get('rank_distribution'))} "
                f"final={((entry.get('final') or {}).get('rank_distribution'))} "
                f"elapsed={entry.get('elapsed_s')}"
            )
        write_json(summary_path, summary)
        # Sanity: no sealed test file in outputs.
        for p in out_root.rglob("*"):
            if p.is_file() and p.name in ("test.jsonl", "test.json"):
                raise RuntimeError(f"sealed test file unexpectedly present in output: {p}")
        if not eval_ok:
            summary["status"] = "EVAL_FAILED"
            summary["error"] = "one or both dev evaluation runs failed"
        elif summary["wall_clock_stopped"]:
            summary["status"] = "COMPLETED_WALL_STOPPED"
        else:
            summary["status"] = "COMPLETED"
        summary["wall_clock_s"] = float(time.monotonic() - started)
        summary["finished_at"] = utc_now()
        write_json(summary_path, summary)
        write_json(out_root / "summary.json", summary)
        log(
            f"DONE status={summary['status']} wall={summary['wall_clock_s']:.1f}s "
            f"({summary['wall_clock_s']/3600.0:.3f}h)"
        )
        return 0 if summary["status"].startswith("COMPLETED") else 1
    except Exception as exc:
        summary["status"] = "ERROR"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["traceback"] = traceback.format_exc()[-4000:]
        summary["wall_clock_s"] = float(time.monotonic() - started)
        summary["finished_at"] = utc_now()
        write_json(summary_path, summary)
        write_json(out_root / "summary.json", summary)
        log(f"ERROR {summary['error']}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
