#!/usr/bin/env python
"""Self-contained Kaggle T4x2 runner for EXP-010 FINAL frozen test evaluation.

One-shot sealed test.jsonl (n=102) pipeline, no training, no tuning:
1. Verify private dataset manifest, sealed test.jsonl SHA256, frozen
   test_rich_ctx.jsonl, zero-leak audit, frozen Phase 3b adapter SHA256s,
   pinned Blood tarball/binary SHA256, and BloodOracle --engine vm preflight;
   abort on any mismatch.
2. Build the std-only BloodSymbolIndex cache from staged pinned std/ sources.
3. Run both frozen trained arms concurrently on T4x2:
   GPU 0 arm_a_fork_p3b, GPU 1 arm_b_full_p3b, each:
     rich_single -> +blood_autofix -> if rank<1.00: BloodSymbolIndex retry
     block + BloodOracle <=3 retries (T=0.3, non-copying prompt,
     rollback_on_regress) -> final blood_autofix.
4. Conditional Base (Qwen2.5-Coder-1.5B-Instruct, zero adapter)
   rich_single + blood_autofix (no LLM retries) only if remaining budget
   comfortably covers it before the hard 4.5h graceful deadline.
5. Per-10-task checkpointing; graceful deadline guard; Modal spend $0.00.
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
KERNEL_SLUG = "jrvrc123/onb-swarm-exp010-final-test"
DATASET_SLUG = "jrvrc123/onb-exp010-blood-final-test-ctx"
BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
BLOOD_RELEASE_URL = (
    "https://github.com/anomalyco/blood/releases/download/v0.0.25/"
    "blood-0.0.25-linux-x86_64.tar.gz"
)
BLOOD_TARBALL_SHA256 = "0c5e90877eda2a174500dbe02f37b35b0c5e771a7e60919b3eb42cb517fd7e84"
BLOOD_BIN_SHA256 = "1b4f8035447afe307ce1c48239579948ddab8b0014e09f44661e7eafd63192de"
BLOOD_REPO_COMMIT = "427981f4d5a53da52eaa1f70b75170bd23c2de46"
EXPECTED_DEV_SHA256 = "10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2"
EXPECTED_TEST_SHA256 = "f04ae1480efd1c35a784f451e78ecbebaebb68aa5f7a96ce9e1901f006415d61"
EXPECTED_P3B_ADAPTER_SHA = {
    "arm_a_fork_p3b": "6dc5e9323a2fb3a9dadde2ed850fb0eba56e7b3ad1ecf77f0e54435ae7880df1",
    "arm_b_full_p3b": "f224295b8267dd1ef133dc8aad7fc2defbe320601eb1516a2c7e6896b3f31b5e",
}
P3B_ARMS = ("arm_a_fork_p3b", "arm_b_full_p3b")
MAX_NEW_TOKENS = 1024
MAX_RETRIES = 3
GRACEFUL_DEADLINE_S = int(4.5 * 3600)
BASE_MIN_REMAINING_S = int(45 * 60)
HEARTBEAT_S = 60
EXPECTED_N_TEST = 102

HELLO_TEST = """namespace hello

pub fn add(a: u64, b: u64) -> u64 {
    a + b
}

test "adds" {
    assert add(2u64, 3u64) == 5u64
}
"""


def log(msg: str) -> None:
    print(f"[exp010-final-test] {msg}", flush=True)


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
    env = os.environ.get("BLOOD_FINAL_TEST_DATA_DIR")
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
                "final_test_source_manifest.json" in files
                and "final_test_eval.py" in files
                and "test_rich_ctx.jsonl" in files
            ):
                candidates.append(Path(root))
    for cand in candidates:
        if (cand / "final_test_source_manifest.json").is_file() and (
            cand / "final_test_eval.py"
        ).is_file():
            return cand
    raise RuntimeError(
        f"could not find EXP-010 final-test dataset dir (uploaded {DATASET_SLUG}); "
        f"checked /kaggle/input and BLOOD_FINAL_TEST_DATA_DIR={env!r}"
    )


def verify_dataset(data_dir: Path, logical_root: Path) -> Dict[str, Any]:
    manifest_path = data_dir / "final_test_source_manifest.json"
    manifest = read_json(manifest_path)
    if not manifest:
        raise RuntimeError(f"missing or invalid {manifest_path}")
    if str(manifest.get("source_commit")) != SOURCE_COMMIT:
        raise RuntimeError(
            f"commit mismatch runner={SOURCE_COMMIT} manifest={manifest.get('source_commit')}"
        )
    if manifest.get("test_jsonl_uploaded") is not True:
        raise RuntimeError("final test manifest does not assert test_jsonl_uploaded=True")
    if manifest.get("zero_leakage_pass") is not True:
        raise RuntimeError("manifest does not assert zero_leakage_pass=True")
    if manifest.get("selector_stub_gold_invariance_all_pass") is not True:
        raise RuntimeError("manifest does not assert selector stub/gold invariance")
    if int(manifest.get("target_body_leak_count", -1)) != 0:
        raise RuntimeError("manifest target_body_leak_count is not 0")
    if int(manifest.get("n_test") or -1) != EXPECTED_N_TEST:
        raise RuntimeError(f"manifest n_test != {EXPECTED_N_TEST}")
    files = manifest.get("uploaded_files") or {}
    verified: Dict[str, Any] = {}
    std_extracted_dir: Optional[Path] = None
    if logical_root.exists():
        shutil.rmtree(logical_root)
    logical_root.mkdir(parents=True, exist_ok=True)
    for name, info in files.items():
        logical_name = str(name)
        if (
            logical_name.startswith("/")
            or ".." in Path(logical_name).parts
        ):
            raise RuntimeError(f"unsafe logical dataset path: {logical_name}")
        staged_name = str((info or {}).get("staged_name") or logical_name)
        if "/" in staged_name or ".." in Path(staged_name).parts:
            raise RuntimeError(f"unsafe staged dataset filename: {staged_name}")
        path = data_dir / staged_name
        if not path.is_file():
            # Kaggle may auto-extract an uploaded .tar.gz into a same-stem dir.
            if logical_name == "blood_repo_std.tar.gz":
                extracted = data_dir / "blood_repo_std"
                if extracted.is_dir():
                    std_extracted_dir = extracted
                    verified[logical_name] = {
                        "sha256": "stacked_dir_auto_extracted",
                        "bytes": int(
                            sum(
                                p.stat().st_size
                                for p in extracted.rglob("*")
                                if p.is_file()
                            )
                        ),
                        "staged_name": "blood_repo_std/ (Kaggle auto-extracted)",
                    }
                    continue
            raise RuntimeError(
                f"missing uploaded file: {staged_name} (logical {logical_name})"
            )
        actual = sha256_file(path)
        expected = str((info or {}).get("sha256") or "")
        if actual != expected:
            raise RuntimeError(
                f"hash mismatch for {logical_name}: {actual} != {expected}"
            )
        dest = logical_root / logical_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(path)
        verified[logical_name] = {
            "sha256": actual,
            "bytes": int(path.stat().st_size),
            "staged_name": staged_name,
        }
    for required in (
        "test.jsonl",
        "test_rich_ctx.jsonl",
        "final_test_context_audit.json",
        "final_test_eval.py",
        "phase3a.py",
        "phase2_train.py",
        "dataset.py",
        "phase3c_tools.py",
        "onb_swarm/__init__.py",
        "onb_swarm/oracle.py",
        "onb_swarm/blood_oracle.py",
        "onb_swarm/blood_autofix.py",
        "onb_swarm/blood_symbol_index.py",
    ):
        if not (logical_root / required).exists():
            raise RuntimeError(f"missing required logical dataset file: {required}")
    std_hashes = manifest.get("std_source_files_sha256") or {}
    expected_std_count = int(manifest.get("std_source_file_count") or 0)
    if not isinstance(std_hashes, dict) or len(std_hashes) != expected_std_count or expected_std_count <= 0:
        raise RuntimeError("manifest std source hash map missing/invalid")
    std_dest = logical_root / "blood_repo" / "std"
    if std_dest.exists():
        shutil.rmtree(std_dest)
    std_dest.mkdir(parents=True, exist_ok=True)
    std_tar = logical_root / "blood_repo_std.tar.gz"
    if std_tar.is_file():
        expected_tar_sha = str(manifest.get("std_sources_tar_gz_sha256") or "")
        if sha256_file(std_tar) != expected_tar_sha:
            raise RuntimeError("std_sources tar.gz SHA mismatch")
        with tarfile.open(std_tar, "r:gz") as tf:
            for member in tf.getmembers():
                name = member.name
                if (
                    member.isfile() is False
                    or name.startswith("/")
                    or ".." in Path(name).parts
                    or Path(name).suffix != ".blood"
                ):
                    raise RuntimeError(f"unsafe/non-blood std tar member: {name}")
            tf.extractall(std_dest)
    elif std_extracted_dir is not None:
        for rel, expected_sha in std_hashes.items():
            rel_s = str(rel)
            if (
                rel_s.startswith("/")
                or ".." in Path(rel_s).parts
                or Path(rel_s).suffix != ".blood"
            ):
                raise RuntimeError(f"unsafe std source path: {rel_s}")
            src = std_extracted_dir / rel_s
            if not src.is_file():
                raise RuntimeError(f"missing auto-extracted std source: {rel_s}")
            actual = sha256_file(src)
            if actual != str(expected_sha):
                raise RuntimeError(
                    f"std source hash mismatch for {rel_s}: {actual} != {expected_sha}"
                )
            dest = std_dest / rel_s
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(src)
    else:
        raise RuntimeError("std sources missing (neither tar nor auto-extracted dir)")
    actual_std_count = sum(1 for p in std_dest.rglob("*.blood") if p.is_file())
    if actual_std_count != expected_std_count:
        raise RuntimeError(
            f"std source count mismatch: {actual_std_count} != {expected_std_count}"
        )
    if not std_extracted_dir is None:
        for rel, expected_sha in std_hashes.items():
            p = std_dest / str(rel)
            if not p.is_file() or sha256_file(p) != str(expected_sha):
                raise RuntimeError(f"extracted std source hash mismatch: {rel}")
    test_sha = sha256_file(logical_root / "test.jsonl")
    if test_sha != EXPECTED_TEST_SHA256:
        raise RuntimeError(f"test.jsonl hash mismatch: {test_sha}")
    if str(manifest.get("test_jsonl_sha256")) != EXPECTED_TEST_SHA256:
        raise RuntimeError("manifest test_jsonl_sha256 mismatch")
    if str(manifest.get("dev_jsonl_sha256")) != EXPECTED_DEV_SHA256:
        raise RuntimeError("manifest dev_jsonl_sha256 mismatch")
    rich_rows = read_jsonl(logical_root / "test_rich_ctx.jsonl")
    if len(rich_rows) != EXPECTED_N_TEST:
        raise RuntimeError(f"expected {EXPECTED_N_TEST} test_rich_ctx rows, got {len(rich_rows)}")
    if any("gold_body" in r or "gold_body_sha256" in r for r in rich_rows):
        raise RuntimeError("test_rich_ctx.jsonl contains gold fields; refusing")
    if sha256_file(logical_root / "test_rich_ctx.jsonl") != str(
        manifest.get("test_rich_ctx_sha256")
    ):
        raise RuntimeError("test_rich_ctx.jsonl hash mismatch vs manifest")
    audit = read_json(logical_root / "final_test_context_audit.json")
    if not audit:
        raise RuntimeError("missing final_test_context_audit.json")
    zlp = audit.get("zero_leak_proof") or {}
    if (
        audit.get("n") != EXPECTED_N_TEST
        or audit.get("selector_reads_gold_body") is not False
        or audit.get("test_rich_ctx_rows_contain_gold_fields") is not False
        or zlp.get("selector_stub_gold_invariance_all_pass") is not True
        or zlp.get("zero_target_body_leaks") is not True
        or int(zlp.get("target_body_leak_count", -1)) != 0
        or int(zlp.get("selector_stub_gold_invariance_pass") or 0) != EXPECTED_N_TEST
    ):
        raise RuntimeError("final_test_context_audit.json zero-leak gate failed")
    if str(audit.get("test_jsonl_sha256")) != EXPECTED_TEST_SHA256:
        raise RuntimeError("context audit test hash mismatch")
    if int(audit.get("std_symbol_index", {}).get("entry_count") or 0) <= 0:
        raise RuntimeError("context audit std_symbol_index entry_count invalid")
    for arm, expected_sha in EXPECTED_P3B_ADAPTER_SHA.items():
        adapter_dir = logical_root / "phase3b_adapters" / arm / "stage_rich_sft"
        adapter = adapter_dir / "adapter_model.safetensors"
        if not adapter.is_file():
            raise RuntimeError(f"missing Phase 3b adapter: {adapter}")
        actual = sha256_file(adapter)
        if actual != expected_sha:
            raise RuntimeError(
                f"{arm} Phase 3b adapter SHA mismatch: {actual} != {expected_sha}"
            )
        if not (adapter_dir / "adapter_config.json").is_file():
            raise RuntimeError(f"missing adapter_config.json: {adapter_dir}")
        manifest_sha = (
            manifest.get("phase3b_adapter_model_sha256") or {}
        ).get(arm)
        if str(manifest_sha) != expected_sha:
            raise RuntimeError(f"manifest adapter SHA mismatch for {arm}")
    log(
        f"dataset verified ({len(verified)} files + {actual_std_count} std sources); "
        f"test_rich_ctx={len(rich_rows)} rows zero-leak PASS; "
        f"test.jsonl SHA256={test_sha}; Phase 3b adapters SHA OK"
    )
    return {
        "manifest": manifest,
        "verified_files": verified,
        "logical_root": str(logical_root),
        "test_sha256": test_sha,
        "rich_rows": len(rich_rows),
        "context_audit": audit,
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
                    headers={"User-Agent": "Mozilla/5.0 onb-exp010-final-test"},
                )
                tmp = tarball.with_suffix(".part")
                with urllib.request.urlopen(req, timeout=120) as resp, tmp.open(
                    "wb"
                ) as fh:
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
        raise RuntimeError(f"Blood binary SHA mismatch: {bin_sha}")
    info["extracted"] = True
    log(f"Blood binary verified sha256={bin_sha}")
    return blood_bin, info


def blood_preflight(
    blood_bin: Path, data_dir: Path, out_dir: Path, summary: Dict[str, Any]
) -> None:
    tmp_dir = out_dir / "oracle_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["BLOOD_ORACLE_TMPDIR"] = str(tmp_dir)
    if str(data_dir) not in sys.path:
        sys.path.insert(0, str(data_dir))
    from onb_swarm.blood_oracle import BloodOracle  # type: ignore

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
            f"BloodOracle preflight failed: status={verdict.status} rank={verdict.rank}"
        )
    log("BloodOracle --engine vm preflight PASS (rank 1.00)")


def build_std_index(
    data_dir: Path, out_dir: Path, summary: Dict[str, Any]
) -> Dict[str, Any]:
    if str(data_dir) not in sys.path:
        sys.path.insert(0, str(data_dir))
    from onb_swarm.blood_symbol_index import load_std_entries  # type: ignore

    cache_path = out_dir / "std_symbol_index.json"
    entries, meta = load_std_entries(
        data_dir / "blood_repo", cache_path=cache_path
    )
    if not entries:
        raise RuntimeError("std-only symbol index is empty")
    if any(e.source != "std" for e in entries):
        raise RuntimeError("std symbol index contains non-std entries")
    info = {
        "entry_count": len(entries),
        "include_test_files": False,
        "cache_path": str(cache_path),
        "cache_hit": bool(meta.get("cache_hit")),
        "cache_sha256": sha256_file(cache_path) if cache_path.is_file() else "",
        "packages_indexed": ["std"],
        "task_local_package_indexing": "per-task lookup only (target body air-gapped)",
        "gold_fields_read": False,
    }
    summary["std_symbol_index"] = info
    log(
        f"std-only symbol index built: entries={len(entries)} "
        f"cache={cache_path} sha256={info['cache_sha256']}"
    )
    return info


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
            wall_stopped = (
                global_deadline is not None and now >= float(global_deadline)
            )
            for key, proc in procs.items():
                if proc.poll() is None:
                    timed_out[key] = True
                    log(
                        f"timeout: killing {key} pid={proc.pid} wall_stopped={wall_stopped}"
                    )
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


def _arm_summary_entry(
    arm: str, run_dir: Path, proc_info: Mapping[str, Any], n_expected: int
) -> Dict[str, Any]:
    asum = read_json(run_dir / "arm_summary.json") or {}
    status = str(asum.get("status") or "missing_arm_summary")
    entry: Dict[str, Any] = {
        **dict(proc_info),
        "out_dir": str(run_dir),
        "arm_summary_path": str(run_dir / "arm_summary.json"),
        "arm_summary_status": status,
        "elapsed_s": asum.get("elapsed_s"),
        "n": asum.get("n"),
        "n_completed": asum.get("n_completed"),
        "wall_clock_stopped": asum.get("wall_clock_stopped"),
        "adapter_model_sha256": asum.get("adapter_model_sha256"),
        "use_adapter": asum.get("use_adapter"),
        "use_repair": asum.get("use_repair"),
        "decomposition": asum.get("decomposition"),
        "pass1": asum.get("pass1"),
        "autofix": asum.get("autofix"),
        "final": asum.get("final"),
        "repair": asum.get("repair"),
        "autofix_tool": asum.get("autofix_tool"),
        "symbol_index": asum.get("symbol_index"),
        "mean_tokens_per_task": asum.get("mean_tokens_per_task"),
        "mean_wall_s_per_task": asum.get("mean_wall_s_per_task"),
        "output_files": asum.get("output_files"),
    }
    return entry


def main() -> int:
    started = time.monotonic()
    started_epoch = time.time()
    global_deadline = started + GRACEFUL_DEADLINE_S
    deadline_epoch = started_epoch + GRACEFUL_DEADLINE_S
    out_root = Path(
        os.environ.get("BLOOD_FINAL_TEST_OUT", "/kaggle/working/exp010_final_test")
    )
    out_root.mkdir(parents=True, exist_ok=True)
    logs_dir = out_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log(f"source_commit={SOURCE_COMMIT} kernel={KERNEL_SLUG} out={out_root}")

    summary: Dict[str, Any] = {
        "schema": "onb.blood_final_test.kaggle_summary.v1",
        "source_commit": SOURCE_COMMIT,
        "kernel_slug": KERNEL_SLUG,
        "dataset_slug": DATASET_SLUG,
        "base_model": BASE_MODEL,
        "started_at": utc_now(),
        "finished_at": None,
        "status": "RUNNING",
        "modal_spend_usd": 0.0,
        "no_training": True,
        "test_jsonl_private_one_shot_eval_only": True,
        "test_jsonl_sha256": EXPECTED_TEST_SHA256,
        "dev_jsonl_sha256": EXPECTED_DEV_SHA256,
        "phase3b_adapter_model_sha256": EXPECTED_P3B_ADAPTER_SHA,
        "graceful_deadline_s": GRACEFUL_DEADLINE_S,
        "base_min_remaining_s": BASE_MIN_REMAINING_S,
        "max_new_tokens": MAX_NEW_TOKENS,
        "max_retries": MAX_RETRIES,
        "gpu": {},
        "dataset": {},
        "blood": {},
        "std_symbol_index": {},
        "eval": {},
        "base": None,
        "base_skipped_budget": None,
        "wall_clock_s": None,
        "wall_clock_stopped": False,
    }
    summary_path = out_root / "final_test_summary.json"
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
            "device_count": int(torch.cuda.device_count())
            if torch.cuda.is_available()
            else 0,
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
                "uninstalling torchao (not needed for unquantized LoRA inference)"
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
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "-q",
                    "peft>=0.13.0",
                    "safetensors",
                ]
            )
        import transformers

        peft_version = str(__import__("peft").__version__)
        log(f"transformers={transformers.__version__} peft={peft_version}")
        summary["gpu"]["transformers"] = transformers.__version__
        summary["gpu"]["peft"] = peft_version

        input_data_dir = find_data_dir()
        log(f"input_data_dir={input_data_dir}")
        data_dir = Path("/tmp/exp010_final_test_dataset_recon")
        verification = verify_dataset(input_data_dir, data_dir)
        manifest = verification["manifest"]
        summary["dataset"] = {
            "input_data_dir": str(input_data_dir),
            "data_dir": str(data_dir),
            "source_commit": manifest.get("source_commit"),
            "test_sha256": verification["test_sha256"],
            "dev_sha256_manifest": manifest.get("dev_jsonl_sha256"),
            "test_rich_ctx_sha256": manifest.get("test_rich_ctx_sha256"),
            "n_test": verification["rich_rows"],
            "verified_file_count": len(verification["verified_files"]),
            "zero_leak_proof": verification["context_audit"].get(
                "zero_leak_proof"
            ),
            "prompt_tokens": verification["context_audit"].get(
                "prompt_tokens"
            ),
        }
        # Keep a compact input audit copy in outputs (no test/gold content).
        shutil.copy2(
            data_dir / "final_test_context_audit.json",
            out_root / "final_test_context_audit.json",
        )
        write_json(summary_path, summary)

        blood_bin, blood_info = ensure_blood(out_root)
        summary["blood"] = blood_info
        write_json(summary_path, summary)
        blood_preflight(blood_bin, data_dir, out_root, summary)
        write_json(summary_path, summary)

        std_info = build_std_index(data_dir, out_root, summary)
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

        eval_script = str(data_dir / "final_test_eval.py")
        rich_path = data_dir / "test_rich_ctx.jsonl"
        std_cache = std_info["cache_path"]
        common_args = [
            "--data-jsonl",
            str(rich_path),
            "--blood-repo",
            str(data_dir / "blood_repo"),
            "--blood-bin",
            str(blood_bin),
            "--data-dir",
            str(data_dir),
            "--model",
            BASE_MODEL,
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
            "--autofix",
            "--symbol-index",
            "--std-cache",
            std_cache,
            "--deadline-epoch",
            f"{deadline_epoch:.3f}",
            "--expected-data-sha256",
            str(manifest.get("test_rich_ctx_sha256")),
            "--expected-blood-sha256",
            BLOOD_BIN_SHA256,
        ]

        eval_cmds: Dict[str, List[str]] = {}
        eval_logs: Dict[str, Path] = {}
        eval_envs: Dict[str, Dict[str, str]] = {}
        eval_out_dirs: Dict[str, Path] = {}
        for arm, gpu_idx in (("arm_a_fork_p3b", 0), ("arm_b_full_p3b", 1)):
            arm_out = out_root / "eval" / arm
            eval_out_dirs[arm] = arm_out
            eval_cmds[arm] = [
                sys.executable,
                eval_script,
                "--arm",
                arm,
                "--adapter-dir",
                str(data_dir / "phase3b_adapters" / arm / "stage_rich_sft"),
                "--out-dir",
                str(arm_out),
                "--device-index",
                "0",
                "--repair",
                "--expected-adapter-sha256",
                EXPECTED_P3B_ADAPTER_SHA[arm],
                *common_args,
            ]
            eval_logs[arm] = logs_dir / f"{arm}_final_test.log"
            eval_envs[arm] = env_for_gpu(gpu_idx)
        eval_timeout_s = max(120.0, global_deadline - time.monotonic())
        log(
            f"Starting parallel frozen test eval (n={EXPECTED_N_TEST}): "
            f"arm_a_fork_p3b GPU0 + arm_b_full_p3b GPU1; "
            f"remaining_budget={eval_timeout_s:.0f}s"
        )
        eval_results, eval_wall_stopped = run_parallel_processes(
            cmds=eval_cmds,
            logs=eval_logs,
            env_by_key=eval_envs,
            timeout_s=eval_timeout_s,
            global_deadline=global_deadline,
        )
        summary["wall_clock_stopped"] = bool(eval_wall_stopped)
        trained_ok = True
        for arm in P3B_ARMS:
            entry = _arm_summary_entry(
                arm,
                eval_out_dirs[arm],
                eval_results.get(arm, {}),
                EXPECTED_N_TEST,
            )
            if (
                eval_results.get(arm, {}).get("returncode") != 0
                or entry["arm_summary_status"] != "completed"
                or int(entry.get("n_completed") or 0) != EXPECTED_N_TEST
                or int(entry.get("n") or 0) != EXPECTED_N_TEST
            ):
                trained_ok = False
            summary["eval"][arm] = entry
            log(
                f"eval {arm}: status={entry['arm_summary_status']} "
                f"rc={eval_results.get(arm, {}).get('returncode')} "
                f"n_completed={entry.get('n_completed')} "
                f"final={((entry.get('final') or {}).get('rank_distribution'))} "
                f"elapsed={entry.get('elapsed_s')}"
            )
        write_json(summary_path, summary)

        # Conditional Base reference (no adapter, rich_single + autofix, no LLM retries).
        remaining = global_deadline - time.monotonic()
        summary["base_remaining_s_at_decision"] = float(remaining)
        if not trained_ok:
            summary["base_skipped_budget"] = False
            summary["base_skipped_reason"] = "trained_arms_not_complete"
            log("Skipping Base reference: trained arms did not complete cleanly")
        elif remaining < BASE_MIN_REMAINING_S:
            summary["base_skipped_budget"] = True
            summary["base_skipped_reason"] = (
                f"remaining {remaining:.0f}s < {BASE_MIN_REMAINING_S}s budget guard"
            )
            log(
                f"Skipping Base reference: remaining {remaining:.0f}s < "
                f"{BASE_MIN_REMAINING_S}s comfortable budget"
            )
        else:
            base_out = out_root / "eval" / "base_qwen"
            base_cmd = [
                sys.executable,
                eval_script,
                "--arm",
                "base_qwen",
                "--adapter-dir",
                "",
                "--out-dir",
                str(base_out),
                "--device-index",
                "0",
                "--no-repair",
                *common_args,
            ]
            log(
                f"Starting conditional Base rich_single + autofix (no LLM retries); "
                f"remaining_budget={remaining:.0f}s"
            )
            base_results, base_wall_stopped = run_parallel_processes(
                cmds={"base_qwen": base_cmd},
                logs={"base_qwen": logs_dir / "base_qwen_final_test.log"},
                env_by_key={"base_qwen": env_for_gpu(0)},
                timeout_s=max(60.0, remaining),
                global_deadline=global_deadline,
            )
            summary["wall_clock_stopped"] = bool(
                summary["wall_clock_stopped"] or base_wall_stopped
            )
            base_entry = _arm_summary_entry(
                "base_qwen",
                base_out,
                base_results.get("base_qwen", {}),
                EXPECTED_N_TEST,
            )
            base_entry["arm"] = "base_qwen"
            base_entry["no_llm_repair"] = True
            summary["base"] = base_entry
            summary["base_skipped_budget"] = False
            log(
                f"base_qwen: status={base_entry['arm_summary_status']} "
                f"n_completed={base_entry.get('n_completed')} "
                f"final={((base_entry.get('final') or {}).get('rank_distribution'))} "
                f"elapsed={base_entry.get('elapsed_s')}"
            )
        write_json(summary_path, summary)

        # Ensure sealed test source was never copied into output artifacts.
        for p in out_root.rglob("*"):
            if p.is_file() and p.name in ("test.jsonl", "test.json"):
                raise RuntimeError(
                    f"sealed test source unexpectedly present in output: {p}"
                )
        base_ok = True
        if summary["base"] is not None:
            be = summary["base"]
            base_ok = bool(
                be.get("arm_summary_status") == "completed"
                and int(be.get("n_completed") or 0) == EXPECTED_N_TEST
            )
        if not trained_ok:
            summary["status"] = "EVAL_FAILED"
            summary["error"] = "one or both trained-arm final evaluations failed"
        elif summary["wall_clock_stopped"]:
            summary["status"] = "COMPLETED_WALL_STOPPED"
        elif summary["base"] is not None and not base_ok:
            summary["status"] = "COMPLETED_BASE_INCOMPLETE"
        else:
            summary["status"] = "COMPLETED"
        summary["wall_clock_s"] = float(time.monotonic() - started)
        summary["finished_at"] = utc_now()
        write_json(summary_path, summary)
        write_json(out_root / "summary.json", summary)
        log(
            f"DONE status={summary['status']} wall={summary['wall_clock_s']:.1f}s "
            f"({summary['wall_clock_s']/3600.0:.3f}h) base_skipped_budget="
            f"{summary.get('base_skipped_budget')}"
        )
        return 0 if summary["status"] == "COMPLETED" else 1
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
