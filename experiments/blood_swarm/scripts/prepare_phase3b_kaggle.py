#!/usr/bin/env python
"""Stage the private EXP-010 Phase 3b Kaggle dataset + private T4x2 kernel.

Safeguards:
* Never copies ``test.jsonl`` (asserts absent on disk and in manifest).
* Verifies sealed ``dev.jsonl`` / ``test.jsonl`` SHA256 (whole-file only for
  test) and the Phase 3b data audit (zero leakage, no dev/test package overlap,
  rich train + std refresh hashes).
* Verifies saved Phase 2 adapters by SHA256 and stages them under
  ``phase2_adapters/`` as read-only warm-start sources (never overwritten).
* Verifies git HEAD equals ``--commit-sha`` and worktree is clean.
* Generates a standalone BloodOracle module with a tiny Verdict shim.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_DIR = REPO_ROOT / "experiments" / "blood_swarm"
DATA_DIR = EXPERIMENT_DIR / "data"
ARTIFACTS = EXPERIMENT_DIR / "artifacts"
KERNEL_SLUG = "jrvrc123/onb-swarm-exp010-phase3b"
DATASET_SLUG = "jrvrc123/onb-exp010-blood-phase3b-ctx"
BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
EXPECTED_DEV_SHA = "10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2"
EXPECTED_TEST_SHA = "f04ae1480efd1c35a784f451e78ecbebaebb68aa5f7a96ce9e1901f006415d61"
EXPECTED_ADAPTER_SHA = {
    "arm_a_fork": "3f0fdb48dd6f67af0af56038a9da62af697257e11f45e54dac7a1839354570b0",
    "arm_b_full": "99e84ac4d18781a6016ef9e33258f8016c1508a3a9332c5bd57a61ee91d488a4",
}
PHASE2_FINAL = Path("/home/vm/.cache/exp010_phase2_final/out")
BLOOD_REPO = Path("/home/vm/.cache/exp010_blood/blood")
BLOOD_TARBALL_SHA = "0c5e90877eda2a174500dbe02f37b35b0c5e771a7e60919b3eb42cb517fd7e84"
BLOOD_BIN_SHA = "1b4f8035447afe307ce1c48239579948ddab8b0014e09f44661e7eafd63192de"
PACKAGE_PREFIXES = ("tools/binsec", "tools/blood-suggest")


def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_standalone_oracle(src: Path, dst: Path) -> None:
    text = Path(src).read_text(encoding="utf-8")
    old = (
        "from .oracle import (\n"
        "    ORACLE_SCHEMA,\n"
        "    STATUS_PARSE_FAIL,\n"
        "    STATUS_VERIFIED,\n"
        "    Verdict,\n"
        ")"
    )
    if old not in text:
        raise SystemExit("could not find .oracle import block in blood_oracle.py")
    shim = (
        "from dataclasses import field as _field\n\n"
        'ORACLE_SCHEMA = "onb.oracle.v1"\n'
        'STATUS_PARSE_FAIL = "parse_fail"\n'
        'STATUS_VERIFIED = "verified"\n\n\n'
        "@dataclass(frozen=True)\n"
        "class Verdict:\n"
        "    status: str\n"
        "    rank: float\n"
        "    blame_ids: Tuple[str, ...] = ()\n"
        '    feedback: Mapping[str, Any] = _field(default_factory=dict)\n\n'
        "    def __post_init__(self):\n"
        '        object.__setattr__(self, "status", str(self.status))\n'
        "        try:\n"
        '            object.__setattr__(self, "rank", float(self.rank))\n'
        "        except (TypeError, ValueError):\n"
        '            object.__setattr__(self, "rank", 0.0)\n'
        "        object.__setattr__(\n"
        '            self, "blame_ids", tuple(str(x) for x in (self.blame_ids or ()))\n'
        "        )\n"
        '        object.__setattr__(self, "feedback", dict(self.feedback or {}))\n\n'
        "    @property\n"
        "    def ok(self) -> bool:\n"
        '        return self.status in ("verified", "ok", "pass", "unique_sat", "consistent", "exec_ok")\n'
    )
    Path(dst).write_text(text.replace(old, shim), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit-sha", required=True)
    parser.add_argument("--work-dir", default="/home/vm/.cache/exp010_phase3b_kaggle")
    parser.add_argument("--repo", default=str(REPO_ROOT))
    parser.add_argument("--phase2-final", default=str(PHASE2_FINAL))
    parser.add_argument("--blood-repo", default=str(BLOOD_REPO))
    args = parser.parse_args(argv)

    repo = Path(args.repo).resolve()
    work = Path(args.work_dir).resolve()
    phase2_final = Path(args.phase2_final)
    blood_repo = Path(args.blood_repo)
    commit = str(args.commit_sha).strip()

    head = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != commit:
        raise SystemExit(f"HEAD {head} != requested commit {commit}")
    dirty = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain"], text=True
    ).strip()
    if dirty:
        raise SystemExit(f"worktree is not clean:\n{dirty}")

    dev_src = DATA_DIR / "dev.jsonl"
    test_src = DATA_DIR / "test.jsonl"
    rich_dev_src = DATA_DIR / "dev_rich_ctx.jsonl"
    rich_train_src = DATA_DIR / "train_tasks_rich_p3b.jsonl"
    std_train_src = DATA_DIR / "train_std_refresh_p3b.jsonl"
    audit_src = ARTIFACTS / "phase3b_data_audit.json"
    for p in (
        dev_src,
        test_src,
        rich_dev_src,
        rich_train_src,
        std_train_src,
        audit_src,
    ):
        if not p.is_file():
            raise SystemExit(f"missing required local file: {p}")
    dev_sha = sha256_file(dev_src)
    test_sha = sha256_file(test_src)  # whole-file only; never parsed
    if dev_sha != EXPECTED_DEV_SHA or test_sha != EXPECTED_TEST_SHA:
        raise SystemExit(f"sealed split hash mismatch dev={dev_sha} test={test_sha}")
    audit = json.loads(audit_src.read_text(encoding="utf-8"))
    if audit.get("zero_leak_audit", {}).get("zero_leakage_pass") is not True:
        raise SystemExit("Phase 3b data audit zero_leakage_pass is not true")
    rich_audit = audit.get("rich_train") or {}
    if rich_audit.get("selector_reads_gold_body") is not False:
        raise SystemExit("audit does not assert selector_reads_gold_body=False")
    if not (rich_audit.get("selector_invariance_probe") or {}).get("pass"):
        raise SystemExit("audit selector invariance probe did not pass")
    if rich_audit["hashes"]["train_tasks_rich_p3b.jsonl"] != sha256_file(rich_train_src):
        raise SystemExit("rich train file hash mismatch vs audit")
    if rich_audit["hashes"]["train_std_refresh_p3b.jsonl"] != sha256_file(std_train_src):
        raise SystemExit("std refresh file hash mismatch vs audit")
    rich_rows = [
        json.loads(line)
        for line in rich_train_src.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    std_rows = [
        json.loads(line)
        for line in std_train_src.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rich_rows) != int(rich_audit.get("rows") or -1):
        raise SystemExit("rich row count mismatch vs audit")
    if len(std_rows) != int(audit.get("std_refresh", {}).get("final", {}).get("rows") or -1):
        raise SystemExit("std row count mismatch vs audit")
    dev_rich_rows = [
        json.loads(line)
        for line in rich_dev_src.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(dev_rich_rows) != 40:
        raise SystemExit(f"expected 40 rich dev rows, got {len(dev_rich_rows)}")
    if any("gold_body" in r or "gold_body_sha256" in r for r in dev_rich_rows):
        raise SystemExit("dev_rich_ctx.jsonl contains gold fields; refusing")

    dataset_dir = work / "dataset"
    kernel_dir = work / "kernel"
    for d in (dataset_dir, kernel_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    uploaded_files = {}

    def flat_name(rel: str) -> str:
        return rel.replace("/", "__")

    def add_file(rel_dest: str, src: Path) -> None:
        staged = flat_name(rel_dest)
        dest = dataset_dir / staged
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        if dest.name in ("test.jsonl", "test.json"):
            raise SystemExit(f"refusing to stage sealed test file: {rel_dest}")
        uploaded_files[rel_dest] = {
            "staged_name": staged,
            "sha256": sha256_file(dest),
            "bytes": int(dest.stat().st_size),
        }

    add_file("dev.jsonl", dev_src)
    add_file("dev_rich_ctx.jsonl", rich_dev_src)
    add_file("train_tasks_rich_p3b.jsonl", rich_train_src)
    add_file("train_std_refresh_p3b.jsonl", std_train_src)
    add_file("phase3b_data_audit.json", audit_src)
    add_file("dataset.py", EXPERIMENT_DIR / "dataset.py")
    add_file("phase2_train.py", EXPERIMENT_DIR / "phase2_train.py")
    add_file("phase3a.py", EXPERIMENT_DIR / "phase3a.py")
    add_file("phase3a_eval.py", EXPERIMENT_DIR / "phase3a_eval.py")
    add_file("phase3b.py", EXPERIMENT_DIR / "phase3b.py")
    add_file("phase3b_train.py", EXPERIMENT_DIR / "phase3b_train.py")
    make_standalone_oracle(
        repo / "src" / "onb_swarm" / "blood_oracle.py",
        dataset_dir / "phase3a_blood_oracle.py",
    )
    uploaded_files["phase3a_blood_oracle.py"] = {
        "staged_name": "phase3a_blood_oracle.py",
        "sha256": sha256_file(dataset_dir / "phase3a_blood_oracle.py"),
        "bytes": int((dataset_dir / "phase3a_blood_oracle.py").stat().st_size),
    }

    for arm, expected_sha in EXPECTED_ADAPTER_SHA.items():
        stage_dir = phase2_final / arm / "stage_b_sft"
        adapter = stage_dir / "adapter_model.safetensors"
        if not adapter.is_file():
            raise SystemExit(f"missing Phase 2 adapter: {adapter}")
        actual = sha256_file(adapter)
        if actual != expected_sha:
            raise SystemExit(f"adapter SHA mismatch for {arm}: {actual} != {expected_sha}")
        for fname in ("adapter_model.safetensors", "adapter_config.json", "manifest.json"):
            add_file(
                f"phase2_adapters/{arm}/stage_b_sft/{fname}",
                stage_dir / fname,
            )

    sys.path.insert(0, str(EXPERIMENT_DIR))
    from dataset import package_sandbox_files  # type: ignore

    for prefix in PACKAGE_PREFIXES:
        pkg_dir = blood_repo / prefix
        files = package_sandbox_files({"prefix": prefix, "dir": pkg_dir}, blood_repo)
        for rel, text in files.items():
            key = f"blood_repo/{prefix}/{rel}"
            staged = flat_name(key)
            dest = dataset_dir / staged
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
            uploaded_files[key] = {
                "staged_name": staged,
                "sha256": sha256_file(dest),
                "bytes": int(dest.stat().st_size),
            }

    if (dataset_dir / "test.jsonl").exists():
        raise SystemExit("test.jsonl unexpectedly present in dataset dir")
    subdirs = [p for p in dataset_dir.iterdir() if p.is_dir()]
    if subdirs:
        raise SystemExit(f"dataset dir must be flat; found directories: {subdirs}")

    metadata = {
        "title": "onb-exp010-blood-phase3b-ctx",
        "id": DATASET_SLUG,
        "licenses": [{"name": "Apache-2.0"}],
        "description": (
            "EXP-010 Phase 3b Blood sealed TRAIN+DEV warm-start refresh pack "
            f"(source commit {commit}; pinned Blood v0.0.25 "
            "427981f4d5a53da52eaa1f70b75170bd23c2de46). Contains dev.jsonl, "
            "dev_rich_ctx.jsonl (no gold fields), rich-context train slice "
            "train_tasks_rich_p3b.jsonl, std.* refresh "
            "train_std_refresh_p3b.jsonl, saved Phase 2 Stage-B adapters as "
            "warm-start sources under phase2_adapters/, pinned tools/binsec + "
            "tools/blood-suggest package sources, and Phase 3b code. "
            "test.jsonl is NOT uploaded."
        ),
    }
    (dataset_dir / "dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    source_manifest = {
        "schema": "onb.blood_phase3b.source_manifest.v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_commit": commit,
        "kernel_slug": KERNEL_SLUG,
        "dataset_slug": DATASET_SLUG,
        "base_model": BASE_MODEL,
        "blood_repo_commit": "427981f4d5a53da52eaa1f70b75170bd23c2de46",
        "blood_tarball_sha256": BLOOD_TARBALL_SHA,
        "blood_bin_sha256": BLOOD_BIN_SHA,
        "phase2_adapter_model_sha256": EXPECTED_ADAPTER_SHA,
        "uploaded_files": uploaded_files,
        "uploaded_file_names": sorted(uploaded_files),
        "flat_staging": True,
        "excluded_files": ["test.jsonl", "test.json", "train.jsonl"],
        "test_jsonl_uploaded": False,
        "sealed_hashes": {"dev.jsonl": dev_sha, "test.jsonl": test_sha},
        "zero_leakage_pass": True,
        "dev_rich_rows": len(dev_rich_rows),
        "dev_rich_contains_gold_fields": False,
        "train_rich_rows": len(rich_rows),
        "train_std_rows": len(std_rows),
        "rich_sft_total_tokens": int(sum(int(r["sft_total_tokens"]) for r in rich_rows)),
        "rich_compile_plus_test_rows": int(
            sum(1 for r in rich_rows if r.get("is_compile_plus_test"))
        ),
        "std_tokens_per_epoch": int(
            audit.get("std_train_token_meta", {}).get("tokens_per_epoch") or 0
        ),
        "rich_sft_max_seq_len": int((rich_audit.get("max_seq_len") or 4096)),
        "std_max_seq_len": int(
            (audit.get("std_train_token_meta") or {}).get("max_seq_len") or 2048
        ),
        "data_audit_sha256": sha256_file(audit_src),
    }
    (dataset_dir / "phase3b_source_manifest.json").write_text(
        json.dumps(source_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    runner_template = EXPERIMENT_DIR / "kaggle_phase3b_runner.py"
    runner_text = runner_template.read_text(encoding="utf-8").replace(
        "__SOURCE_COMMIT__", commit
    )
    runner_path = kernel_dir / "runner.py"
    runner_path.write_text(runner_text, encoding="utf-8")
    kernel_metadata = {
        "id": KERNEL_SLUG,
        "title": "onb-swarm-exp010-phase3b",
        "code_file": "runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [DATASET_SLUG],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (kernel_dir / "kernel-metadata.json").write_text(
        json.dumps(kernel_metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest_out = work / "phase3b_source_manifest.json"
    manifest_out.write_text(
        json.dumps(source_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"staged commit={commit}")
    print(f"dataset_dir={dataset_dir}")
    print(f"kernel_dir={kernel_dir}")
    print(f"uploaded_file_count={len(uploaded_files)}")
    for name in sorted(uploaded_files):
        info = uploaded_files[name]
        print(
            f"  uploaded {name} -> {info['staged_name']}: {info['bytes']} bytes sha256={info['sha256']}"
        )
    print(f"runner_sha256={sha256_file(runner_path)}")
    print(f"test.jsonl uploaded: False (absent from {dataset_dir})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
