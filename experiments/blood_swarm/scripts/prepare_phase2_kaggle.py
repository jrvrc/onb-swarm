#!/usr/bin/env python
"""Stage the private EXP-010 Phase 2 Kaggle dataset + private T4x2 kernel.

Safeguards:
* Never copies ``test.jsonl`` (asserts absent on disk and in manifest).
* Verifies sealed ``dev.jsonl`` / ``test.jsonl`` SHA256 against Phase 1.5.
* Verifies git HEAD equals ``--commit-sha`` and worktree is clean.
* Generates a source manifest with hashes for every uploaded file.
* Substitutes the pinned commit into the kernel runner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
KERNEL_SLUG = "jrvrc123/onb-swarm-exp010-blood-train"
DATASET_SLUG = "jrvrc123/onb-exp010-blood-ph2-corpus"
BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
EXPECTED_DEV_SHA = "10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2"
EXPECTED_TEST_SHA = "f04ae1480efd1c35a784f451e78ecbebaebb68aa5f7a96ce9e1901f006415d61"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit-sha", required=True)
    parser.add_argument(
        "--work-dir", default="/home/vm/.cache/exp010_phase2_kaggle"
    )
    parser.add_argument("--repo", default=str(REPO_ROOT))
    args = parser.parse_args(argv)
    repo = Path(args.repo).resolve()
    work = Path(args.work_dir).resolve()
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

    data_dir = repo / "experiments" / "blood_swarm" / "data"
    artifacts = repo / "experiments" / "blood_swarm" / "artifacts"
    exp_dir = repo / "experiments" / "blood_swarm"

    dev_src = data_dir / "dev.jsonl"
    test_src = data_dir / "test.jsonl"
    if not dev_src.is_file() or not test_src.is_file():
        raise SystemExit("missing dev.jsonl or test.jsonl for sealed hash check")
    dev_sha = sha256_file(dev_src)
    test_sha = sha256_file(test_src)
    if dev_sha != EXPECTED_DEV_SHA or test_sha != EXPECTED_TEST_SHA:
        raise SystemExit(
            f"sealed split hash mismatch dev={dev_sha} test={test_sha}"
        )

    dataset_dir = work / "dataset"
    kernel_dir = work / "kernel"
    for d in (dataset_dir, kernel_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    upload_map = {
        "train_syntax_cpt.jsonl": data_dir / "train_syntax_cpt.jsonl",
        "train_tasks_v2.jsonl": data_dir / "train_tasks_v2.jsonl",
        "dev.jsonl": data_dir / "dev.jsonl",
        "split_manifest_v2.json": artifacts / "split_manifest_v2.json",
        "token_counts.json": artifacts / "token_counts.json",
        "phase2_train.py": exp_dir / "phase2_train.py",
    }
    uploaded_files = {}
    for name, src in upload_map.items():
        if not src.is_file():
            raise SystemExit(f"missing source file: {src}")
        if "test" in name.lower() and name != "token_counts.json":
            raise SystemExit(f"refusing to upload test-like file: {name}")
        dest = dataset_dir / name
        shutil.copy2(src, dest)
        uploaded_files[name] = {
            "sha256": sha256_file(dest),
            "bytes": int(dest.stat().st_size),
        }
    if (dataset_dir / "test.jsonl").exists():
        raise SystemExit("test.jsonl unexpectedly present in dataset dir")

    metadata = {
        "title": "onb-exp010-blood-ph2-corpus",
        "id": DATASET_SLUG,
        "licenses": [{"name": "Apache-2.0"}],
        "description": (
            "EXP-010 Phase 2 Blood sealed TRAIN+DEV corpus only "
            f"(source commit {commit}; pinned Blood v0.0.25 "
            "427981f4d5a53da52eaa1f70b75170bd23c2de46). "
            "Contains train_syntax_cpt.jsonl, train_tasks_v2.jsonl, "
            "dev.jsonl, split_manifest_v2.json, token_counts.json, "
            "phase2_train.py. test.jsonl is NOT uploaded."
        ),
    }
    (dataset_dir / "dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    source_manifest = {
        "schema": "onb.blood_phase2.source_manifest.v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_commit": commit,
        "kernel_slug": KERNEL_SLUG,
        "dataset_slug": DATASET_SLUG,
        "base_model": BASE_MODEL,
        "uploaded_files": uploaded_files,
        "uploaded_file_names": sorted(uploaded_files),
        "excluded_files": ["test.jsonl", "test.json", "train.jsonl"],
        "test_jsonl_uploaded": False,
        "sealed_hashes": {"dev.jsonl": dev_sha, "test.jsonl": test_sha},
    }
    (dataset_dir / "phase2_source_manifest.json").write_text(
        json.dumps(source_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    runner_template = exp_dir / "kaggle_phase2_runner.py"
    runner_text = runner_template.read_text(encoding="utf-8").replace(
        "__SOURCE_COMMIT__", commit
    )
    runner_path = kernel_dir / "runner.py"
    runner_path.write_text(runner_text, encoding="utf-8")
    kernel_metadata = {
        "id": KERNEL_SLUG,
        "title": "onb-swarm-exp010-blood-train",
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
    manifest_out = work / "phase2_source_manifest.json"
    manifest_out.write_text(
        json.dumps(source_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"staged commit={commit}")
    print(f"dataset_dir={dataset_dir}")
    print(f"kernel_dir={kernel_dir}")
    for name in sorted(uploaded_files):
        info = uploaded_files[name]
        print(f"  uploaded {name}: {info['bytes']} bytes sha256={info['sha256']}")
    print(f"runner_sha256={sha256_file(runner_path)}")
    print(f"test.jsonl uploaded: False (absent from {dataset_dir})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
