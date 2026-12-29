#!/usr/bin/env python3
"""Stage the private EXP-010 FINAL test Kaggle dataset + private T4x2 kernel.

Safeguards:
* Verifies git HEAD equals ``--commit-sha`` and worktree is clean.
* Verifies sealed ``test.jsonl`` / ``dev.jsonl`` SHA256 and frozen Phase 3a
  ``test_rich_ctx.jsonl`` audit (n=102, selector(stub)==selector(gold) 102/102,
  zero target-body leaks, no gold fields).
* Verifies frozen Phase 3b adapter SHA256s and pinned Blood binary/repo commit
  (never retrains or modifies adapters).
* Stages flat private dataset containing sealed test.jsonl (for final one-shot
  eval only), test_rich_ctx.jsonl, frozen adapters, pinned std/ + test-package
  sources, minimal runtime code and manifest.  No training data is staged.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
EXPERIMENT_DIR = REPO_ROOT / "experiments" / "blood_swarm"
DATA_DIR = EXPERIMENT_DIR / "data"
ARTIFACTS = EXPERIMENT_DIR / "artifacts"
SRC_ONB = REPO_ROOT / "src" / "onb_swarm"
KERNEL_SLUG = "jrvrc123/onb-swarm-exp010-final-test"
DATASET_SLUG = "jrvrc123/onb-exp010-blood-final-test-ctx"
BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
EXPECTED_DEV_SHA = "10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2"
EXPECTED_TEST_SHA = "f04ae1480efd1c35a784f451e78ecbebaebb68aa5f7a96ce9e1901f006415d61"
EXPECTED_P3B_ADAPTER_SHA = {
    "arm_a_fork_p3b": "6dc5e9323a2fb3a9dadde2ed850fb0eba56e7b3ad1ecf77f0e54435ae7880df1",
    "arm_b_full_p3b": "f224295b8267dd1ef133dc8aad7fc2defbe320601eb1516a2c7e6896b3f31b5e",
}
BLOOD_REPO = Path("/home/vm/.cache/exp010_blood/blood")
BLOOD_BIN = Path("/home/vm/.cache/exp010_blood/bin/blood")
BLOOD_REPO_COMMIT = "427981f4d5a53da52eaa1f70b75170bd23c2de46"
BLOOD_TARBALL_SHA = "0c5e90877eda2a174500dbe02f37b35b0c5e771a7e60919b3eb42cb517fd7e84"
BLOOD_BIN_SHA = "1b4f8035447afe307ce1c48239579948ddab8b0014e09f44661e7eafd63192de"
PHASE3B_FINAL = Path("/home/vm/.cache/exp010_phase3b/exp010_phase3b")

MINIMAL_ORACLE_PY = '''"""Minimal Verdict shim for the private EXP-010 final-test Kaggle dataset."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Tuple

ORACLE_SCHEMA = "onb.oracle.v1"
STATUS_VERIFIED = "verified"
STATUS_PARSE_FAIL = "parse_fail"


@dataclass(frozen=True)
class Verdict:
    status: str
    rank: float
    blame_ids: Tuple[str, ...] = ()
    feedback: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", str(self.status))
        try:
            object.__setattr__(self, "rank", float(self.rank))
        except (TypeError, ValueError):
            object.__setattr__(self, "rank", 0.0)
        object.__setattr__(
            self, "blame_ids", tuple(str(x) for x in (self.blame_ids or ()))
        )
        object.__setattr__(self, "feedback", dict(self.feedback or {}))

    @property
    def ok(self) -> bool:
        return self.status in (
            "verified", "ok", "pass", "unique_sat", "consistent", "exec_ok"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": ORACLE_SCHEMA,
            "status": self.status,
            "rank": float(self.rank),
            "blame_ids": list(self.blame_ids),
            "feedback": dict(self.feedback),
        }
'''


def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit-sha", required=True)
    parser.add_argument("--work-dir", default="/home/vm/.cache/exp010_final_test_kaggle")
    parser.add_argument("--repo", default=str(REPO_ROOT))
    parser.add_argument("--blood-repo", default=str(BLOOD_REPO))
    args = parser.parse_args(argv)

    repo = Path(args.repo).resolve()
    work = Path(args.work_dir).resolve()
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

    test_src = DATA_DIR / "test.jsonl"
    dev_src = DATA_DIR / "dev.jsonl"
    rich_test_src = DATA_DIR / "test_rich_ctx.jsonl"
    audit_src = ARTIFACTS / "final_test_context_audit.json"
    for p in (test_src, dev_src, rich_test_src, audit_src):
        if not p.is_file():
            raise SystemExit(f"missing required local file: {p}")
    test_sha = sha256_file(test_src)
    dev_sha = sha256_file(dev_src)
    if test_sha != EXPECTED_TEST_SHA:
        raise SystemExit(f"test.jsonl hash mismatch: {test_sha}")
    if dev_sha != EXPECTED_DEV_SHA:
        raise SystemExit(f"dev.jsonl hash mismatch: {dev_sha}")
    if sha256_file(BLOOD_BIN) != BLOOD_BIN_SHA:
        raise SystemExit("pinned Blood binary hash mismatch")
    repo_head = subprocess.check_output(
        ["git", "-C", str(blood_repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if repo_head != BLOOD_REPO_COMMIT:
        raise SystemExit(f"Blood repo commit mismatch: {repo_head}")

    audit = json.loads(audit_src.read_text(encoding="utf-8"))
    zlp = audit.get("zero_leak_proof") or {}
    if (
        audit.get("n") != 102
        or audit.get("selector_reads_gold_body") is not False
        or audit.get("test_rich_ctx_rows_contain_gold_fields") is not False
        or zlp.get("selector_stub_gold_invariance_all_pass") is not True
        or int(zlp.get("selector_stub_gold_invariance_pass") or 0) != 102
        or zlp.get("zero_target_body_leaks") is not True
        or int(zlp.get("target_body_leak_count", -1)) != 0
        or audit.get("test_jsonl_sha256") != EXPECTED_TEST_SHA
    ):
        raise SystemExit("final test context audit failed gate")
    rich_sha = sha256_file(rich_test_src)
    if audit.get("test_rich_ctx_sha256") != rich_sha:
        raise SystemExit("test_rich_ctx.jsonl hash mismatch vs audit")
    rich_rows = [
        json.loads(line)
        for line in rich_test_src.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rich_rows) != 102:
        raise SystemExit(f"expected 102 test_rich rows, got {len(rich_rows)}")
    if any("gold_body" in r or "gold_body_sha256" in r for r in rich_rows):
        raise SystemExit("test_rich_ctx.jsonl contains gold fields; refusing")

    dataset_dir = work / "dataset"
    kernel_dir = work / "kernel"
    for d in (dataset_dir, kernel_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    uploaded_files: Dict[str, Dict[str, object]] = {}

    def flat_name(rel: str) -> str:
        return rel.replace("/", "__")

    def add_file(rel_dest: str, src: Path) -> None:
        staged = flat_name(rel_dest)
        dest = dataset_dir / staged
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        uploaded_files[rel_dest] = {
            "staged_name": staged,
            "sha256": sha256_file(dest),
            "bytes": int(dest.stat().st_size),
        }

    def add_text(rel_dest: str, text: str) -> None:
        staged = flat_name(rel_dest)
        dest = dataset_dir / staged
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
        uploaded_files[rel_dest] = {
            "staged_name": staged,
            "sha256": sha256_file(dest),
            "bytes": int(dest.stat().st_size),
        }

    add_file("test.jsonl", test_src)
    add_file("test_rich_ctx.jsonl", rich_test_src)
    add_file("final_test_context_audit.json", audit_src)
    for code_name in (
        "dataset.py",
        "phase2_train.py",
        "phase3a.py",
        "phase3a_eval.py",
        "phase3c_tools.py",
        "final_test_eval.py",
    ):
        add_file(code_name, EXPERIMENT_DIR / code_name)
    add_text("onb_swarm/__init__.py", "")
    add_text("onb_swarm/oracle.py", MINIMAL_ORACLE_PY)
    for mod in ("blood_oracle.py", "blood_autofix.py", "blood_symbol_index.py"):
        add_file(f"onb_swarm/{mod}", SRC_ONB / mod)

    for arm, expected_sha in EXPECTED_P3B_ADAPTER_SHA.items():
        stage_dir = PHASE3B_FINAL / arm / "stage_rich_sft"
        adapter = stage_dir / "adapter_model.safetensors"
        if not adapter.is_file():
            raise SystemExit(f"missing Phase 3b adapter: {adapter}")
        actual = sha256_file(adapter)
        if actual != expected_sha:
            raise SystemExit(
                f"Phase 3b adapter SHA mismatch for {arm}: {actual} != {expected_sha}"
            )
        for fname in ("adapter_model.safetensors", "adapter_config.json", "manifest.json"):
            src = stage_dir / fname
            if not src.is_file():
                raise SystemExit(f"missing adapter artifact: {src}")
            add_file(f"phase3b_adapters/{arm}/stage_rich_sft/{fname}", src)

    sys.path.insert(0, str(EXPERIMENT_DIR))
    from dataset import package_sandbox_files  # type: ignore
    from onb_swarm.blood_symbol_index import _is_test_path  # type: ignore

    # Stage pinned std/ production sources bundled as one flat tarball (avoids
    # hundreds of tiny dataset files); runner extracts to logical blood_repo/std.
    std_root = blood_repo / "std"
    std_files = []
    for path in sorted(std_root.rglob("*.blood")):
        rel = path.relative_to(std_root).as_posix()
        if _is_test_path(rel):
            continue
        std_files.append((rel, path))
    std_tar = work / "std_sources.tar.gz"
    with tarfile.open(std_tar, "w:gz") as tf:
        for rel, path in std_files:
            ti = tf.gettarinfo(str(path), arcname=rel)
            ti.uid = 0
            ti.gid = 0
            ti.uname = "root"
            ti.gname = "root"
            ti.mtime = 0
            with path.open("rb") as fh:
                tf.addfile(ti, fh)
    add_file("blood_repo_std.tar.gz", std_tar)

    # Stage only packages referenced by the sealed test tasks (plus any nested
    # package roots handled by package_sandbox_files).
    test_packages = sorted({str(r["package"]) for r in rich_rows})
    for prefix in test_packages:
        pkg_dir = blood_repo / prefix
        if not (pkg_dir / "package.blood").is_file():
            raise SystemExit(f"missing pinned test package {prefix}: {pkg_dir}")
        files = package_sandbox_files({"prefix": prefix, "dir": pkg_dir}, blood_repo)
        for rel, text in files.items():
            key = f"blood_repo/{prefix}/{rel}"
            add_text(key, text)

    if any(p.is_dir() for p in dataset_dir.iterdir()):
        raise SystemExit("dataset dir must be flat")

    metadata = {
        "title": "onb-exp010-blood-final-test-ctx",
        "id": DATASET_SLUG,
        "licenses": [{"name": "Apache-2.0"}],
        "description": (
            "Private EXP-010 Blood FINAL frozen test pack "
            f"(source commit {commit}; pinned Blood v0.0.25 "
            "427981f4d5a53da52eaa1f70b75170bd23c2de46). Contains sealed "
            "test.jsonl (one-shot evaluation only), frozen test_rich_ctx.jsonl "
            "(Phase 3a selector, zero target-body leaks), frozen Phase 3b "
            "adapters, pinned std/ + 7 test-package sources, and inference "
            "runtime code. No training data."
        ),
    }
    (dataset_dir / "dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    source_manifest = {
        "schema": "onb.blood_final_test.source_manifest.v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_commit": commit,
        "kernel_slug": KERNEL_SLUG,
        "dataset_slug": DATASET_SLUG,
        "base_model": BASE_MODEL,
        "blood_repo_commit": BLOOD_REPO_COMMIT,
        "blood_tarball_sha256": BLOOD_TARBALL_SHA,
        "blood_bin_sha256": BLOOD_BIN_SHA,
        "phase3b_adapter_model_sha256": EXPECTED_P3B_ADAPTER_SHA,
        "uploaded_files": uploaded_files,
        "uploaded_file_names": sorted(uploaded_files),
        "flat_staging": True,
        "test_jsonl_uploaded": True,
        "test_jsonl_private_one_shot_eval_only": True,
        "sealed_hashes": {"dev.jsonl": dev_sha, "test.jsonl": test_sha},
        "dev_jsonl_sha256": dev_sha,
        "test_jsonl_sha256": test_sha,
        "test_rich_ctx_sha256": rich_sha,
        "context_audit_sha256": sha256_file(audit_src),
        "zero_leakage_pass": True,
        "selector_stub_gold_invariance_all_pass": True,
        "selector_stub_gold_invariance_pass": int(
            zlp.get("selector_stub_gold_invariance_pass") or 0
        ),
        "target_body_leak_count": int(zlp.get("target_body_leak_count", 0)),
        "n_test": len(rich_rows),
        "test_packages": test_packages,
        "std_source_file_count": len(std_files),
        "std_sources_tar_gz_sha256": sha256_file(std_tar),
        "std_source_files_sha256": {
            rel: sha256_file(path) for rel, path in std_files
        },
        "no_training": True,
    }
    (dataset_dir / "final_test_source_manifest.json").write_text(
        json.dumps(source_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    runner_template = EXPERIMENT_DIR / "kaggle_final_test_runner.py"
    runner_text = runner_template.read_text(encoding="utf-8").replace(
        "__SOURCE_COMMIT__", commit
    )
    runner_path = kernel_dir / "runner.py"
    runner_path.write_text(runner_text, encoding="utf-8")
    kernel_metadata = {
        "id": KERNEL_SLUG,
        "title": "onb-swarm-exp010-final-test",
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
    manifest_out = work / "final_test_source_manifest.json"
    manifest_out.write_text(
        json.dumps(source_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"staged commit={commit}")
    print(f"dataset_dir={dataset_dir}")
    print(f"kernel_dir={kernel_dir}")
    print(f"uploaded_file_count={len(uploaded_files)}")
    print(f"test_rich_ctx_sha256={rich_sha}")
    print(f"test_jsonl_sha256={test_sha}")
    print(f"runner_sha256={sha256_file(runner_path)}")
    print(f"test_packages={test_packages}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
