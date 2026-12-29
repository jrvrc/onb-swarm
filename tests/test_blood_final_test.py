"""CPU tests for EXP-010 final frozen test evaluation pipeline + context audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.blood_swarm import final_test_eval as fte  # noqa: E402
from experiments.blood_swarm.phase3a import RICH_EXTRA_TOKEN_CAP, RICH_PROMPT_TOKEN_CAP  # noqa: E402
from onb_swarm.blood_symbol_index import DEFAULT_STD_CACHE, load_std_entries  # noqa: E402
from onb_swarm.oracle import Verdict  # noqa: E402

BLOOD_REPO = Path("/home/vm/.cache/exp010_blood/blood")
BLOOD_BIN = Path("/home/vm/.cache/exp010_blood/bin/blood")
CONTEXT_AUDIT = (
    REPO_ROOT / "experiments/blood_swarm/artifacts/final_test_context_audit.json"
)
TEST_RICH = REPO_ROOT / "experiments/blood_swarm/data/test_rich_ctx.jsonl"


class _CharTok:
    def encode(self, text, add_special_tokens=False):
        return list(range(len(str(text))))


def test_final_test_context_audit_zero_leak_if_present():
    if not (CONTEXT_AUDIT.is_file() and TEST_RICH.is_file()):
        pytest.skip("final test context not built locally")
    audit = json.loads(CONTEXT_AUDIT.read_text(encoding="utf-8"))
    assert audit["n"] == 102
    assert audit["selector_reads_gold_body"] is False
    assert audit["test_rich_ctx_rows_contain_gold_fields"] is False
    assert audit["caps"] == {
        "max_extra_tokens": RICH_EXTRA_TOKEN_CAP,
        "max_prompt_tokens": RICH_PROMPT_TOKEN_CAP,
    }
    zlp = audit["zero_leak_proof"]
    assert zlp["selector_stub_gold_invariance_tasks_checked"] == 102
    assert zlp["selector_stub_gold_invariance_pass"] == 102
    assert zlp["selector_stub_gold_invariance_all_pass"] is True
    assert zlp["target_body_leak_count"] == 0
    assert zlp["zero_target_body_leaks"] is True
    rows = [
        json.loads(line)
        for line in TEST_RICH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 102
    assert not any("gold_body" in r or "gold_body_sha256" in r for r in rows)


def test_final_symbol_lookup_for_verdict_zero_gold_and_hint():
    if not (BLOOD_REPO / "std").is_dir():
        pytest.skip("pinned Blood std unavailable")
    entries, _meta = load_std_entries(BLOOD_REPO, cache_path=DEFAULT_STD_CACHE)
    verdict = Verdict(
        status="check_error",
        rank=0.25,
        blame_ids=("unbound_name:main.blood:2:5",),
        feedback={
            "stage": "check",
            "ok": False,
            "diagnostics": [
                {
                    "code": "unbound_name",
                    "file": "main.blood",
                    "line": 2,
                    "col": 5,
                    "message": (
                        "std.path.is_absolute is not bound; did you mean "
                        "std.path.OsPath.is_absolute?"
                    ),
                    "hint": "",
                }
            ],
        },
    )
    task = {
        "task_id": "pkg::main.blood::target::0",
        "package": "pkg",
        "file": "main.blood",
        "mode": "compile",
        "target_name": "target",
        "target_inner_start": 0,
        "target_inner_end": 1,
        "gold_body": "SHOULD_NOT_BE_READ",
    }
    files = {
        "main.blood": (
            "namespace pkg;\n"
            "pub fn sibling(a: u64) -> u64 { a }\n"
            "pub fn target() -> u64 {\n"
            "    GOLD_SENTINEL_BODY\n"
            "}\n"
        )
    }
    # Give the function a real air-gap range for the package index.
    task["target_inner_start"] = files["main.blood"].index("GOLD_SENTINEL_BODY")
    task["target_inner_end"] = task["target_inner_start"] + len("GOLD_SENTINEL_BODY")
    rec, idx = fte.build_symbol_lookup_for_verdict(
        verdict=verdict,
        task=task,
        files=files,
        index=None,
        std_entries=entries,
        blood_repo=BLOOD_REPO,
        tokenizer=_CharTok(),
    )
    assert rec is not None and idx is not None
    assert rec["injected"] is True
    assert "std.path.OsPath.is_absolute" in rec["top_names"]
    assert rec["hint_target_hit_at_8"] is True
    assert rec["index_metadata"]["gold_fields_read"] is False
    assert rec["index_metadata"]["indexed_packages"] == ["std", "pkg"]
    assert "GOLD_SENTINEL_BODY" not in json.dumps(rec)
    assert idx.lookup(verdict.feedback["diagnostics"][0]).top_names


def test_final_eval_pipeline_retry_and_autofix_on_cpu(monkeypatch, tmp_path):
    if not (BLOOD_BIN.is_file() and (BLOOD_REPO / "std").is_dir()):
        pytest.skip("pinned Blood binary/std unavailable")
    (tmp_path / "blood_repo").mkdir()
    (tmp_path / "blood_repo" / "std").symlink_to(
        BLOOD_REPO / "std", target_is_directory=True
    )
    pkg_dir = tmp_path / "blood_repo" / "t"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "package.blood").write_text(
        'Package {\n    name: "t"\n    src: "."\n}\n', encoding="utf-8"
    )
    source = (
        "namespace t;\n"
        "pub fn keep(x: u64) -> u64 {\n"
        "    PLACEHOLDER_TOKEN\n"
        "}\n"
    )
    (pkg_dir / "main.blood").write_text(source, encoding="utf-8")
    inner = source.index("PLACEHOLDER_TOKEN")
    end = inner + len("PLACEHOLDER_TOKEN")
    rich_row = {
        "task_id": "t::main.blood::keep::0",
        "package": "t",
        "file": "main.blood",
        "mode": "compile",
        "target_name": "keep",
        "target_inner_start": inner,
        "target_inner_end": end,
        "test_names": [],
        "prompt": "Complete the Blood function `keep`. Return only body.",
        "prompt_tokens": 10,
        "base_prompt_tokens": 10,
    }
    data_path = tmp_path / "rich.jsonl"
    data_path.write_text(json.dumps(rich_row) + "\n", encoding="utf-8")

    def fake_load_eval_model(**kwargs):
        return None, _CharTok(), "cpu"

    gen_calls = {"n": 0}

    def fake_generate_once(model, tokenizer, prompt, device, **kwargs):
        gen_calls["n"] += 1
        if not kwargs.get("do_sample"):
            body = "missing_ident"
        else:
            body = "x"
        return {
            "rendered_prompt": prompt,
            "input_tokens": 10,
            "max_new_tokens": kwargs["max_new_tokens"],
            "do_sample": bool(kwargs.get("do_sample")),
            "temperature": 0.0 if not kwargs.get("do_sample") else kwargs.get("temperature"),
            "top_p": kwargs.get("top_p"),
            "top_k": kwargs.get("top_k"),
            "seed": kwargs.get("seed"),
            "generated_token_ids": [1, 2],
            "generated_tokens": 2,
            "hit_max_new_tokens": False,
            "generated_text": f"```\n{body}\n```",
            "generated_text_clean": f"```\n{body}\n```",
            "wall_s": 0.01,
        }

    monkeypatch.setattr(fte, "load_eval_model", fake_load_eval_model)
    monkeypatch.setattr(fte, "generate_once", fake_generate_once)
    out_dir = tmp_path / "out"
    rc = fte.main(
        [
            "--arm",
            "test_arm",
            "--data-jsonl",
            str(data_path),
            "--blood-repo",
            str(tmp_path / "blood_repo"),
            "--blood-bin",
            str(BLOOD_BIN),
            "--adapter-dir",
            "",
            "--out-dir",
            str(out_dir),
            "--model",
            "tiny",
            "--max-new-tokens",
            "16",
            "--max-retries",
            "1",
            "--autofix",
            "--symbol-index",
            "--repair",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "arm_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["n_completed"] == 1
    assert summary["pass1"]["rank_distribution"]["0.25"] == 1
    assert summary["final"]["rank_distribution"]["1.00"] == 1
    assert summary["repair"]["zero_regressions_ok"] is True
    assert summary["autofix_tool"]["zero_regressions_ok"] is True
    assert gen_calls["n"] == 2
    assert (out_dir / "pass1_preds.jsonl").is_file()
    assert (out_dir / "autofix_preds.jsonl").is_file()
    assert (out_dir / "retry_preds.jsonl").is_file()
    assert (out_dir / "final_preds.jsonl").is_file()
    assert (out_dir / "checkpoint.json").is_file()
