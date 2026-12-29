"""CPU-only contract tests for EXP-010 Phase 3b data prep + warm-start trainer."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.blood_swarm import phase2_train as p2  # noqa: E402
from experiments.blood_swarm import phase3a, phase3b  # noqa: E402
from experiments.blood_swarm import phase3b_train as p3bt  # noqa: E402
from experiments.blood_swarm.dataset import package_sandbox_files, sha256_file  # noqa: E402

BLOOD_REPO = Path("/home/vm/.cache/exp010_blood/blood")
DATA_DIR = REPO_ROOT / "experiments/blood_swarm/data"
DEV_PATH = DATA_DIR / "dev.jsonl"
TEST_PATH = DATA_DIR / "test.jsonl"
RICH_PATH = DATA_DIR / "train_tasks_rich_p3b.jsonl"
STD_PATH = DATA_DIR / "train_std_refresh_p3b.jsonl"
AUDIT_PATH = REPO_ROOT / "experiments/blood_swarm/artifacts/phase3b_data_audit.json"
TRAIN_TASKS_PATH = DATA_DIR / "train_tasks_v2.jsonl"


@pytest.fixture(scope="module")
def qwen_tokenizer():
    try:
        tok = p2.load_tokenizer("Qwen/Qwen2.5-Coder-1.5B-Instruct")
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"local Qwen tokenizer unavailable: {exc}")
    return tok


def _tiny_model(vocab_size: int = 128, num_layers: int = 4):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        use_cache=False,
    )
    torch.manual_seed(321)
    return Qwen2ForCausalLM(cfg), cfg


def test_phase3b_sealed_hashes_and_config():
    if not (DEV_PATH.is_file() and TEST_PATH.is_file()):
        pytest.skip("sealed splits not present")
    assert sha256_file(DEV_PATH) == phase3b.EXPECTED_DEV_SHA256
    # Whole-file SHA256 integrity only; test.jsonl is never parsed or loaded.
    assert sha256_file(TEST_PATH) == phase3b.EXPECTED_TEST_SHA256
    assert phase3b.STD_REFRESH_LR < p2.CPT_LR
    assert phase3b.RICH_SFT_LR < p2.SFT_LR
    assert phase3b.RICH_SFT_MAX_SEQ_LEN == 4096
    assert phase3b.STD_MAX_SEQ_LEN == 2048
    assert phase3b.P3B_SOURCE_ARM == {
        "arm_a_fork_p3b": "arm_a_fork",
        "arm_b_full_p3b": "arm_b_full",
    }


def test_phase3b_rich_sft_target_only_masking_and_filters(qwen_tokenizer, tmp_path):
    prompt = "Complete the Blood function `f` with the helper signature block."
    gold = "    let x: u64 = 1u64\n    x"
    path = tmp_path / "rich_mini.jsonl"
    rows = [
        {
            "sample_id": "keep#0",
            "task_id": "keep",
            "split": "train",
            "verified": True,
            "prompt": prompt,
            "gold_body": gold,
            "is_compile_plus_test": True,
        },
        {
            "sample_id": "unverified#0",
            "task_id": "unverified",
            "split": "train",
            "verified": False,
            "prompt": prompt,
            "gold_body": gold,
        },
        {
            "sample_id": "othersplit#0",
            "task_id": "othersplit",
            "split": "dev",
            "verified": True,
            "prompt": prompt,
            "gold_body": gold,
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    items, meta = p3bt.build_rich_sft_items(path, qwen_tokenizer, max_seq_len=2048)
    assert len(items) == 1
    assert meta["items"] == 1
    assert meta["skipped_unverified"] == 1
    assert meta["skipped_other_split"] == 1
    assert meta["compile_plus_test_items"] == 1
    ids, labels = items[0]
    assert len(ids) == len(labels) == meta["total_tokens"]
    prompt_len = int(meta["prompt_tokens"])
    assert int((labels[:prompt_len] == -100).sum()) == prompt_len
    assert (labels[prompt_len:] != -100).all()
    assert labels[prompt_len:].tolist() == ids[prompt_len:].tolist()
    assert prompt not in qwen_tokenizer.decode(
        [int(x) for x in labels.tolist() if x != -100], skip_special_tokens=False
    )
    assert gold in qwen_tokenizer.decode(
        [int(x) for x in labels.tolist() if x != -100], skip_special_tokens=False
    )
    # Overlong rows are skipped, never silently truncated.
    items_short, meta_short = p3bt.build_rich_sft_items(path, qwen_tokenizer, max_seq_len=8)
    assert items_short == []
    assert meta_short["skipped_overlong"] == 1


def test_phase3b_selector_invariance_on_train_task(qwen_tokenizer):
    if not (TRAIN_TASKS_PATH.is_file() and (BLOOD_REPO / "apps/bawk2").is_dir()):
        pytest.skip("train_tasks_v2 / pinned Blood repo not present")
    rows = [
        json.loads(line)
        for line in TRAIN_TASKS_PATH.read_text(encoding="utf-8").splitlines()[:200]
        if line.strip()
    ]
    task = next(
        r
        for r in rows
        if r.get("verified") is True and r.get("package") == "apps/bawk2"
    )
    files = package_sandbox_files(
        {"prefix": task["package"], "dir": BLOOD_REPO / task["package"]}, BLOOD_REPO
    )
    stub = copy.deepcopy(task)
    stub["gold_body"] = "\n    // P3B_TRAIN_STUB_SENTINEL\n    .None\n"
    stub["gold_body_sha256"] = "0" * 64
    gold = copy.deepcopy(task)
    gold["gold_body"] = "\n    // P3B_TRAIN_GOLD_SENTINEL\n    .None\n"
    with phase3b.phase3a_safe_parser():
        res_gold = phase3a.select_helper_signatures(gold, files, qwen_tokenizer)
        res_stub = phase3a.select_helper_signatures(stub, files, qwen_tokenizer)
    assert res_gold["rich_prompt"] == res_stub["rich_prompt"]
    assert res_gold["helper_section"] == res_stub["helper_section"]
    assert res_gold["selected_sibling"] == res_stub["selected_sibling"]
    assert "P3B_TRAIN_GOLD_SENTINEL" not in res_gold["rich_prompt"]
    assert "P3B_TRAIN_STUB_SENTINEL" not in res_stub["rich_prompt"]
    # Source-file target body sentinel mutation leaves selector output identical.
    raw = files[task["file"]]
    inner_s = int(task["target_inner_start"])
    inner_e = int(task["target_inner_end"])
    body_len = inner_e - inner_s
    sentinel = "// P3B_SRC_BODY_SECRET_XYZ"
    replacement = (sentinel * (body_len // len(sentinel) + 1))[:body_len]
    mutated = dict(files)
    mutated[task["file"]] = raw[:inner_s] + replacement + raw[inner_e:]
    with phase3b.phase3a_safe_parser():
        res_mut = phase3a.select_helper_signatures(task, mutated, qwen_tokenizer)
    assert res_mut["rich_prompt"] == res_gold["rich_prompt"]
    assert "P3B_SRC_BODY_SECRET_XYZ" not in res_mut["rich_prompt"]


def test_phase3b_built_data_audit_zero_leak_and_counts():
    if not (RICH_PATH.is_file() and STD_PATH.is_file() and AUDIT_PATH.is_file()):
        pytest.skip("Phase 3b data not built")
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    leak = audit["zero_leak_audit"]
    assert leak["zero_leakage_pass"] is True
    assert leak["rich_train"]["package_overlap"]["count"] == 0
    assert leak["rich_train"]["file_overlap"]["count"] == 0
    assert leak["rich_train"]["body_hash_overlap"]["count"] == 0
    assert leak["rich_train"]["prompt_scan"]["body_substring_hit_count"] == 0
    assert leak["rich_train"]["gold_body_scan"]["body_substring_hit_count"] == 0
    assert leak["rich_train"]["devtest_package_prefix_mentions_in_text"] == 0
    assert leak["std_refresh"]["package_overlap"]["count"] == 0
    assert leak["std_refresh"]["file_overlap"]["count"] == 0
    assert leak["std_refresh"]["body_hash_overlap"]["count"] == 0
    assert leak["std_refresh"]["text_scan"]["body_substring_hit_count"] == 0
    assert leak["std_refresh"]["devtest_package_prefix_mentions_in_text"] == 0
    assert leak["test_jsonl_parsed_loaded_trained_evaluated"] is False
    rich_audit = audit["rich_train"]
    assert rich_audit["selector_reads_gold_body"] is False
    assert rich_audit["selector_invariance_probe"]["pass"] is True
    assert rich_audit["hashes"]["train_tasks_rich_p3b.jsonl"] == sha256_file(RICH_PATH)
    assert rich_audit["hashes"]["train_std_refresh_p3b.jsonl"] == sha256_file(STD_PATH)
    rows = [json.loads(l) for l in RICH_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    std_rows = [json.loads(l) for l in STD_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == rich_audit["rows"]
    assert len(std_rows) == audit["std_refresh"]["final"]["rows"]
    assert all(r["verified"] is True and r["split"] == "train" for r in rows)
    assert all(r["package"] not in phase3b.DEV_TEST_EXCLUDED_PACKAGES for r in rows)
    assert all(r["package"] == "std" for r in std_rows)
    assert all(int(r["prompt_tokens"]) <= phase3a.RICH_PROMPT_TOKEN_CAP + 4 for r in rows)
    assert all(int(r["sft_total_tokens"]) <= phase3b.RICH_SFT_MAX_SEQ_LEN for r in rows)
    test_rows = [r for r in rows if r.get("is_compile_plus_test")]
    assert len(test_rows) == 33
    assert len({r["task_id"] for r in test_rows}) == 11
    std_meta = audit["std_train_token_meta"]
    assert 800_000 <= int(std_meta["tokens_per_epoch"]) <= 1_500_000
    assert int(std_meta["truncated_to_max_seq_len"]) == 0
    assert audit["std_refresh"]["final"]["kind_counts"].get("api_signatures", 0) > 0


def test_phase3b_warm_start_loader_and_two_stage_training_cpu(qwen_tokenizer, tmp_path):
    vocab_size = int(len(qwen_tokenizer))
    arm_cfg = {
        "name": "arm_a_fork_p3b",
        "layers": [2, 3],
        "num_layers": 4,
        "lora_rank": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
    }
    # Save a Phase 2-style adapter from a tiny model with the same scope.
    src_model, _ = _tiny_model(vocab_size=vocab_size, num_layers=4)
    peft_src, _cfg = p2.apply_lora(
        src_model,
        layers=[2, 3],
        lora_rank=4,
        lora_alpha=8,
        lora_dropout=0.0,
        gradient_checkpointing=False,
    )
    adapter_dir = tmp_path / "phase2_adapter"
    peft_src.save_pretrained(adapter_dir, safe_serialization=True)
    src_sha_before = sha256_file(adapter_dir / "adapter_model.safetensors")

    # Warm-start loader onto a fresh tiny base.
    fresh_base, _ = _tiny_model(vocab_size=vocab_size, num_layers=4)
    fixed_ids = torch.tensor([[10, 11, 12, 13]], dtype=torch.long)
    loaded, scope, lora_info, drift, warm_check = p3bt.load_warm_start_model(
        model_name="tiny",
        adapter_dir=adapter_dir,
        source_arm="arm_a_fork",
        device=torch.device("cpu"),
        fixed_ids=fixed_ids,
        arm_config_override=arm_cfg,
        base_model_override=fresh_base,
    )
    assert scope["scope_ok"] is True
    assert scope["trainable_layers"] == [2, 3]
    assert scope["lora_module_layers"] == [2, 3]
    assert scope["frozen_prefix_wrapped_layers"] == [0, 1]
    assert warm_check["verified"] is True
    assert drift == 0.0
    assert lora_info["warm_start_source_arm"] == "arm_a_fork"

    # Two-stage warm-start training end-to-end on CPU tiny model.
    std_items = [
        torch.tensor([10, 11, 12, 13, 14, 15, 16, 17], dtype=torch.int32)
        for _ in range(2)
    ]
    ids_a = torch.tensor([10, 11, 12, 30, 31, 32, 33], dtype=torch.int32)
    labels_a = torch.tensor([-100, -100, -100, 30, 31, 32, 33], dtype=torch.int32)
    rich_items = [(ids_a, labels_a), (ids_a, labels_a)]
    fresh_base2, _ = _tiny_model(vocab_size=vocab_size, num_layers=4)
    out_dir = tmp_path / "arm_a_fork_p3b"
    result = p3bt.run_warm_start_training(
        arm_name="arm_a_fork_p3b",
        data_dir=tmp_path,
        out_dir=out_dir,
        model_name="tiny",
        seed=17,
        commit_sha="tests-p3b",
        deadline_hours=1.0,
        grad_accum=1,
        source_adapter_dir=adapter_dir,
        std_jsonl=tmp_path / "missing_std.jsonl",
        rich_jsonl=tmp_path / "missing_rich.jsonl",
        std_lr=2e-5,
        rich_lr=3e-5,
        tokenizer_override=qwen_tokenizer,
        base_model_override=fresh_base2,
        arm_config_override=arm_cfg,
        std_items_override=std_items,
        rich_items_override=rich_items,
        max_steps_override_per_stage=1,
    )
    assert result["status"] == "completed"
    assert result["scope"]["scope_ok"] is True
    assert result["warm_start"]["verified"] is True
    assert result["idle_drift"] == 0.0
    assert result["amp_stats"]["nan_inf_hits"] == 0
    assert result["amp_stats"]["floor_hits"] == 0
    assert result["stages"]["stage_std_refresh"]["status"] == "completed"
    assert result["stages"]["stage_rich_sft"]["status"] == "completed"
    assert result["stages"]["stage_std_refresh"]["steps_completed"] == 1
    assert result["stages"]["stage_rich_sft"]["steps_completed"] == 1
    for stage_name, expect_mask in (
        ("stage_std_refresh", "none_all_tokens"),
        ("stage_rich_sft", "target_plus_eos_only_prompt_minus100"),
    ):
        stage_dir = out_dir / stage_name
        assert (stage_dir / "adapter_model.safetensors").is_file()
        assert (stage_dir / "adapter_config.json").is_file()
        assert (stage_dir / "train_config.json").is_file()
        assert (stage_dir / "manifest.json").is_file()
        manifest = json.loads((stage_dir / "manifest.json").read_text())
        assert manifest["schema"] == p3bt.SCHEMA
        assert manifest["decision"]["loss_masking"] == expect_mask
        assert manifest["warm_start"]["verified"] is True
        assert manifest["scope"]["scope_ok"] is True
        assert manifest["idle_drift"] == 0.0
        assert manifest["adapter_model_sha256"] == sha256_file(
            stage_dir / "adapter_model.safetensors"
        )
        curve = [
            json.loads(line)
            for line in (stage_dir / "loss_curve.jsonl").read_text().splitlines()
            if line.strip()
        ]
        assert len(curve) == 1
        assert curve[0]["grads_finite"] is True
    assert (out_dir / "train_result.json").is_file()
    assert (out_dir / "final_adapter.json").is_file()
    final_adapter = out_dir / "final_adapter.json"
    fa = json.loads(final_adapter.read_text())
    assert fa["stage"] == "stage_rich_sft"
    assert fa["adapter_model_sha256"] == sha256_file(
        out_dir / "stage_rich_sft" / "adapter_model.safetensors"
    )
    # Source Phase 2 adapter file was never modified.
    assert sha256_file(adapter_dir / "adapter_model.safetensors") == src_sha_before

    # Saved final adapter loads cleanly onto a fresh tiny base.
    from peft import PeftModel

    fresh_eval, _ = _tiny_model(vocab_size=vocab_size, num_layers=4)
    reloaded = PeftModel.from_pretrained(fresh_eval, out_dir / "stage_rich_sft")
    reloaded.eval()
    with torch.no_grad():
        logits = reloaded(input_ids=torch.tensor([[10, 11, 12]])).logits
    assert logits.shape[:2] == (1, 3)
