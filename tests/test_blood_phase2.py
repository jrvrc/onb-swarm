"""CPU tiny-model contract tests for EXP-010 Phase 2 Blood LoRA training."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.blood_swarm import phase2_train as p2  # noqa: E402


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
        max_position_embeddings=1024,
        use_cache=False,
    )
    torch.manual_seed(123)
    return Qwen2ForCausalLM(cfg), cfg


def test_phase2_lora_scope_idle_drift_and_frozen_prefix_no_grad():
    device = torch.device("cpu")
    model, _cfg = _tiny_model()
    ids = torch.randint(0, 128, (1, 16), dtype=torch.long)
    arm_cfg = {
        "name": "arm_a_fork",
        "layers": [2, 3],
        "num_layers": 4,
        "lora_rank": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
    }
    peft_model, scope, _lora_cfg, lora_info, drift = p2._prepare_model_and_lora(
        model_name="tiny",
        arm_cfg=arm_cfg,
        device=device,
        seed=7,
        fixed_ids=ids,
        lora_rank=4,
        lora_alpha=8,
        lora_dropout=0.0,
        gradient_checkpointing=True,
        model=model,
    )
    assert drift == 0.0
    assert scope["scope_ok"] is True
    assert scope["out_of_scope_params"] == 0
    assert scope["out_of_scope_module_count"] == 0
    assert scope["trainable_layers"] == [2, 3]
    assert scope["lora_module_layers"] == [2, 3]
    assert scope["frozen_prefix_wrapped_layers"] == [0, 1]
    assert scope["trainable_params"] > 0
    assert lora_info["lora_layers"] == [2, 3]

    # A scope leak must be detected.
    leaked = p2.check_trainable_scope(peft_model, [0, 1], total_layers=4)
    assert leaked["scope_ok"] is False
    assert leaked["out_of_scope_params"] == scope["trainable_params"]

    layers = p2.get_base_layers(peft_model)
    reqgrads = {}

    def hook(idx):
        def _h(_mod, _inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            reqgrads[idx] = bool(hidden.requires_grad)

        return _h

    for idx in range(4):
        layers[idx].register_forward_hook(hook(idx))
    peft_model.train()
    out = peft_model(input_ids=ids, labels=ids)
    out.loss.backward()
    assert reqgrads == {0: False, 1: False, 2: True, 3: True}
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    assert trainable and all(p.grad is not None for p in trainable)
    frozen_with_grad = [
        n
        for n, p in peft_model.named_parameters()
        if not p.requires_grad and p.grad is not None
    ]
    assert frozen_with_grad == []
    assert all(p.grad is None for p in peft_model.parameters() if not p.requires_grad)


def test_phase2_sft_target_only_mask_and_verified_filter(qwen_tokenizer, tmp_path):
    eos = int(qwen_tokenizer.eos_token_id)
    prompt = "Complete the Blood function `f`. Return only the body."
    gold = "    let x: u64 = 1u64\n    x"
    example = p2.build_sft_example(qwen_tokenizer, prompt, gold, max_seq_len=2048)
    assert example is not None
    ids, labels, meta = example
    assert len(ids) == len(labels) == meta["total_tokens"]
    prompt_len = meta["prompt_tokens"]
    assert prompt_len > 0 and meta["target_tokens"] > 0
    assert int((labels[:prompt_len] == -100).sum()) == prompt_len
    assert (labels[prompt_len:] != -100).all()
    assert labels[prompt_len:].tolist() == ids[prompt_len:].tolist()
    assert int(ids[-1]) == eos
    visible = [int(x) for x in labels.tolist() if x != -100]
    decoded = qwen_tokenizer.decode(visible, skip_special_tokens=False)
    assert gold in decoded
    assert prompt not in decoded
    # Ensure the prompt itself is not in the unmasked label span.
    prompt_prefix_ids = qwen_tokenizer(
        p2.render_prompt(qwen_tokenizer, prompt), add_special_tokens=False
    )["input_ids"]
    assert ids[:prompt_len].tolist() == prompt_prefix_ids

    path = tmp_path / "mini.jsonl"
    rows = [
        {
            "split": "train",
            "verified": True,
            "prompt": prompt,
            "gold_body": gold,
            "task_id": "t::keep",
        },
        {
            "split": "train",
            "verified": False,
            "prompt": prompt,
            "gold_body": gold,
            "task_id": "t::unverified",
        },
        {
            "split": "test",
            "verified": True,
            "prompt": prompt,
            "gold_body": gold,
            "task_id": "t::sealed",
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    items, meta2 = p2.build_sft_items(
        path, qwen_tokenizer, max_seq_len=2048, verified_only=True
    )
    assert meta2["items"] == 1
    assert meta2["skipped_unverified"] == 1
    assert meta2["skipped_other_split"] == 1
    assert len(items) == 1
    # Overlong rows are skipped and logged, never silently truncated.
    items_short, meta_short = p2.build_sft_items(
        path, qwen_tokenizer, max_seq_len=8, verified_only=True
    )
    assert items_short == []
    assert meta_short["skipped_overlong"] == 1


def test_phase2_real_train_data_sanity_counts():
    data_dir = REPO_ROOT / "experiments/blood_swarm/data"
    tasks_path = data_dir / "train_tasks_v2.jsonl"
    cpt_path = data_dir / "train_syntax_cpt.jsonl"
    dev_path = data_dir / "dev.jsonl"
    test_path = data_dir / "test.jsonl"
    if not all(p.is_file() for p in (tasks_path, cpt_path, dev_path, test_path)):
        pytest.skip("generated EXP-010 data not present")
    rows = p2.read_jsonl(tasks_path)
    assert len(rows) == 5828
    verified = [r for r in rows if r.get("verified") is True]
    assert len(verified) == 5567
    assert all(str(r.get("split")) == "train" for r in rows)
    assert len(p2.read_jsonl(cpt_path)) == 1548
    assert len(p2.read_jsonl(dev_path)) == 40
    assert len(p2.read_jsonl(test_path)) == 102
    # bare Ok/Err occurrences in task prompts are declarations/comments only.
    import re

    pat = re.compile(r"(?<![.\w])(?:Ok|Err)\s*\(")
    hits = 0
    for row in rows:
        hits += len(pat.findall(row.get("prompt") or ""))
    assert hits == 85


def test_phase2_amp_guard_fail_fast_rules():
    guard = p2.AmpGuard(device=torch.device("cpu"))
    with pytest.raises(p2.AmpAbort):
        for _ in range(3):
            guard.record_nonfinite_loss()
    assert guard.nonfinite_loss_hits == 3
    guard.record_finite_step()
    with pytest.raises(p2.AmpAbort):
        for _ in range(3):
            guard.record_nonfinite_grad()
    assert guard.nonfinite_grad_hits == 3
    guard.record_finite_step()

    class _FakeScaler:
        def get_scale(self):
            return 1.0

    floor_guard = p2.AmpGuard(device=torch.device("cpu"))
    floor_guard.scaler = _FakeScaler()  # type: ignore[assignment]
    with pytest.raises(p2.AmpAbort, match="floor"):
        floor_guard.after_update()
    assert floor_guard.floor_hits == 1
    assert guard.stats()["min_scale_floor"] == 1.0
    assert guard.stats()["init_scale"] == 128.0
    assert p2.lr_for_step(0, 100, 1e-4) == pytest.approx(1e-4 / 5)
    assert 0.0 < p2.lr_for_step(99, 100, 1e-4) <= 1e-4


def test_phase2_cpu_tiny_end_to_end_train_save_dev_gen(qwen_tokenizer, tmp_path):
    device = torch.device("cpu")
    vocab_size = int(len(qwen_tokenizer))
    tiny, _cfg = _tiny_model(vocab_size=vocab_size, num_layers=4)
    arm_cfg = {
        "name": "arm_a_fork",
        "layers": [2, 3],
        "num_layers": 4,
        "lora_rank": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
    }
    cpt_items = [
        torch.tensor([10, 11, 12, 13, 14, 15, 16, 17], dtype=torch.int32),
        torch.tensor([21, 22, 23, 24, 25, 26, 27, 28], dtype=torch.int32),
    ]
    sft_items = [
        (
            torch.tensor([10, 11, 12, 30, 31, 32, 33], dtype=torch.int32),
            torch.tensor([-100, -100, -100, 30, 31, 32, 33], dtype=torch.int32),
        ),
        (
            torch.tensor([40, 41, 42, 43, 44, 45, 46, 47], dtype=torch.int32),
            torch.tensor([-100, -100, -100, -100, 44, 45, 46, 47], dtype=torch.int32),
        ),
    ]
    dev_file = tmp_path / "dev_mini.jsonl"
    dev_file.write_text(
        json.dumps(
            {
                "task_id": "tiny::t",
                "package": "tiny",
                "mode": "compile",
                "target_name": "f",
                "prompt": "Complete the Blood function `f`.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    out_dir = tmp_path / "out"
    result = p2.run_full_training(
        arm_name="arm_a_fork",
        arm_config_override=arm_cfg,
        data_dir=data_dir,
        out_dir=out_dir,
        model_name="tiny",
        cpt_epochs=1,
        seed=11,
        commit_sha="tests-sha",
        deadline_hours=1.0,
        grad_accum=1,
        max_seq_len_cpt=64,
        max_seq_len_sft=64,
        lora_rank=4,
        lora_alpha=8,
        lora_dropout=0.0,
        model_override=tiny,
        tokenizer_override=qwen_tokenizer,
        cpt_items_override=cpt_items,
        sft_items_override=sft_items,
        dev_path_override=dev_file,
        max_steps_override=1,
        dev_max_new_tokens=2,
    )
    assert result["status"] == "completed"
    assert result["scope"]["scope_ok"] is True
    assert result["scope"]["out_of_scope_params"] == 0
    assert result["idle_drift"] == 0.0
    assert result["stages"]["stage_a_cpt"]["status"] == "completed"
    assert result["stages"]["stage_b_sft"]["status"] == "completed"
    assert result["amp_stats"]["nan_inf_hits"] == 0
    assert result["amp_stats"]["floor_hits"] == 0
    for stage in ("stage_a_cpt", "stage_b_sft"):
        stage_dir = out_dir / stage
        assert (stage_dir / "adapter_model.safetensors").is_file()
        assert (stage_dir / "adapter_config.json").is_file()
        assert (stage_dir / "train_config.json").is_file()
        assert (stage_dir / "manifest.json").is_file()
        manifest = json.loads((stage_dir / "manifest.json").read_text())
        assert manifest["scope"]["scope_ok"] is True
        assert manifest["idle_drift"] == 0.0
        assert manifest["stage_result"]["steps_completed"] == 1
        curve = [
            json.loads(line)
            for line in (stage_dir / "loss_curve.jsonl").read_text().splitlines()
            if line.strip()
        ]
        assert len(curve) == 1
        assert math.isfinite(curve[0]["loss"])
        assert curve[0]["grads_finite"] is True
    preds_path = out_dir / "dev_preds.jsonl"
    preds = [json.loads(line) for line in preds_path.read_text().splitlines() if line.strip()]
    assert len(preds) == 1
    assert preds[0]["task_id"] == "tiny::t"
    assert preds[0]["greedy"] is True
    assert preds[0]["generated_tokens"] <= 2
    assert result["dev_generation"]["n"] == 1
    assert (out_dir / "train_result.json").is_file()

    # Saved Stage B adapter must load cleanly onto a fresh tiny base.
    from peft import PeftModel

    fresh, _ = _tiny_model(vocab_size=vocab_size, num_layers=4)
    loaded = PeftModel.from_pretrained(fresh, out_dir / "stage_b_sft")
    loaded.eval()
    with torch.no_grad():
        logits = loaded(input_ids=torch.tensor([[10, 11, 12]])).logits
    assert logits.shape[:2] == (1, 3)


def test_phase2_wall_clock_deadline_stops_gracefully(qwen_tokenizer, tmp_path):
    device = torch.device("cpu")
    tiny, _cfg = _tiny_model(vocab_size=int(len(qwen_tokenizer)), num_layers=4)
    arm_cfg = {
        "name": "arm_a_fork",
        "layers": [2, 3],
        "num_layers": 4,
        "lora_rank": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
    }
    items = [torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int32) for _ in range(4)]
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    out_dir = tmp_path / "out"
    result = p2.run_full_training(
        arm_name="arm_a_fork",
        arm_config_override=arm_cfg,
        data_dir=data_dir,
        out_dir=out_dir,
        model_name="tiny",
        cpt_epochs=1,
        seed=13,
        commit_sha="tests-sha",
        deadline_hours=0.0,
        grad_accum=1,
        max_seq_len_cpt=32,
        max_seq_len_sft=32,
        lora_rank=4,
        lora_alpha=8,
        lora_dropout=0.0,
        model_override=tiny,
        tokenizer_override=qwen_tokenizer,
        cpt_items_override=items,
        sft_items_override=[],
        dev_path_override=tmp_path / "missing_dev.jsonl",
        max_steps_override=2,
        skip_dev_generation=True,
    )
    assert result["wall_clock_stopped"] is True
    assert result["status"] == "wall_clock_stopped"
    assert result["stages"]["stage_a_cpt"]["status"] == "wall_clock_stopped"
    assert result["stages"]["stage_a_cpt"]["wall_clock_stopped"] is True
    assert "stage_b_sft" not in result["stages"]
    assert (out_dir / "stage_a_cpt" / "adapter_model.safetensors").is_file()
    assert (out_dir / "stage_a_cpt" / "manifest.json").is_file()


def test_phase2_model_dtypes_separates_base_from_lora_adapter():
    class _Fake(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = nn.Linear(4, 4).half()
            self.lora_A = nn.Parameter(torch.zeros(2, 4, dtype=torch.float32))

    fake = _Fake()
    info = p2.model_dtypes(fake)
    assert info["base_dtypes"] == ["float16"]
    assert info["adapter_dtypes"] == ["float32"]
    assert info["all_parameter_dtypes"] == ["float16", "float32"]
