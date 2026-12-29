#!/usr/bin/env python
"""EXP-010 Blood Phase 2 LoRA/CPT/SFT trainer (CPU-testable, Kaggle T4 safe).

This module is intentionally self-contained (only stdlib + torch/transformers/peft)
so it can be uploaded as a Kaggle dataset file and imported by the private
training kernel.  It supports:

* Stage A CPT on check-passing Blood syntax chunks (causal LM loss on all tokens).
* Stage B SFT on verified train tasks (strict target-only loss masking).
* Exact LoRA layer scoping (``arm_a_fork`` layers 14..27, ``arm_b_full`` 0..27),
  frozen-prefix ``no_grad`` execution, scope checks and IDLE adapter drift checks.
* Fail-fast fp16 AMP guard (``GradScaler(init_scale=128.0)``, 1.0 floor).
* Graceful per-arm wall-clock deadline, checkpoint/manifest/loss-curve flushing.
* Greedy raw ``dev.jsonl`` generation (no compiler/oracle calls on Kaggle).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# Reduce CUDA caching-allocator fragmentation on 15 GB T4s (must be set before
# torch initializes CUDA; harmless on CPU/tests).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

SCHEMA = "onb.blood_phase2.v1"
BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DEV_MAX_NEW_TOKENS = 640

CPT_MAX_SEQ_LEN = 2048
SFT_MAX_SEQ_LEN = 3328
CPT_LR = 1e-4
SFT_LR = 5e-5
WARMUP_FRACTION = 0.05
WEIGHT_DECAY = 0.0
GRAD_ACCUM = 8
DEVICE_MICRO_BATCH = 1
INIT_SCALE = 128.0
MIN_SCALE_FLOOR = 1.0
NONFINITE_STREAK_LIMIT = 3
DEFAULT_DEADLINE_HOURS = 9.5

LORA_TARGET_SUFFIXES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

ARM_CONFIGS: Dict[str, Dict[str, Any]] = {
    "arm_a_fork": {
        "name": "arm_a_fork",
        "description": "> L_fork cartridge: LoRA only on transformer layers 14..27",
        "layers": list(range(14, 28)),
        "num_layers": 28,
        "lora_rank": 64,
        "lora_alpha": 128,
        "lora_dropout": 0.05,
    },
    "arm_b_full": {
        "name": "arm_b_full",
        "description": "All-layer ceiling control: LoRA on transformer layers 0..27",
        "layers": list(range(0, 28)),
        "num_layers": 28,
        "lora_rank": 64,
        "lora_alpha": 128,
        "lora_dropout": 0.05,
    },
}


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


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, obj: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


# ---------------------------------------------------------------------------
# AMP guard
# ---------------------------------------------------------------------------


class AmpAbort(RuntimeError):
    """Raised when fp16 AMP must fail fast (floor or persistent nonfinite)."""


@dataclass
class AmpGuard:
    device: torch.device
    init_scale: float = INIT_SCALE
    min_scale: float = MIN_SCALE_FLOOR
    streak_limit: int = NONFINITE_STREAK_LIMIT
    scaler: Optional[torch.amp.GradScaler] = field(init=False, default=None)
    nonfinite_loss_hits: int = 0
    nonfinite_grad_hits: int = 0
    floor_hits: int = 0
    steps_skipped: int = 0
    nonfinite_streak: int = 0
    min_scale_seen: float = field(init=False, default=INIT_SCALE)
    max_scale_seen: float = field(init=False, default=INIT_SCALE)

    def __post_init__(self) -> None:
        if self.device.type == "cuda":
            try:
                self.scaler = torch.amp.GradScaler(
                    "cuda",
                    init_scale=self.init_scale,
                    growth_factor=2.0,
                    backoff_factor=0.5,
                    growth_interval=2000,
                )
            except TypeError:  # older torch API
                self.scaler = torch.cuda.amp.GradScaler(
                    init_scale=self.init_scale,
                    growth_factor=2.0,
                    backoff_factor=0.5,
                    growth_interval=2000,
                )
            self.scale = float(self.init_scale)
        else:
            self.scaler = None
            self.scale = 1.0

    @property
    def enabled(self) -> bool:
        return self.scaler is not None

    @property
    def nan_inf_hits(self) -> int:
        return int(self.nonfinite_loss_hits + self.nonfinite_grad_hits)

    def current_scale(self) -> float:
        if self.scaler is None:
            return 1.0
        return float(self.scaler.get_scale())

    def record_nonfinite_loss(self) -> None:
        self.nonfinite_loss_hits += 1
        self.nonfinite_streak += 1
        if self.nonfinite_streak >= self.streak_limit:
            raise AmpAbort(
                f"nonfinite_loss_persisted streak={self.nonfinite_streak} "
                f"loss_hits={self.nonfinite_loss_hits} grad_hits={self.nonfinite_grad_hits}"
            )

    def record_nonfinite_grad(self) -> None:
        self.nonfinite_grad_hits += 1
        self.nonfinite_streak += 1
        if self.nonfinite_streak >= self.streak_limit:
            raise AmpAbort(
                f"nonfinite_grad_persisted streak={self.nonfinite_streak} "
                f"loss_hits={self.nonfinite_loss_hits} grad_hits={self.nonfinite_grad_hits}"
            )

    def record_finite_step(self) -> None:
        self.nonfinite_streak = 0

    def after_update(self) -> None:
        scale = self.current_scale()
        self.scale = scale
        self.min_scale_seen = min(self.min_scale_seen, scale)
        self.max_scale_seen = max(self.max_scale_seen, scale)
        if self.scaler is not None and scale <= self.min_scale:
            self.floor_hits += 1
            raise AmpAbort(
                f"amp_scaler_floor_hit scale={scale} floor={self.min_scale}"
            )

    def stats(self) -> Dict[str, Any]:
        return {
            "init_scale": float(self.init_scale),
            "min_scale_floor": float(self.min_scale),
            "nonfinite_loss_hits": int(self.nonfinite_loss_hits),
            "nonfinite_grad_hits": int(self.nonfinite_grad_hits),
            "nan_inf_hits": int(self.nan_inf_hits),
            "floor_hits": int(self.floor_hits),
            "steps_skipped": int(self.steps_skipped),
            "nonfinite_streak": int(self.nonfinite_streak),
            "min_scale_seen": float(self.min_scale_seen),
            "max_scale_seen": float(self.max_scale_seen),
            "final_scale": float(self.current_scale()),
        }


# ---------------------------------------------------------------------------
# Model / LoRA / verification helpers
# ---------------------------------------------------------------------------


def load_tokenizer(model_name: str = BASE_MODEL):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(model_name: str = BASE_MODEL, device: Optional[torch.device] = None):
    from transformers import AutoModelForCausalLM

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
    except (TypeError, ValueError):  # transformers versions using dtype=
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
    # Guarantee T4 fp16 base weights regardless of transformers version.
    model = model.to(dtype=torch.float16)
    if device is not None:
        model.to(device)
    return model


def make_target_module_names(layer_indices: Sequence[int]) -> List[str]:
    return [
        f"model.layers.{int(idx)}.{suffix}"
        for idx in layer_indices
        for suffix in LORA_TARGET_SUFFIXES
    ]


def get_base_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base, "base_model") and hasattr(base.base_model, "model"):
        candidate = base.base_model.model
        if hasattr(candidate, "model") and hasattr(candidate.model, "layers"):
            return candidate.model.layers
    if hasattr(base, "model") and hasattr(base.model, "layers"):
        return base.model.layers
    raise AttributeError("could not locate transformer layers on model")


def build_lora_config(
    *,
    layers: Sequence[int],
    lora_rank: int = 64,
    lora_alpha: int = 128,
    lora_dropout: float = 0.05,
):
    from peft import LoraConfig

    return LoraConfig(
        r=int(lora_rank),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        target_modules=make_target_module_names(layers),
        bias="none",
        task_type="CAUSAL_LM",
    )


def _neutralize_incompatible_torchao() -> None:
    """PEFT 0.21 may raise if an old optional torchao is installed.

    Unquantized LoRA does not need torchao; override PEFT's availability check
    for that dispatch path when the installed version is below the minimum.
    """
    try:
        from importlib import metadata as importlib_metadata

        try:
            torchao_version = importlib_metadata.version("torchao")
        except Exception:
            return
        try:
            from packaging.version import parse as _parse_version

            too_old = _parse_version(torchao_version) < _parse_version("0.16.0")
        except Exception:
            too_old = True
        if not too_old:
            return
        import peft.import_utils as _peft_import_utils

        _peft_import_utils.is_torchao_available = lambda: False
        try:
            import peft.tuners.lora.torchao as _peft_lora_torchao

            if hasattr(_peft_lora_torchao, "is_torchao_available"):
                _peft_lora_torchao.is_torchao_available = lambda: False
        except Exception:
            pass
    except Exception:
        return


def apply_lora(
    model: torch.nn.Module,
    *,
    layers: Sequence[int],
    lora_rank: int = 64,
    lora_alpha: int = 128,
    lora_dropout: float = 0.05,
    gradient_checkpointing: bool = True,
    autocast_adapter_dtype: bool = True,
):
    from peft import get_peft_model

    _neutralize_incompatible_torchao()
    config = build_lora_config(
        layers=layers,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
    )
    try:
        peft_model = get_peft_model(
            model,
            config,
            autocast_adapter_dtype=autocast_adapter_dtype,
        )
    except TypeError:  # older PEFT without autocast_adapter_dtype kwarg
        peft_model = get_peft_model(model, config)
    if gradient_checkpointing:
        try:
            peft_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except Exception:
            peft_model.gradient_checkpointing_enable()
        peft_model.config.use_cache = False
    return peft_model, config


def wrap_frozen_prefix_no_grad(
    model: torch.nn.Module,
    frozen_layers: Sequence[int],
) -> List[int]:
    layers = get_base_layers(model)
    wrapped: List[int] = []
    for idx in sorted(set(int(i) for i in frozen_layers)):
        if idx < 0 or idx >= len(layers):
            continue
        layer = layers[idx]
        if getattr(layer, "_blood_no_grad_wrapped", False):
            continue
        original = layer.forward

        def _wrapped(*args, _original=original, **kwargs):
            with torch.no_grad():
                return _original(*args, **kwargs)

        layer.forward = _wrapped  # type: ignore[assignment]
        layer._blood_no_grad_wrapped = True  # type: ignore[attr-defined]
        wrapped.append(idx)
    return wrapped


def check_trainable_scope(
    model: torch.nn.Module,
    allowed_layers: Sequence[int],
    total_layers: Optional[int] = None,
) -> Dict[str, Any]:
    allowed = sorted(int(x) for x in allowed_layers)
    allowed_set = set(allowed)
    layer_re = re.compile(r"\.layers\.(\d+)\.")
    trainable_params = 0
    out_of_scope_params = 0
    out_of_scope_names: List[str] = []
    outer_names: List[str] = []
    trainable_layers: set[int] = set()
    non_lora_trainable: List[str] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        trainable_params += int(param.numel())
        if "lora_" not in name:
            non_lora_trainable.append(name)
        match = layer_re.search(name)
        if not match:
            out_of_scope_params += int(param.numel())
            out_of_scope_names.append(name)
            continue
        layer_idx = int(match.group(1))
        trainable_layers.add(layer_idx)
        if layer_idx not in allowed_set:
            out_of_scope_params += int(param.numel())
            outer_names.append(name)
    layer_lora_re = re.compile(r"\.layers\.(\d+)\.")
    lora_module_layers: set[int] = set()
    lora_module_count = 0
    out_of_scope_modules: List[str] = []
    for mod_name, mod in model.named_modules():
        if ".lora_" not in mod_name:
            continue
        match = layer_lora_re.search(mod_name)
        if not match:
            out_of_scope_modules.append(mod_name)
            continue
        layer_idx = int(match.group(1))
        lora_module_layers.add(layer_idx)
        lora_module_count += 1
        if layer_idx not in allowed_set:
            out_of_scope_modules.append(mod_name)
    if total_layers is not None:
        for idx in list(trainable_layers) + list(lora_module_layers):
            if idx < 0 or idx >= total_layers:
                out_of_scope_modules.append(f"invalid_layer:{idx}")
    out_of_scope_names.extend(outer_names)
    out_of_scope_total = out_of_scope_params + len(out_of_scope_modules)
    return {
        "allowed_layers": allowed,
        "trainable_params": int(trainable_params),
        "trainable_layers": sorted(trainable_layers),
        "lora_module_layers": sorted(lora_module_layers),
        "lora_module_count": int(lora_module_count),
        "out_of_scope_params": int(out_of_scope_params),
        "out_of_scope_modules": out_of_scope_modules[:25],
        "out_of_scope_module_count": int(len(out_of_scope_modules)),
        "out_of_scope_names_sample": out_of_scope_names[:25],
        "non_lora_trainable_count": int(len(non_lora_trainable)),
        "non_lora_trainable_sample": non_lora_trainable[:10],
        "scope_ok": bool(
            out_of_scope_params == 0
            and len(out_of_scope_modules) == 0
            and sorted(trainable_layers) == allowed
            and sorted(lora_module_layers) == allowed
        ),
    }


@torch.no_grad()
def compute_base_logits(model: torch.nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    was_training = model.training
    model.eval()
    out = model(input_ids=input_ids).logits.detach().float().cpu().clone()
    model.train(was_training)
    return out


@torch.no_grad()
def measure_idle_drift(
    model: torch.nn.Module,
    base_logits_cpu: torch.Tensor,
    input_ids: torch.Tensor,
) -> float:
    was_training = model.training
    model.eval()
    with model.disable_adapter():
        logits = model(input_ids=input_ids).logits.detach().float().cpu()
    model.train(was_training)
    if logits.shape != base_logits_cpu.shape:
        return float("inf")
    return float((logits - base_logits_cpu).abs().max().item())


def model_dtypes(model: torch.nn.Module) -> Dict[str, Any]:
    """Report true base-weight dtypes separately from LoRA adapter dtypes.

    PEFT keeps LoRA A/B parameters float32 under fp16 AMP even though the base
    model weights are float16, so inspect parameter names rather than treating
    adapter tensors as base weights.
    """
    base_non_lora: set[str] = set()
    adapter: set[str] = set()
    all_dtypes: set[str] = set()
    for name, param in model.named_parameters():
        dtype_name = str(param.dtype).replace("torch.", "")
        all_dtypes.add(dtype_name)
        if "lora_" in name:
            adapter.add(dtype_name)
        else:
            base_non_lora.add(dtype_name)
    return {
        "base_dtypes": sorted(base_non_lora),
        "adapter_dtypes": sorted(adapter),
        "all_parameter_dtypes": sorted(all_dtypes),
    }


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def build_cpt_items(
    jsonl_path: Path,
    tokenizer,
    *,
    max_seq_len: int = CPT_MAX_SEQ_LEN,
) -> Tuple[List[torch.Tensor], Dict[str, Any]]:
    rows = read_jsonl(jsonl_path)
    eos_id = int(tokenizer.eos_token_id)
    items: List[torch.Tensor] = []
    truncated = 0
    skipped = 0
    total_tokens = 0
    for row in rows:
        text = str(row.get("text") or "")
        ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
        if not ids:
            skipped += 1
            continue
        ids = ids + [eos_id]
        if len(ids) > max_seq_len:
            truncated += 1
            ids = ids[: max_seq_len - 1] + [eos_id]
        tensor = torch.tensor(ids, dtype=torch.int32)
        items.append(tensor)
        total_tokens += len(ids)
    meta = {
        "rows": len(rows),
        "items": len(items),
        "skipped_empty": skipped,
        "truncated_to_max_seq_len": truncated,
        "max_seq_len": int(max_seq_len),
        "total_tokens_per_epoch": int(total_tokens),
        "tokenizer_eos_id": eos_id,
    }
    return items, meta


def render_prompt(tokenizer, prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": str(prompt)}],
        tokenize=False,
        add_generation_prompt=True,
    )


def build_sft_example(
    tokenizer,
    prompt: str,
    gold_body: str,
    *,
    max_seq_len: int = SFT_MAX_SEQ_LEN,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]]:
    eos_id = int(tokenizer.eos_token_id)
    rendered = render_prompt(tokenizer, prompt)
    prompt_ids = list(tokenizer(rendered, add_special_tokens=False)["input_ids"])
    target_ids = list(
        tokenizer(str(gold_body), add_special_tokens=False)["input_ids"]
    ) + [eos_id]
    ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    meta = {
        "prompt_tokens": len(prompt_ids),
        "target_tokens": len(target_ids),
        "total_tokens": len(ids),
        "truncated_or_skipped": False,
    }
    if len(ids) > max_seq_len:
        meta["truncated_or_skipped"] = True
        return None
    ids_t = torch.tensor(ids, dtype=torch.int32)
    labels_t = torch.tensor(labels, dtype=torch.int32)
    return ids_t, labels_t, meta


def build_sft_probe_item(
    data_dir: Path,
    tokenizer,
    *,
    max_seq_len: int = SFT_MAX_SEQ_LEN,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]]:
    """Load exactly one SFT probe row (preferring the max-length task id)."""
    probe_id = None
    token_counts = Path(data_dir) / "token_counts.json"
    if token_counts.is_file():
        try:
            probe_id = json.loads(token_counts.read_text(encoding="utf-8")).get(
                "sft_probe_task_id"
            )
        except Exception:
            probe_id = None
    fallback = None
    with (Path(data_dir) / "train_tasks_v2.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("split") or "") != "train":
                continue
            if row.get("verified") is not True:
                continue
            if probe_id is not None and str(row.get("task_id")) != str(probe_id):
                continue
            example = build_sft_example(
                tokenizer,
                str(row.get("prompt") or ""),
                str(row.get("gold_body") or ""),
                max_seq_len=max_seq_len,
            )
            if example is not None:
                ids_t, labels_t, meta = example
                meta = dict(meta)
                meta["task_id"] = row.get("task_id")
                meta["probe_selected_by"] = "token_counts.sft_probe_task_id" if probe_id else "first_verified"
                return ids_t, labels_t, meta
            if probe_id is None and fallback is None:
                fallback = row
            if probe_id is not None:
                break
    if fallback is not None:
        example = build_sft_example(
            tokenizer,
            str(fallback.get("prompt") or ""),
            str(fallback.get("gold_body") or ""),
            max_seq_len=max_seq_len,
        )
        if example is not None:
            ids_t, labels_t, meta = example
            meta = dict(meta)
            meta["task_id"] = fallback.get("task_id")
            meta["probe_selected_by"] = "fallback"
            return ids_t, labels_t, meta
    return None


def build_sft_items(
    jsonl_path: Path,
    tokenizer,
    *,
    max_seq_len: int = SFT_MAX_SEQ_LEN,
    verified_only: bool = True,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], Dict[str, Any]]:
    rows = read_jsonl(jsonl_path)
    items: List[Tuple[torch.Tensor, torch.Tensor]] = []
    skipped_overlong = 0
    skipped_unverified = 0
    skipped_other_split = 0
    skipped_empty = 0
    prompt_tokens = 0
    target_tokens = 0
    total_tokens = 0
    for row in rows:
        if str(row.get("split") or "") != "train":
            skipped_other_split += 1
            continue
        if verified_only and row.get("verified") is not True:
            skipped_unverified += 1
            continue
        prompt = str(row.get("prompt") or "")
        gold_body = str(row.get("gold_body") or "")
        if not prompt or not gold_body:
            skipped_empty += 1
            continue
        example = build_sft_example(
            tokenizer, prompt, gold_body, max_seq_len=max_seq_len
        )
        if example is None:
            skipped_overlong += 1
            continue
        ids_t, labels_t, meta = example
        items.append((ids_t, labels_t))
        prompt_tokens += int(meta["prompt_tokens"])
        target_tokens += int(meta["target_tokens"])
        total_tokens += int(meta["total_tokens"])
    meta_out = {
        "input_rows": len(rows),
        "items": len(items),
        "verified_only": bool(verified_only),
        "skipped_unverified": skipped_unverified,
        "skipped_other_split": skipped_other_split,
        "skipped_empty": skipped_empty,
        "skipped_overlong": skipped_overlong,
        "max_seq_len": int(max_seq_len),
        "prompt_tokens": int(prompt_tokens),
        "target_tokens": int(target_tokens),
        "total_tokens": int(total_tokens),
    }
    return items, meta_out


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def lr_for_step(
    step: int,
    total_steps: int,
    max_lr: float,
    warmup_fraction: float = WARMUP_FRACTION,
    min_lr_factor: float = 0.1,
) -> float:
    total = max(1, int(total_steps))
    warmup = max(1, int(math.ceil(total * warmup_fraction)))
    if step < warmup:
        return float(max_lr) * float(step + 1) / float(warmup)
    progress = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
    min_lr = float(max_lr) * min_lr_factor
    return min_lr + 0.5 * (float(max_lr) - min_lr) * (
        1.0 + math.cos(math.pi * progress)
    )


def _set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(lr)


@dataclass
class StageResult:
    stage: str
    status: str
    steps_completed: int = 0
    microsteps: int = 0
    epochs_completed: int = 0
    tokens_processed: int = 0
    wall_s: float = 0.0
    train_wall_s: float = 0.0
    first_loss: Optional[float] = None
    last_loss: Optional[float] = None
    losses: List[float] = field(default_factory=list)
    wall_clock_stopped: bool = False
    peak_vram_gb: float = 0.0


def train_stage(
    model: torch.nn.Module,
    *,
    stage: str,
    arm_name: str,
    items: Sequence[Any],
    out_dir: Path,
    device: torch.device,
    epochs: int,
    lr: float,
    grad_accum: int,
    seed: int,
    deadline_monotonic: Optional[float],
    amp_guard: AmpGuard,
    loss_curve_path: Path,
    is_sft: bool,
    total_steps_override: Optional[int] = None,
    max_steps_override: Optional[int] = None,
) -> StageResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=WEIGHT_DECAY)
    rng = random.Random(int(seed))
    if total_steps_override is not None:
        total_opt_steps = max(1, int(total_steps_override))
    else:
        total_opt_steps = max(1, math.ceil(len(items) * int(epochs) / int(grad_accum)))
    result = StageResult(stage=stage, status="completed")
    stage_start = time.monotonic()
    micro_in_accum = 0
    step_loss_sum = 0.0
    step_grad_norm = 0.0
    step_tokens = 0
    global_opt_step = 0

    # Start at the first warmup LR rather than peak LR.
    _set_lr(optimizer, lr_for_step(0, total_opt_steps, lr))
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(int(epochs)):
        order = list(range(len(items)))
        rng.shuffle(order)
        for item_index in order:
            now = time.monotonic()
            if deadline_monotonic is not None and now >= deadline_monotonic:
                result.wall_clock_stopped = True
                result.status = "wall_clock_stopped"
                break
            if max_steps_override is not None and global_opt_step >= int(max_steps_override):
                break
            if is_sft:
                ids_t, labels_t = items[item_index]
                input_ids = ids_t.to(device=device, dtype=torch.long).unsqueeze(0)
                labels = labels_t.to(device=device, dtype=torch.long).unsqueeze(0)
            else:
                ids_t = items[item_index]
                input_ids = ids_t.to(device=device, dtype=torch.long).unsqueeze(0)
                labels = input_ids
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda"),
            ):
                outputs = model(input_ids=input_ids, labels=labels)
                loss = outputs.loss
            result.microsteps += 1
            if not torch.isfinite(loss):
                amp_guard.record_nonfinite_loss()
                continue
            if amp_guard.enabled:
                amp_guard.scaler.scale(loss).backward()
            else:
                loss.backward()
            loss_value = float(loss.detach().float().item())
            step_loss_sum += loss_value
            step_tokens += int(input_ids.numel())
            micro_in_accum += 1
            if result.first_loss is None:
                result.first_loss = loss_value
            result.last_loss = loss_value
            result.tokens_processed += int(input_ids.numel())

            if micro_in_accum < int(grad_accum):
                continue

            # Optimizer step.
            step_start = time.monotonic()
            grads_finite = True
            if amp_guard.enabled:
                amp_guard.scaler.unscale_(optimizer)
                for p in trainable:
                    if p.grad is not None and not torch.isfinite(p.grad).all():
                        grads_finite = False
                        break
                if grads_finite:
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                        .detach()
                        .float()
                        .item()
                    )
                else:
                    grad_norm = float("nan")
                    amp_guard.record_nonfinite_grad()
                amp_guard.scaler.step(optimizer)
                amp_guard.scaler.update()
            else:
                for p in trainable:
                    if p.grad is not None and not torch.isfinite(p.grad).all():
                        grads_finite = False
                        break
                if grads_finite:
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                        .detach()
                        .float()
                        .item()
                    )
                else:
                    grad_norm = float("nan")
                    amp_guard.record_nonfinite_grad()
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if grads_finite:
                amp_guard.record_finite_step()
            else:
                amp_guard.steps_skipped += 1
            amp_guard.after_update()

            mean_loss = step_loss_sum / float(micro_in_accum)
            result.losses.append(mean_loss)
            global_opt_step += 1
            log_rec = {
                "stage": stage,
                "arm": arm_name,
                "step": int(global_opt_step),
                "epoch_index": int(epoch),
                "loss": mean_loss,
                "lr": float(lr_for_step(global_opt_step - 1, total_opt_steps, lr)),
                "grad_norm": grad_norm,
                "grads_finite": bool(grads_finite),
                "scaler_scale": float(amp_guard.current_scale()),
                "tokens_step": int(step_tokens),
                "tokens_cumulative": int(result.tokens_processed),
                "elapsed_s": float(time.monotonic() - stage_start),
            }
            append_jsonl(loss_curve_path, log_rec)
            result.steps_completed = global_opt_step
            result.epochs_completed = epoch + 1
            micro_in_accum = 0
            step_loss_sum = 0.0
            step_tokens = 0
            step_grad_norm = 0.0
            next_lr = lr_for_step(global_opt_step, total_opt_steps, lr)
            _set_lr(optimizer, next_lr)
            if max_steps_override is not None and global_opt_step >= int(max_steps_override):
                break
            train_wall_delta = time.monotonic() - step_start
            # train_wall only tracks forward/backward time; step overhead excluded
        if result.wall_clock_stopped:
            break
        if max_steps_override is not None and global_opt_step >= int(max_steps_override):
            break

    optimizer.zero_grad(set_to_none=True)
    # Set LR for any next caller bookkeeping.
    result.wall_s = time.monotonic() - stage_start
    # Include optimizer/step overhead so Gate 0 tok/s does not under-project.
    result.train_wall_s = max(1e-9, result.wall_s)
    if device.type == "cuda":
        result.peak_vram_gb = float(
            torch.cuda.max_memory_allocated(device) / (1024**3)
        )
    if result.status == "completed" and result.wall_clock_stopped:
        result.status = "wall_clock_stopped"
    return result


def estimate_total_steps(items_count: int, epochs: int, grad_accum: int) -> int:
    return max(1, math.ceil(int(items_count) * int(epochs) / int(grad_accum)))


def save_adapter_artifacts(
    *,
    model: torch.nn.Module,
    stage_dir: Path,
    stage: str,
    arm_name: str,
    arm_layers: Sequence[int],
    lora_config: Mapping[str, Any],
    stage_result: StageResult,
    data_meta: Mapping[str, Any],
    dataset_hashes: Mapping[str, str],
    scope: Mapping[str, Any],
    idle_drift: float,
    model_info: Mapping[str, Any],
    amp_stats: Mapping[str, Any],
    commit_sha: str,
    base_model_name: str,
    max_seq_len: int,
    lr: float,
    epochs: int,
    grad_accum: int,
    seed: int,
    device_name: str,
    deadline_s: float,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    stage_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(stage_dir, safe_serialization=True)
    adapter_path = stage_dir / "adapter_model.safetensors"
    adapter_sha = sha256_file(adapter_path) if adapter_path.is_file() else ""
    config_obj = {
        "schema": SCHEMA,
        "stage": stage,
        "arm": arm_name,
        "commit_sha": commit_sha,
        "base_model": base_model_name,
        "device_name": device_name,
        "layer_range": [int(min(arm_layers)), int(max(arm_layers))],
        "lora_layers": [int(x) for x in arm_layers],
        "lora": dict(lora_config),
        "dtype": dict(model_info),
        "amp": "fp16_autocast_gradscaler_init128_floor1",
        "max_seq_len": int(max_seq_len),
        "learning_rate": float(lr),
        "epochs_target": int(epochs),
        "grad_accum": int(grad_accum),
        "per_device_micro_batch": int(DEVICE_MICRO_BATCH),
        "warmup_fraction": float(WARMUP_FRACTION),
        "weight_decay": float(WEIGHT_DECAY),
        "seed": int(seed),
        "deadline_s": float(deadline_s),
        "loss_masking": (
            "target_plus_eos_only_prompt_minus100" if stage == "stage_b_sft" else "none_all_tokens"
        ),
    }
    manifest = {
        "schema": SCHEMA,
        "stage": stage,
        "arm": arm_name,
        "commit_sha": commit_sha,
        "written_at": utc_now(),
        "decision": {
            "target": "reach" if stage == "stage_b_sft" else "approach",
            "loss_masking": config_obj["loss_masking"],
            "why": (
                "Stage B strict target-only SFT on verified tasks"
                if stage == "stage_b_sft"
                else "Stage A causal LM CPT over all valid Blood tokens"
            ),
        },
        "arm_layers": [int(x) for x in arm_layers],
        "lora_config_summary": dict(lora_config),
        "scope": dict(scope),
        "idle_drift": float(idle_drift),
        "model_dtypes": dict(model_info),
        "amp_stats": dict(amp_stats),
        "stage_result": {
            "status": stage_result.status,
            "steps_completed": int(stage_result.steps_completed),
            "microsteps": int(stage_result.microsteps),
            "epochs_completed": int(stage_result.epochs_completed),
            "tokens_processed": int(stage_result.tokens_processed),
            "wall_s": float(stage_result.wall_s),
            "train_wall_s": float(stage_result.train_wall_s),
            "first_loss": stage_result.first_loss,
            "last_loss": stage_result.last_loss,
            "wall_clock_stopped": bool(stage_result.wall_clock_stopped),
            "peak_vram_gb": float(stage_result.peak_vram_gb),
        },
        "data": dict(data_meta),
        "dataset_sha256": dict(dataset_hashes),
        "adapter_model_sha256": adapter_sha,
        "adapter_model_bytes": int(adapter_path.stat().st_size)
        if adapter_path.is_file()
        else 0,
    }
    if extra:
        manifest["extra"] = dict(extra)
    write_json(stage_dir / "train_config.json", config_obj)
    write_json(stage_dir / "manifest.json", manifest)
    return {"adapter_model_sha256": adapter_sha, "stage_dir": str(stage_dir)}


def generate_dev_predictions(
    model: torch.nn.Module,
    tokenizer,
    *,
    dev_path: Path,
    out_path: Path,
    arm_name: str,
    stage_name: str,
    device: torch.device,
    max_new_tokens: int = DEV_MAX_NEW_TOKENS,
) -> Dict[str, Any]:
    rows = read_jsonl(dev_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        try:
            model.get_base_model().gradient_checkpointing_disable()
        except Exception:
            pass
    if hasattr(model, "config"):
        model.config.use_cache = True
    model.eval()
    started = time.monotonic()
    gen_tokens_total = 0
    for idx, row in enumerate(rows):
        prompt = str(row.get("prompt") or "")
        rendered = render_prompt(tokenizer, prompt)
        input_ids = tokenizer(
            rendered, add_special_tokens=False, return_tensors="pt"
        )["input_ids"].to(device)
        t0 = time.monotonic()
        with torch.inference_mode():
            generated = model.generate(
                input_ids=input_ids,
                do_sample=False,
                max_new_tokens=int(max_new_tokens),
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        new_ids = generated[0, input_ids.shape[1] :].detach().cpu().tolist()
        wall = time.monotonic() - t0
        text = tokenizer.decode(new_ids, skip_special_tokens=False)
        clean = tokenizer.decode(new_ids, skip_special_tokens=True)
        rec = {
            "schema": "onb.blood_dev_pred.v1",
            "arm": arm_name,
            "stage": stage_name,
            "task_id": row.get("task_id"),
            "package": row.get("package"),
            "mode": row.get("mode"),
            "target_name": row.get("target_name"),
            "prompt": prompt,
            "rendered_prompt": rendered,
            "max_new_tokens": int(max_new_tokens),
            "greedy": True,
            "prompt_chars": len(prompt),
            "input_tokens": int(input_ids.shape[1]),
            "generated_tokens": int(len(new_ids)),
            "generated_text": text,
            "generated_text_clean": clean,
            "generated_token_ids": new_ids,
            "wall_s": float(wall),
            "index": int(idx),
        }
        append_jsonl(out_path, rec)
        gen_tokens_total += len(new_ids)
        print(
            f"[dev-gen] {arm_name} {idx + 1}/{len(rows)} task={row.get('task_id')} "
            f"gen_tokens={len(new_ids)} wall_s={wall:.2f}",
            flush=True,
        )
    elapsed = time.monotonic() - started
    summary = {
        "n": len(rows),
        "out_path": str(out_path),
        "elapsed_s": float(elapsed),
        "total_generated_tokens": int(gen_tokens_total),
        "mean_generated_tokens": float(gen_tokens_total) / max(1, len(rows)),
        "greedy": True,
        "max_new_tokens": int(max_new_tokens),
        "stage": stage_name,
        "arm": arm_name,
        "out_sha256": sha256_file(out_path) if out_path.is_file() else "",
    }
    return summary


def dataset_hashes_from_dir(data_dir: Path) -> Dict[str, str]:
    names = [
        "train_syntax_cpt.jsonl",
        "train_tasks_v2.jsonl",
        "dev.jsonl",
        "split_manifest_v2.json",
        "token_counts.json",
    ]
    out: Dict[str, str] = {}
    for name in names:
        path = Path(data_dir) / name
        if path.is_file():
            out[name] = sha256_file(path)
    return out


def _prepare_model_and_lora(
    *,
    model_name: str,
    arm_cfg: Mapping[str, Any],
    device: torch.device,
    seed: int,
    fixed_ids: torch.Tensor,
    lora_rank: Optional[int] = None,
    lora_alpha: Optional[int] = None,
    lora_dropout: Optional[float] = None,
    gradient_checkpointing: bool = True,
    model: Optional[torch.nn.Module] = None,
) -> Tuple[torch.nn.Module, Dict[str, Any], Any, Dict[str, Any], float]:
    layers = [int(x) for x in arm_cfg["layers"]]
    num_layers = int(arm_cfg.get("num_layers", 28))
    torch.manual_seed(int(seed))
    if model is None:
        model = load_base_model(model_name, device=device)
    else:
        model = model.to(device)
    model.eval()
    base_logits = compute_base_logits(model, fixed_ids.to(device))
    rank = int(lora_rank if lora_rank is not None else arm_cfg.get("lora_rank", 64))
    alpha = int(lora_alpha if lora_alpha is not None else arm_cfg.get("lora_alpha", 128))
    dropout = float(
        lora_dropout
        if lora_dropout is not None
        else arm_cfg.get("lora_dropout", 0.05)
    )
    peft_model, lora_cfg = apply_lora(
        model,
        layers=layers,
        lora_rank=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        gradient_checkpointing=gradient_checkpointing,
    )
    frozen = [i for i in range(num_layers) if i not in set(layers)]
    wrapped_frozen = wrap_frozen_prefix_no_grad(peft_model, frozen)
    scope = check_trainable_scope(peft_model, layers, total_layers=num_layers)
    scope["frozen_prefix_wrapped_layers"] = wrapped_frozen
    drift = measure_idle_drift(peft_model, base_logits, fixed_ids.to(device))
    lora_info = {
        "lora_rank": rank,
        "lora_alpha": alpha,
        "lora_dropout": dropout,
        "lora_target_suffixes": list(LORA_TARGET_SUFFIXES),
        "lora_layers": layers,
        "target_module_count": len(make_target_module_names(layers)),
    }
    # Snapshot raw-base logits BEFORE adapter injection so post-training IDLE
    # checks compare disabled-adapter logits against untouched base weights.
    peft_model._blood_initial_base_logits = base_logits.cpu().clone()
    peft_model._blood_initial_base_logits_input_ids = fixed_ids.detach().cpu().clone()
    return peft_model, scope, lora_cfg, lora_info, drift


def saved_idle_drift(model: torch.nn.Module, input_ids: torch.Tensor) -> float:
    """Compare adapter-disabled logits to the pre-injection raw-base logits."""
    base_logits = getattr(model, "_blood_initial_base_logits", None)
    if base_logits is None:
        raise RuntimeError("missing pre-injection raw base logits snapshot")
    return measure_idle_drift(model, base_logits, input_ids)


def _fixed_input_ids(tokenizer, device: torch.device, length: int = 32) -> torch.Tensor:
    text = (
        "Complete the Blood v0.0.25 function `add`.\n\n"
        "namespace demo;\n\npub fn add(a: u64, b: u64) -> u64 {\n"
    )
    ids = tokenizer(text, add_special_tokens=False)["input_ids"][:length]
    if len(ids) < 4:
        ids = [int(tokenizer.eos_token_id)] * 4
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)


def _deadline_from_hours(hours: float, start_monotonic: float) -> float:
    return float(start_monotonic) + float(hours) * 3600.0


def _peak_vram_gb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated(device) / (1024**3))


def _peak_reserved_gb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_reserved(device) / (1024**3))


# ---------------------------------------------------------------------------
# Gate 0 / calibration modes
# ---------------------------------------------------------------------------


def run_gate_or_calibrate(
    *,
    mode: str,
    arm_name: str,
    data_dir: Path,
    out_dir: Path,
    model_name: str,
    steps: int,
    seed: int,
    commit_sha: str,
    deadline_hours: float = DEFAULT_DEADLINE_HOURS,
    grad_accum: int = GRAD_ACCUM,
    max_seq_len: int = CPT_MAX_SEQ_LEN,
    lora_rank: Optional[int] = None,
    lora_alpha: Optional[int] = None,
    lora_dropout: Optional[float] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_cfg = ARM_CONFIGS[arm_name]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    start = time.monotonic()
    version = torch.__version__
    result: Dict[str, Any] = {
        "schema": SCHEMA,
        "mode": mode,
        "arm": arm_name,
        "commit_sha": commit_sha,
        "started_at": utc_now(),
        "status": "failed",
        "failure_reasons": [],
        "steps_requested": int(steps),
        "device": str(device),
        "torch_version": version,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    try:
        tokenizer = load_tokenizer(model_name)
        fixed_ids = _fixed_input_ids(tokenizer, device)
        model, scope, _lora_cfg, lora_info, drift = _prepare_model_and_lora(
            model_name=model_name,
            arm_cfg=arm_cfg,
            device=device,
            seed=seed,
            fixed_ids=fixed_ids,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            gradient_checkpointing=True,
        )
        model.train()
        model_info = model_dtypes(model)
        result["scope"] = scope
        result["idle_drift"] = float(drift)
        result["lora"] = lora_info
        result["dtypes"] = model_info
        result["autocast_dtype"] = "float16" if device.type == "cuda" else "none"
        result["trainable_params"] = int(scope["trainable_params"])
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        cpt_items, cpt_meta = build_cpt_items(
            data_dir / "train_syntax_cpt.jsonl",
            tokenizer,
            max_seq_len=int(max_seq_len),
        )
        result["data_meta"] = cpt_meta
        amp_guard = AmpGuard(device=device)

        loss_curve = out_dir / "loss_curve.jsonl"
        if loss_curve.exists():
            loss_curve.unlink()
        stage_res = train_stage(
            model,
            stage="gate0_cpt" if mode == "gate0" else "calibrate_cpt",
            arm_name=arm_name,
            items=cpt_items,
            out_dir=out_dir,
            device=device,
            epochs=1,
            lr=CPT_LR,
            grad_accum=int(grad_accum),
            seed=seed,
            deadline_monotonic=start + min(deadline_hours, 2.0) * 3600.0,
            amp_guard=amp_guard,
            loss_curve_path=loss_curve,
            is_sft=False,
            total_steps_override=int(steps),
            max_steps_override=int(steps),
        )
        result["stage_result"] = {
            "status": stage_res.status,
            "steps_completed": int(stage_res.steps_completed),
            "microsteps": int(stage_res.microsteps),
            "tokens_processed": int(stage_res.tokens_processed),
            "wall_s": float(stage_res.wall_s),
            "train_wall_s": float(stage_res.train_wall_s),
            "first_loss": stage_res.first_loss,
            "last_loss": stage_res.last_loss,
            "losses": [float(x) for x in stage_res.losses],
            "wall_clock_stopped": bool(stage_res.wall_clock_stopped),
            "peak_vram_gb": float(stage_res.peak_vram_gb),
        }
        train_wall = max(1e-9, float(stage_res.train_wall_s))
        tok_s = float(stage_res.tokens_processed) / train_wall
        result["tokens_processed"] = int(stage_res.tokens_processed)
        result["train_wall_s"] = float(stage_res.train_wall_s)
        result["tokens_per_sec"] = float(tok_s)
        result["peak_vram_gb"] = _peak_vram_gb(device)
        result["peak_vram_reserved_gb"] = _peak_reserved_gb(device)
        losses = stage_res.losses
        if len(losses) >= 2:
            window = min(5, max(1, len(losses) // 5))
            first_avg = float(sum(losses[:window]) / window)
            last_avg = float(sum(losses[-window:]) / window)
        elif losses:
            first_avg = last_avg = float(losses[0])
        else:
            first_avg = last_avg = float("nan")
        result["first_window_avg_loss"] = first_avg
        result["last_window_avg_loss"] = last_avg
        result["loss_all_finite"] = bool(
            bool(losses) and all(math.isfinite(float(x)) for x in losses)
        )
        result["loss_decreased"] = bool(
            result["loss_all_finite"] and last_avg < first_avg
        )

        sft_probe = None
        if mode == "gate0":
            # One real max-length SFT-style step to validate memory at the
            # worst-case Stage B sequence length and target-only masking.
            probe_ok = False
            try:
                probe_item = build_sft_probe_item(
                    data_dir,
                    tokenizer,
                    max_seq_len=SFT_MAX_SEQ_LEN,
                )
                if probe_item is not None:
                    ids_t, labels_t, probe_meta = probe_item
                    result["sft_meta"] = probe_meta
                    prompt_mask = int((labels_t == -100).sum().item())
                    mask_ok = prompt_mask > 0 and prompt_mask < int(labels_t.numel())
                    input_ids = ids_t.to(device=device, dtype=torch.long).unsqueeze(0)
                    labels = labels_t.to(device=device, dtype=torch.long).unsqueeze(0)
                    optimizer_probe = torch.optim.AdamW(
                        [p for p in model.parameters() if p.requires_grad],
                        lr=SFT_LR,
                        weight_decay=WEIGHT_DECAY,
                    )
                    model.train()
                    with torch.amp.autocast(
                        device_type=device.type,
                        dtype=torch.float16,
                        enabled=(device.type == "cuda"),
                    ):
                        out_probe = model(input_ids=input_ids, labels=labels)
                        probe_loss = out_probe.loss
                    probe_finite = bool(torch.isfinite(probe_loss).item())
                    if not probe_finite:
                        amp_guard.record_nonfinite_loss()
                    else:
                        if amp_guard.enabled:
                            amp_guard.scaler.scale(probe_loss).backward()
                            amp_guard.scaler.unscale_(optimizer_probe)
                            grads_finite = all(
                                p.grad is None or torch.isfinite(p.grad).all()
                                for p in model.parameters()
                                if p.requires_grad
                            )
                            if not grads_finite:
                                amp_guard.record_nonfinite_grad()
                            amp_guard.scaler.step(optimizer_probe)
                            amp_guard.scaler.update()
                        else:
                            probe_loss.backward()
                            grads_finite = all(
                                p.grad is None or torch.isfinite(p.grad).all()
                                for p in model.parameters()
                                if p.requires_grad
                            )
                            if not grads_finite:
                                amp_guard.record_nonfinite_grad()
                            optimizer_probe.step()
                        optimizer_probe.zero_grad(set_to_none=True)
                        if grads_finite:
                            amp_guard.record_finite_step()
                        amp_guard.after_update()
                    result["peak_vram_gb"] = max(result["peak_vram_gb"], _peak_vram_gb(device))
                    result["peak_vram_reserved_gb"] = max(
                        result["peak_vram_reserved_gb"], _peak_reserved_gb(device)
                    )
                    sft_probe = {
                        "seq_len": int(ids_t.numel()),
                        "prompt_masked_labels": prompt_mask,
                        "target_labels": int(labels_t.numel() - prompt_mask),
                        "mask_ok": bool(mask_ok),
                        "loss": float(probe_loss.detach().float().item())
                        if probe_finite
                        else None,
                        "loss_finite": bool(probe_finite),
                        "grads_finite": bool(grads_finite) if probe_finite else False,
                        "peak_vram_gb": float(_peak_vram_gb(device)),
                        "peak_vram_reserved_gb": float(_peak_reserved_gb(device)),
                    }
                    probe_ok = bool(
                        mask_ok
                        and probe_finite
                        and sft_probe["grads_finite"]
                        and sft_probe["peak_vram_gb"] < 13.5
                    )
                else:
                    sft_probe = {"error": "no_probe_item"}
                    probe_ok = False
            except Exception as exc:  # pragma: no cover - exercised on GPU
                sft_probe = {"error": f"{type(exc).__name__}: {exc}"}
                probe_ok = False
            result["sft_probe"] = sft_probe
            result["sft_probe_ok"] = bool(probe_ok)
        else:
            result["sft_probe"] = None
            result["sft_probe_ok"] = True

        # Re-verify scope/drift after smoke updates (should remain valid).
        scope_after = check_trainable_scope(
            model, arm_cfg["layers"], total_layers=int(arm_cfg.get("num_layers", 28))
        )
        drift_after = saved_idle_drift(model, fixed_ids.to(device))
        result["scope_after"] = scope_after
        result["idle_drift_after"] = float(drift_after)
        result["amp_stats"] = amp_guard.stats()
        result["wall_clock_s"] = float(time.monotonic() - start)

        checks = {
            "scope_exact": bool(scope_after["scope_ok"] and scope["scope_ok"]),
            "idle_drift_zero": bool(drift <= 1e-7 and drift_after <= 1e-7),
            "amp_zero_nan_inf": bool(amp_guard.nan_inf_hits == 0),
            "amp_zero_floor_hits": bool(amp_guard.floor_hits == 0),
            "vram_below_13_5gb": bool(float(result["peak_vram_gb"]) < 13.5),
            "dtype_float16": bool(
                device.type == "cuda"
                and model_info["base_dtypes"] == ["float16"]
                and result["autocast_dtype"] == "float16"
            ),
            "loss_all_finite": bool(result["loss_all_finite"]),
        }
        if mode == "gate0":
            checks["loss_decreased"] = bool(result["loss_decreased"])
            checks["sft_probe_ok"] = bool(result.get("sft_probe_ok"))
        result["checks"] = checks
        result["status"] = "ok" if all(checks.values()) else "failed"
        if result["status"] == "failed":
            result["failure_reasons"] = [k for k, v in checks.items() if not v]
        write_json(out_dir / "gate_result.json", result)
        return result
    except Exception as exc:
        result["status"] = "failed"
        result["failure_reasons"].append(f"{type(exc).__name__}: {exc}")
        result["traceback"] = traceback.format_exc()
        result["wall_clock_s"] = float(time.monotonic() - start)
        try:
            write_json(out_dir / "gate_result.json", result)
        except Exception:
            pass
        raise


# ---------------------------------------------------------------------------
# Full training mode
# ---------------------------------------------------------------------------


def _scan_trainable_grads_finite(model: torch.nn.Module) -> bool:
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            if not torch.isfinite(p.grad).all():
                return False
    return True


def run_full_training(
    *,
    arm_name: str,
    data_dir: Path,
    out_dir: Path,
    model_name: str,
    cpt_epochs: int,
    seed: int,
    commit_sha: str,
    deadline_hours: float = DEFAULT_DEADLINE_HOURS,
    grad_accum: int = GRAD_ACCUM,
    max_seq_len_cpt: int = CPT_MAX_SEQ_LEN,
    max_seq_len_sft: int = SFT_MAX_SEQ_LEN,
    lora_rank: Optional[int] = None,
    lora_alpha: Optional[int] = None,
    lora_dropout: Optional[float] = None,
    model_override: Optional[torch.nn.Module] = None,
    tokenizer_override: Optional[Any] = None,
    cpt_items_override: Optional[List[torch.Tensor]] = None,
    sft_items_override: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    dev_path_override: Optional[Path] = None,
    max_steps_override: Optional[int] = None,
    skip_dev_generation: bool = False,
    dev_max_new_tokens: int = DEV_MAX_NEW_TOKENS,
    arm_config_override: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_cfg = dict(arm_config_override or ARM_CONFIGS[arm_name])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    start = time.monotonic()
    deadline_monotonic = _deadline_from_hours(deadline_hours, start)
    result: Dict[str, Any] = {
        "schema": SCHEMA,
        "mode": "train",
        "arm": arm_name,
        "commit_sha": commit_sha,
        "started_at": utc_now(),
        "status": "failed",
        "cpt_epochs": int(cpt_epochs),
        "sft_epochs": 1,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else "cpu",
        "deadline_hours": float(deadline_hours),
        "wall_clock_stopped": False,
        "error": None,
        "stages": {},
        "dev_generation": None,
    }
    dataset_hashes = dataset_hashes_from_dir(data_dir)
    result["dataset_sha256"] = dataset_hashes
    try:
        tokenizer = tokenizer_override or load_tokenizer(model_name)
        fixed_ids = _fixed_input_ids(tokenizer, device)
        model, scope, _lora_cfg, lora_info, drift = _prepare_model_and_lora(
            model_name=model_name,
            arm_cfg=arm_cfg,
            device=device,
            seed=seed,
            fixed_ids=fixed_ids,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            gradient_checkpointing=True,
            model=model_override,
        )
        model_info = model_dtypes(model)
        result["scope"] = scope
        result["idle_drift"] = float(drift)
        result["lora"] = lora_info
        result["dtypes"] = model_info
        result["autocast_dtype"] = "float16" if device.type == "cuda" else "none"
        result["trainable_params"] = int(scope["trainable_params"])

        if cpt_items_override is not None:
            cpt_items = cpt_items_override
            cpt_meta = {
                "items": len(cpt_items),
                "total_tokens_per_epoch": int(sum(int(x.numel()) for x in cpt_items)),
                "override": True,
            }
        else:
            cpt_items, cpt_meta = build_cpt_items(
                data_dir / "train_syntax_cpt.jsonl",
                tokenizer,
                max_seq_len=int(max_seq_len_cpt),
            )
        if sft_items_override is not None:
            sft_items = sft_items_override
            sft_meta = {
                "items": len(sft_items),
                "total_tokens": int(
                    sum(int(ids.numel()) for ids, _labels in sft_items)
                ),
                "override": True,
            }
        else:
            sft_items, sft_meta = build_sft_items(
                data_dir / "train_tasks_v2.jsonl",
                tokenizer,
                max_seq_len=int(max_seq_len_sft),
                verified_only=True,
            )
        result["cpt_data_meta"] = cpt_meta
        result["sft_data_meta"] = sft_meta
        amp_guard = AmpGuard(device=device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        # ---- Stage A CPT ----
        stage_a_dir = out_dir / "stage_a_cpt"
        stage_a_dir.mkdir(parents=True, exist_ok=True)
        loss_a = stage_a_dir / "loss_curve.jsonl"
        if loss_a.exists():
            loss_a.unlink()
        stage_a_start = time.monotonic()
        stage_a_result: Optional[StageResult] = None
        stage_a_status = "not_started"
        try:
            stage_a_result = train_stage(
                model,
                stage="stage_a_cpt",
                arm_name=arm_name,
                items=cpt_items,
                out_dir=stage_a_dir,
                device=device,
                epochs=int(cpt_epochs),
                lr=CPT_LR,
                grad_accum=int(grad_accum),
                seed=seed,
                deadline_monotonic=deadline_monotonic,
                amp_guard=amp_guard,
                loss_curve_path=loss_a,
                is_sft=False,
                max_steps_override=max_steps_override,
            )
            stage_a_status = stage_a_result.status
        except AmpAbort as exc:
            stage_a_status = "amp_abort"
            result["error"] = f"stage_a_amp_abort: {exc}"
            stage_a_result = StageResult(
                stage="stage_a_cpt",
                status="amp_abort",
                wall_s=time.monotonic() - stage_a_start,
                peak_vram_gb=_peak_vram_gb(device),
            )
        except Exception as exc:
            stage_a_status = "error"
            result["error"] = f"stage_a_error: {type(exc).__name__}: {exc}"
            stage_a_result = StageResult(
                stage="stage_a_cpt",
                status="error",
                wall_s=time.monotonic() - stage_a_start,
                peak_vram_gb=_peak_vram_gb(device),
            )
        result["wall_clock_stopped"] = bool(
            result["wall_clock_stopped"]
            or (stage_a_result and stage_a_result.wall_clock_stopped)
        )
        scope_a = check_trainable_scope(
            model, arm_cfg["layers"], total_layers=int(arm_cfg.get("num_layers", 28))
        )
        drift_a = saved_idle_drift(model, fixed_ids.to(device))
        save_info_a = save_adapter_artifacts(
            model=model,
            stage_dir=stage_a_dir,
            stage="stage_a_cpt",
            arm_name=arm_name,
            arm_layers=arm_cfg["layers"],
            lora_config=lora_info,
            stage_result=stage_a_result,
            data_meta=cpt_meta,
            dataset_hashes=dataset_hashes,
            scope=scope_a,
            idle_drift=drift_a,
            model_info=model_info,
            amp_stats=amp_guard.stats(),
            commit_sha=commit_sha,
            base_model_name=model_name,
            max_seq_len=int(max_seq_len_cpt),
            lr=CPT_LR,
            epochs=int(cpt_epochs),
            grad_accum=int(grad_accum),
            seed=seed,
            device_name=result["device_name"],
            deadline_s=float(deadline_hours * 3600.0),
            extra={"partial": stage_a_status != "completed"},
        )
        result["stages"]["stage_a_cpt"] = {
            "status": stage_a_status,
            "stage_dir": str(stage_a_dir),
            "adapter_model_sha256": save_info_a["adapter_model_sha256"],
            "scope": scope_a,
            "idle_drift": float(drift_a),
            "steps_completed": int(stage_a_result.steps_completed),
            "microsteps": int(stage_a_result.microsteps),
            "epochs_completed": int(stage_a_result.epochs_completed),
            "tokens_processed": int(stage_a_result.tokens_processed),
            "wall_s": float(stage_a_result.wall_s),
            "train_wall_s": float(stage_a_result.train_wall_s),
            "tokens_per_sec": float(stage_a_result.tokens_processed)
            / max(1e-9, stage_a_result.train_wall_s),
            "first_loss": stage_a_result.first_loss,
            "last_loss": stage_a_result.last_loss,
            "wall_clock_stopped": bool(stage_a_result.wall_clock_stopped),
            "peak_vram_gb": float(_peak_vram_gb(device)),
            "loss_curve_path": str(loss_a),
        }
        if device.type == "cuda":
            torch.cuda.empty_cache()

        last_stage_name = "stage_a_cpt"
        last_stage_dir = stage_a_dir
        allow_stage_b = stage_a_status == "completed" and not result[
            "wall_clock_stopped"
        ]

        # ---- Stage B SFT ----
        if allow_stage_b:
            stage_b_dir = out_dir / "stage_b_sft"
            stage_b_dir.mkdir(parents=True, exist_ok=True)
            loss_b = stage_b_dir / "loss_curve.jsonl"
            if loss_b.exists():
                loss_b.unlink()
            stage_b_start = time.monotonic()
            stage_b_result: Optional[StageResult] = None
            stage_b_status = "not_started"
            try:
                stage_b_result = train_stage(
                    model,
                    stage="stage_b_sft",
                    arm_name=arm_name,
                    items=sft_items,
                    out_dir=stage_b_dir,
                    device=device,
                    epochs=1,
                    lr=SFT_LR,
                    grad_accum=int(grad_accum),
                    seed=seed + 1,
                    deadline_monotonic=deadline_monotonic,
                    amp_guard=amp_guard,
                    loss_curve_path=loss_b,
                    is_sft=True,
                    max_steps_override=max_steps_override,
                )
                stage_b_status = stage_b_result.status
            except AmpAbort as exc:
                stage_b_status = "amp_abort"
                result["error"] = f"stage_b_amp_abort: {exc}"
                stage_b_result = StageResult(
                    stage="stage_b_sft",
                    status="amp_abort",
                    wall_s=time.monotonic() - stage_b_start,
                    peak_vram_gb=_peak_vram_gb(device),
                )
            except Exception as exc:
                stage_b_status = "error"
                result["error"] = f"stage_b_error: {type(exc).__name__}: {exc}"
                stage_b_result = StageResult(
                    stage="stage_b_sft",
                    status="error",
                    wall_s=time.monotonic() - stage_b_start,
                    peak_vram_gb=_peak_vram_gb(device),
                )
            result["wall_clock_stopped"] = bool(
                result["wall_clock_stopped"]
                or (stage_b_result and stage_b_result.wall_clock_stopped)
            )
            scope_b = check_trainable_scope(
                model,
                arm_cfg["layers"],
                total_layers=int(arm_cfg.get("num_layers", 28)),
            )
            drift_b = saved_idle_drift(model, fixed_ids.to(device))
            save_info_b = save_adapter_artifacts(
                model=model,
                stage_dir=stage_b_dir,
                stage="stage_b_sft",
                arm_name=arm_name,
                arm_layers=arm_cfg["layers"],
                lora_config=lora_info,
                stage_result=stage_b_result,
                data_meta=sft_meta,
                dataset_hashes=dataset_hashes,
                scope=scope_b,
                idle_drift=drift_b,
                model_info=model_info,
                amp_stats=amp_guard.stats(),
                commit_sha=commit_sha,
                base_model_name=model_name,
                max_seq_len=int(max_seq_len_sft),
                lr=SFT_LR,
                epochs=1,
                grad_accum=int(grad_accum),
                seed=seed + 1,
                device_name=result["device_name"],
                deadline_s=float(deadline_hours * 3600.0),
                extra={
                    "partial": stage_b_status != "completed",
                    "verified_only": True,
                    "prompt_masked_with": -100,
                },
            )
            result["stages"]["stage_b_sft"] = {
                "status": stage_b_status,
                "stage_dir": str(stage_b_dir),
                "adapter_model_sha256": save_info_b["adapter_model_sha256"],
                "scope": scope_b,
                "idle_drift": float(drift_b),
                "steps_completed": int(stage_b_result.steps_completed),
                "microsteps": int(stage_b_result.microsteps),
                "epochs_completed": int(stage_b_result.epochs_completed),
                "tokens_processed": int(stage_b_result.tokens_processed),
                "wall_s": float(stage_b_result.wall_s),
                "train_wall_s": float(stage_b_result.train_wall_s),
                "tokens_per_sec": float(stage_b_result.tokens_processed)
                / max(1e-9, stage_b_result.train_wall_s),
                "first_loss": stage_b_result.first_loss,
                "last_loss": stage_b_result.last_loss,
                "wall_clock_stopped": bool(stage_b_result.wall_clock_stopped),
                "peak_vram_gb": float(_peak_vram_gb(device)),
                "loss_curve_path": str(loss_b),
            }
            last_stage_name = "stage_b_sft"
            last_stage_dir = stage_b_dir

        result["final_stage"] = last_stage_name
        result["final_stage_dir"] = str(last_stage_dir)
        result["amp_stats"] = amp_guard.stats()
        result["peak_vram_gb"] = _peak_vram_gb(device)
        result["peak_vram_reserved_gb"] = _peak_reserved_gb(device)
        result["setup_and_train_wall_s"] = float(time.monotonic() - start)

        # ---- Dev greedy generation ----
        # Generation is only attempted from a successfully saved/usable model.
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if not skip_dev_generation:
            dev_path = Path(dev_path_override or (data_dir / "dev.jsonl"))
            try:
                dev_summary = generate_dev_predictions(
                    model,
                    tokenizer,
                    dev_path=dev_path,
                    out_path=out_dir / "dev_preds.jsonl",
                    arm_name=arm_name,
                    stage_name=last_stage_name,
                    device=device,
                    max_new_tokens=int(dev_max_new_tokens),
                )
                result["dev_generation"] = dev_summary
            except Exception as exc:
                result["dev_generation"] = {
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[:2000],
                }
                result["error"] = result.get("error") or f"dev_generation: {exc}"

        final_status = "completed"
        if result.get("error"):
            final_status = "amp_abort" if "amp_abort" in str(result["error"]) else "error"
        elif result["wall_clock_stopped"] or any(
            str(v.get("status")) == "wall_clock_stopped"
            for v in result["stages"].values()
        ):
            final_status = "wall_clock_stopped"
        result["status"] = final_status
        result["finished_at"] = utc_now()
        result["wall_clock_s"] = float(time.monotonic() - start)
        write_json(out_dir / "train_result.json", result)
        return result
    except Exception as exc:
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        result["finished_at"] = utc_now()
        result["wall_clock_s"] = float(time.monotonic() - start)
        try:
            write_json(out_dir / "train_result.json", result)
        except Exception:
            pass
        raise


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", required=True, choices=["gate0", "calibrate", "train"]
    )
    parser.add_argument("--arm", required=True, choices=sorted(ARM_CONFIGS))
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cpt-epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--commit-sha", default="unknown")
    parser.add_argument("--deadline-hours", type=float, default=DEFAULT_DEADLINE_HOURS)
    parser.add_argument("--grad-accum", type=int, default=GRAD_ACCUM)
    parser.add_argument("--max-seq-len", type=int, default=CPT_MAX_SEQ_LEN)
    parser.add_argument("--lora-rank", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--lora-dropout", type=float, default=None)
    parser.add_argument("--skip-dev-generation", action="store_true")
    args = parser.parse_args(argv)
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    if args.mode in ("gate0", "calibrate"):
        res = run_gate_or_calibrate(
            mode=args.mode,
            arm_name=args.arm,
            data_dir=data_dir,
            out_dir=out_dir,
            model_name=args.model,
            steps=int(args.steps),
            seed=int(args.seed),
            commit_sha=args.commit_sha,
            deadline_hours=float(args.deadline_hours),
            grad_accum=int(args.grad_accum),
            max_seq_len=int(args.max_seq_len),
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
        )
        print(json.dumps(res, indent=2, sort_keys=True), flush=True)
        return 0 if res.get("status") == "ok" else 1
    res = run_full_training(
        arm_name=args.arm,
        data_dir=data_dir,
        out_dir=out_dir,
        model_name=args.model,
        cpt_epochs=int(args.cpt_epochs),
        seed=int(args.seed),
        commit_sha=args.commit_sha,
        deadline_hours=float(args.deadline_hours),
        grad_accum=int(args.grad_accum),
        max_seq_len_cpt=int(args.max_seq_len),
        max_seq_len_sft=SFT_MAX_SEQ_LEN,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        skip_dev_generation=bool(args.skip_dev_generation),
    )
    print(json.dumps(res, indent=2, sort_keys=True), flush=True)
    return 0 if res.get("status") in ("completed", "wall_clock_stopped") else 1


if __name__ == "__main__":
    raise SystemExit(main())
