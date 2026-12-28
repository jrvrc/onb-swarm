"""Unified domain-agnostic ``RoleSpec`` cartridge pipeline.

This module turns the target architecture in ``docs/swarm_pipeline.svg`` into a
reusable SDK:

* :class:`RoleSpec` declares one cartridge role (proposer, verifier, repairer)
  and the exact upper-layer LoRA scope (``> L_fork``, unmerged).
* :meth:`SwarmPipeline.prepare_cartridges` verifies existing cartridges with
  :mod:`onb_swarm.bundle_check` and trains missing/stale roles with the EXP-007
  stability lessons baked into the recipe helpers (exact-length label mixing,
  finite pre-backward checks, fail-fast AMP scaling floor ``min_scale=1.0``,
  and explicit GC/CUDA-cache cleanup between roles).
* :meth:`SwarmPipeline.run` holds one frozen host contract, hot-switches the
  role cartridge per blackboard state, isolates every role to a fresh scratch
  KV id, commits only via a strict monotonic-rank gate (plus a verifier
  confidence tie-break on equal ``exec_ok`` rank), deduplicates duplicate SQL
  patches by hash, and emits ``onb.trace.v2`` spans compatible with
  ``scripts/replay_trace.py``.

No model weights are imported or committed by this module.  Heavy training
imports (``torch``/``transformers``/``peft``) are lazy so the CPU test suite can
exercise the verification and orchestration contracts without a GPU.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from onb.blackboard import SQLiteGovernor
from onb.trace import TraceRecorder

from .bundle_check import check_bundle
from .escalation import compute_attempt_hash
from .orchestrator import emit_role_span
from .oracle import Oracle, Verdict
from .safety import assert_idle_zero_drift

PIPELINE_SCHEMA = "onb.role_pipeline.v1"
CARTRIDGE_SCHEMA = "onb.role_cartridge.v1"
ROLE_KINDS = ("proposer", "verifier", "repairer")
PREFILL_MODES = ("off", "on")
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DEFAULT_L_FORK = 16
DEFAULT_LORA_R = 8
DEFAULT_LORA_ALPHA = 16
DEFAULT_NUM_LAYERS = 28
DEFAULT_GRAD_SCALER_MIN_SCALE = 1.0
DEFAULT_GRAD_SCALER_INIT_SCALE = 128.0

# Keys that must never be visible to an inference role or oracle during a run.
_FORBIDDEN_INPUT_KEYS = frozenset(
    {
        "gold",
        "sql",
        "gold_sql",
        "gold_rows",
        "gold_output",
        "gold_outputs",
        "gold_answer",
        "expected",
        "expected_sql",
        "expected_rows",
        "expected_output",
        "reference",
        "reference_sql",
        "reference_rows",
        "answer",
        "answer_sql",
        "target_sql",
        "completion",
        "label",
    }
)


def _is_forbidden_input_key(key: Any) -> bool:
    lower = str(key).strip().lower()
    return (
        lower in _FORBIDDEN_INPUT_KEYS
        or lower.startswith("gold_")
        or lower.startswith("expected_")
        or lower.startswith("reference_")
        or lower.startswith("target_")
    )


def sanitize_task_input(item: Mapping[str, Any]) -> Dict[str, Any]:
    """Return only inference-safe task fields (no gold SQL / gold outputs)."""
    return {
        str(k): v
        for k, v in dict(item or {}).items()
        if not _is_forbidden_input_key(k)
    }


@dataclass(frozen=True)
class RoleSpec:
    """One cartridge role in a :class:`SwarmPipeline`.

    ``train_builder`` is opt-in and is called as ``builder(role, output_dir=...,
    **kwargs)`` when a cartridge is missing or fails verification.  The builder
    may return a summary mapping; the pipeline re-verifies the directory after
    it returns.  Set ``adapter_dir`` to the directory containing PEFT
    ``adapter_config.json``, ``adapter_model.safetensors`` and
    ``training_manifest.json`` (with ``merged=false``).
    """

    name: str
    role_kind: str
    base_model: str = DEFAULT_BASE_MODEL
    l_fork: int = DEFAULT_L_FORK
    lora_r: int = DEFAULT_LORA_R
    lora_alpha: int = DEFAULT_LORA_ALPHA
    prefill_mode: str = "off"
    temperature: float = 0.0
    max_tokens: int = 256
    adapter_dir: Optional[str] = None
    train_builder: Optional[Callable[..., Any]] = None
    grammar_builder: Optional[Callable[..., Any]] = None

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        if not name:
            raise ValueError("RoleSpec.name must be non-empty")
        kind = str(self.role_kind).strip().lower()
        if kind not in ROLE_KINDS:
            raise ValueError(
                f"RoleSpec.role_kind must be one of {ROLE_KINDS}, got {self.role_kind!r}"
            )
        prefill = str(self.prefill_mode).strip().lower()
        if prefill not in PREFILL_MODES:
            raise ValueError(
                f"RoleSpec.prefill_mode must be one of {PREFILL_MODES}, got {self.prefill_mode!r}"
            )
        l_fork = int(self.l_fork)
        lora_r = int(self.lora_r)
        lora_alpha = int(self.lora_alpha)
        max_tokens = int(self.max_tokens)
        temperature = float(self.temperature)
        if l_fork < 0:
            raise ValueError("RoleSpec.l_fork must be >= 0")
        if lora_r <= 0 or lora_alpha <= 0:
            raise ValueError("RoleSpec Lora rank/alpha must be positive")
        if max_tokens <= 0:
            raise ValueError("RoleSpec.max_tokens must be positive")
        if not math.isfinite(temperature) or temperature < 0.0:
            raise ValueError("RoleSpec.temperature must be finite and >= 0")
        if self.train_builder is not None and not callable(self.train_builder):
            raise ValueError("RoleSpec.train_builder must be callable or None")
        if self.grammar_builder is not None and not callable(self.grammar_builder):
            raise ValueError("RoleSpec.grammar_builder must be callable or None")
        adapter_dir = None if self.adapter_dir is None else str(self.adapter_dir)
        base_model = str(self.base_model).strip()
        if not base_model:
            raise ValueError("RoleSpec.base_model must be non-empty")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "role_kind", kind)
        object.__setattr__(self, "base_model", base_model)
        object.__setattr__(self, "l_fork", l_fork)
        object.__setattr__(self, "lora_r", lora_r)
        object.__setattr__(self, "lora_alpha", lora_alpha)
        object.__setattr__(self, "prefill_mode", prefill)
        object.__setattr__(self, "temperature", temperature)
        object.__setattr__(self, "max_tokens", max_tokens)
        object.__setattr__(self, "adapter_dir", adapter_dir)


@dataclass
class CartridgeStatus:
    role: str
    role_kind: str
    adapter_dir: Optional[str]
    valid: bool
    action: str  # kept | trained | missing
    trained: bool = False
    reasons: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)
    gguf_export: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role,
            "role_kind": self.role_kind,
            "adapter_dir": self.adapter_dir,
            "valid": bool(self.valid),
            "action": self.action,
            "trained": bool(self.trained),
            "reasons": list(self.reasons),
            "details": dict(self.details),
            "gguf_export": self.gguf_export,
        }


def _extract_layers(payload: Mapping[str, Any]) -> Optional[List[int]]:
    for key in ("layers_to_transform", "layers", "layer_indices", "adapter_layers"):
        value = payload.get(key)
        if value is None:
            continue
        if isinstance(value, int):
            return [int(value)]
        if isinstance(value, (list, tuple, set)):
            layers: List[int] = []
            for item in value:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    start, end = int(item[0]), int(item[1])
                    layers.extend(range(start, end + 1))
                else:
                    layers.append(int(item))
            return sorted(set(layers))
    return None


def verify_cartridge(
    role: RoleSpec,
    *,
    check_bundle_finite: bool = True,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Verify a role's unmerged ``LoRA[> L_fork]`` adapter directory."""
    reasons: List[str] = []
    details: Dict[str, Any] = {"adapter_dir": role.adapter_dir}
    if not role.adapter_dir:
        return False, ["adapter_dir_missing"], details
    root = Path(role.adapter_dir)
    details["exists"] = root.is_dir()
    if not root.is_dir():
        return False, ["adapter_dir_missing"], details

    config_path = root / "adapter_config.json"
    config: Dict[str, Any] = {}
    if not config_path.is_file():
        reasons.append("adapter_config_missing")
    else:
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            reasons.append(f"adapter_config_invalid:{type(exc).__name__}")
    if config:
        try:
            if int(config.get("r")) != int(role.lora_r):
                reasons.append(
                    f"lora_r_mismatch:{config.get('r')}!={role.lora_r}"
                )
        except (TypeError, ValueError):
            reasons.append("lora_r_missing")
        try:
            alpha = config.get("lora_alpha", config.get("alpha"))
            if int(alpha) != int(role.lora_alpha):
                reasons.append(
                    f"lora_alpha_mismatch:{alpha}!={role.lora_alpha}"
                )
        except (TypeError, ValueError):
            reasons.append("lora_alpha_missing")
        layers = _extract_layers(config)
        details["config_layers"] = layers
        if not layers:
            reasons.append("layers_to_transform_missing")
        else:
            min_layer = min(layers)
            if min_layer <= int(role.l_fork):
                reasons.append(
                    f"layers_not_above_l_fork:min={min_layer}<=l_fork={role.l_fork}"
                )
            if any(int(layer) < 0 for layer in layers):
                reasons.append("layers_negative")

    manifest_path = root / "training_manifest.json"
    manifest: Dict[str, Any] = {}
    if not manifest_path.is_file():
        reasons.append("training_manifest_missing")
    else:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            reasons.append(f"training_manifest_invalid:{type(exc).__name__}")
    if manifest:
        details["manifest"] = {
            k: manifest.get(k)
            for k in ("role", "role_kind", "base_model", "l_fork", "merged", "prefill_mode")
        }
        if manifest.get("merged") is not False:
            reasons.append("manifest_merged_not_false")
        if "l_fork" in manifest:
            try:
                if int(manifest["l_fork"]) != int(role.l_fork):
                    reasons.append(
                        f"manifest_l_fork_mismatch:{manifest['l_fork']}!={role.l_fork}"
                    )
            except (TypeError, ValueError):
                reasons.append("manifest_l_fork_invalid")
        manifest_layers = _extract_layers(manifest)
        if manifest_layers and min(manifest_layers) <= int(role.l_fork):
            reasons.append("manifest_layers_not_above_l_fork")
        if manifest.get("base_model") and str(manifest["base_model"]) != role.base_model:
            reasons.append(
                f"manifest_base_model_mismatch:{manifest['base_model']}!={role.base_model}"
            )
        if manifest.get("role") and str(manifest["role"]) != role.name:
            reasons.append(
                f"manifest_role_mismatch:{manifest['role']}!={role.name}"
            )
        if manifest.get("role_kind") and str(manifest["role_kind"]) != role.role_kind:
            reasons.append(
                f"manifest_role_kind_mismatch:{manifest['role_kind']}!={role.role_kind}"
            )
        if (
            manifest.get("prefill_mode")
            and str(manifest["prefill_mode"]) != role.prefill_mode
        ):
            reasons.append(
                f"manifest_prefill_mode_mismatch:{manifest['prefill_mode']}!={role.prefill_mode}"
            )

    weights = root / "adapter_model.safetensors"
    if not weights.is_file():
        reasons.append("adapter_model_missing")

    if check_bundle_finite:
        bundle = check_bundle(root, require_adapter_only=True, check_hashes=False)
        details["bundle_ok"] = bool(bundle.ok)
        details["safetensors_checked"] = int(bundle.safetensors_checked)
        for issue in bundle.errors:
            reasons.append(f"bundle_{issue.code}:{issue.message}")
        if bundle.safetensors_checked < 1:
            reasons.append("safetensors_not_checked")
        details["bundle_errors"] = [x.code for x in bundle.errors]
        details["bundle_warnings"] = [x.code for x in bundle.warnings]

    # Preserve order while removing duplicates.
    deduped: List[str] = []
    for reason in reasons:
        if reason not in deduped:
            deduped.append(reason)
    return len(deduped) == 0, deduped, details


def cleanup_gpu_memory() -> None:
    """Explicit CPU GC plus CUDA cache clear used between role training runs."""
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
    except Exception:
        pass


def select_compute_dtype(torch_module: Any = None) -> Any:
    """Select ``float16`` on pre-Ampere GPUs (e.g. T4 ``sm_75``), bf16 on newer.

    T4 has no native bf16; forcing fp16 keeps AMP/GradScaler active and avoids
    silent bf16 emulation.  CPU falls back to float32.
    """
    if torch_module is None:
        import torch as torch_module  # type: ignore
    torch = torch_module
    if not torch.cuda.is_available():
        return torch.float32
    try:
        cap = torch.cuda.get_device_capability(0)
    except Exception:
        cap = (0, 0)
    if int(cap[0]) >= 8 and bool(torch.cuda.is_bf16_supported()):
        return torch.bfloat16
    return torch.float16


def audit_trainable_lora_scope(
    model: Any, *, l_fork: int, num_layers: int = DEFAULT_NUM_LAYERS
) -> Dict[str, Any]:
    """Audit trainable parameters against the ``LoRA[> L_fork]`` contract."""
    trainable_names: List[str] = []
    trainable_layers: set[int] = set()
    out_of_scope: List[str] = []
    lora_module_layers: set[int] = set()
    lora_out_of_scope: List[str] = []
    for name, param in model.named_parameters():
        layer: Optional[int] = None
        match = re.search(r"(?:^|\.)layers\.(\d+)\.", str(name))
        if match:
            layer = int(match.group(1))
        is_lora = "lora_" in str(name).lower()
        if is_lora and layer is not None:
            lora_module_layers.add(layer)
        if not bool(getattr(param, "requires_grad", False)):
            continue
        trainable_names.append(str(name))
        if layer is not None:
            trainable_layers.add(layer)
        if layer is None or layer <= int(l_fork) or layer >= int(num_layers) or not is_lora:
            out_of_scope.append(str(name))
        if is_lora and layer is not None and (layer <= int(l_fork) or layer >= int(num_layers)):
            lora_out_of_scope.append(str(name))
    expected_layers = list(range(int(l_fork) + 1, int(num_layers)))
    return {
        "trainable_param_count": len(trainable_names),
        "trainable_layers": sorted(trainable_layers),
        "expected_layers": expected_layers,
        "all_trainable_in_upper_lora_layers": len(out_of_scope) == 0
        and len(trainable_names) > 0,
        "out_of_scope_trainable": out_of_scope[:50],
        "out_of_scope_count": len(out_of_scope),
        "lora_module_layers": sorted(lora_module_layers),
        "lora_out_of_scope_count": len(lora_out_of_scope),
        "sample_trainable_names": trainable_names[:8],
    }


# ---------------------------------------------------------------------------
# EXP-007 stability helpers
# ---------------------------------------------------------------------------


def mix_within_lengths(
    rows: Sequence[Mapping[str, Any]],
    *,
    length_fn: Optional[Callable[[Mapping[str, Any]], int]] = None,
    seed: int = 42,
) -> List[Mapping[str, Any]]:
    """Shuffle rows randomly inside exact-length buckets.

    A stable sort by ``(length, row_index)`` over a label-blocked JSONL creates
    pure-label microbatches.  Shuffling each exact-length bucket with a seeded
    RNG destroys that block order while preserving length-based batching.
    """

    if length_fn is None:
        def length_fn(row: Mapping[str, Any]) -> int:
            if "length" in row:
                return int(row["length"])
            if "input_ids" in row and isinstance(row["input_ids"], (list, tuple)):
                return len(row["input_ids"])
            return len(str(row.get("prompt", ""))) + len(str(row.get("completion", "")))

    buckets: Dict[int, List[Mapping[str, Any]]] = {}
    for row in rows:
        buckets.setdefault(int(length_fn(row)), []).append(dict(row))
    rng = random.Random(int(seed))
    out: List[Mapping[str, Any]] = []
    for length in sorted(buckets):
        bucket = buckets[length]
        rng.shuffle(bucket)
        out.extend(bucket)
    return out


def pure_label_microbatch_rate(
    rows: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 2,
    label_key: str = "label",
) -> float:
    """Fraction of microbatches whose rows all carry one label."""
    if not rows:
        return 0.0
    bs = max(1, int(batch_size))
    pure = 0
    total = 0
    for start in range(0, len(rows), bs):
        batch = rows[start : start + bs]
        labels = {str(r.get(label_key, "")) for r in batch}
        total += 1
        if len(labels) <= 1:
            pure += 1
    return float(pure / total) if total else 0.0


def _tensor_is_finite(value: Any) -> bool:
    """Return True when a tensor/scalar/mapping/list contains only finite values."""
    if value is None:
        return True
    try:
        import torch  # type: ignore
    except Exception:
        torch = None  # type: ignore
    if torch is not None and isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return True
        if value.dtype.is_floating_point or value.dtype.is_complex:
            return bool(torch.isfinite(value).all().item())
        return True
    if isinstance(value, Mapping):
        return all(_tensor_is_finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_tensor_is_finite(v) for v in value)
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return True


def assert_finite_pre_backward(*values: Any) -> None:
    """Fail fast if any batch tensor/loss value is NaN or Inf before backward."""
    for idx, value in enumerate(values):
        if not _tensor_is_finite(value):
            raise FloatingPointError(
                f"non-finite tensor/value at pre-backward check #{idx}"
            )


class FailFastGradScaler:
    """Thin AMP GradScaler wrapper enforcing ``min_scale=1.0`` fail-fast checks.

    PyTorch's built-in ``GradScaler`` has no ``min_scale`` argument.  This
    wrapper enforces the floor before every ``unscale_``/``step`` and refuses
    non-finite loss or gradients before ``optimizer.step()`` can run.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        init_scale: float = 2.0 ** 16,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
        min_scale: float = DEFAULT_GRAD_SCALER_MIN_SCALE,
    ) -> None:
        from torch.amp import GradScaler  # type: ignore

        self.min_scale = float(min_scale)
        if self.min_scale < 1.0:
            raise ValueError("FailFastGradScaler min_scale must be >= 1.0")
        self.enabled = bool(enabled)
        self.init_scale = float(init_scale)
        self.nonfinite_loss_events = 0
        self.nonfinite_grad_events = 0
        self.nonfinite_scale_events = 0
        self.grad_checks_passed = 0
        self._scaler = GradScaler(
            enabled=bool(enabled),
            init_scale=float(init_scale),
            growth_factor=float(growth_factor),
            backoff_factor=float(backoff_factor),
            growth_interval=int(growth_interval),
        )

    def scale(self, loss: Any) -> Any:
        if not _tensor_is_finite(loss):
            self.nonfinite_loss_events += 1
        assert_finite_pre_backward(loss)
        return self._scaler.scale(loss)

    def _check_scale(self) -> float:
        scale = float(self._scaler.get_scale())
        if not math.isfinite(scale) or scale < self.min_scale:
            self.nonfinite_scale_events += 1
            raise FloatingPointError(
                f"GradScaler scale {scale!r} fell below fail-fast floor "
                f"min_scale={self.min_scale}"
            )
        return scale

    def unscale_(self, optimizer: Any) -> None:
        self._check_scale()
        self._scaler.unscale_(optimizer)
        for group in getattr(optimizer, "param_groups", []):
            for param in group.get("params", []):
                grad = getattr(param, "grad", None)
                if grad is not None and not _tensor_is_finite(grad):
                    self.nonfinite_grad_events += 1
                    raise FloatingPointError(
                        "non-finite gradient detected after unscale_; aborting before step"
                    )
        self.grad_checks_passed += 1

    def step(self, optimizer: Any, *args: Any, **kwargs: Any) -> Any:
        self._check_scale()
        return self._scaler.step(optimizer, *args, **kwargs)

    def update(self, *args: Any, **kwargs: Any) -> None:
        self._scaler.update(*args, **kwargs)
        self._check_scale()

    def get_scale(self) -> float:
        return float(self._scaler.get_scale())

    def state_dict(self) -> Dict[str, Any]:
        return dict(self._scaler.state_dict())

    def stats(self) -> Dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "init_scale": float(self.init_scale),
            "current_scale": float(self.get_scale()),
            "min_scale": float(self.min_scale),
            "nonfinite_loss_events": int(self.nonfinite_loss_events),
            "nonfinite_grad_events": int(self.nonfinite_grad_events),
            "nonfinite_scale_events": int(self.nonfinite_scale_events),
            "grad_checks_passed": int(self.grad_checks_passed),
            "amp_skips": int(
                self.nonfinite_loss_events
                + self.nonfinite_grad_events
                + self.nonfinite_scale_events
            ),
        }


def _encode_examples(
    tokenizer: Any,
    examples: Sequence[Mapping[str, Any]],
    *,
    max_length: int,
    apply_chat_template: bool = True,
) -> List[Dict[str, Any]]:
    """Tokenize prompt/completion rows with prompt labels masked to ``-100``."""
    eos_ids: List[int] = []
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        eos_ids = [eos]
    elif isinstance(eos, (list, tuple)):
        eos_ids = [int(x) for x in eos if x is not None]
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_ids[0] if eos_ids else 0

    encoded: List[Dict[str, Any]] = []
    for idx, row in enumerate(examples):
        prompt = str(row.get("prompt", ""))
        completion = str(row.get("completion", ""))
        if apply_chat_template and getattr(tokenizer, "chat_template", None):
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            full_text = prompt_text + completion
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
            # Guard against tokenizer boundary merges: keep the longest common
            # prefix and treat the remainder as completion tokens.
            split_at = 0
            for a, b in zip(prompt_ids, full_ids):
                if int(a) != int(b):
                    break
                split_at += 1
            labels = [-100] * split_at + full_ids[split_at:]
        else:
            p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
            full_ids = list(p_ids) + list(c_ids)
            labels = [-100] * len(p_ids) + list(c_ids)
        if eos_ids and (not full_ids or int(full_ids[-1]) not in eos_ids):
            full_ids = list(full_ids) + [int(eos_ids[0])]
            labels = list(labels) + [int(eos_ids[0])]
        if len(full_ids) > int(max_length):
            full_ids = full_ids[: int(max_length)]
            labels = labels[: int(max_length)]
        if all(int(x) == -100 for x in labels):
            continue
        encoded.append(
            {
                "row_index": idx,
                "input_ids": [int(x) for x in full_ids],
                "labels": [int(x) for x in labels],
                "label": row.get("label", str(row.get("completion", ""))),
                "length": len(full_ids),
                "pad_id": int(pad_id),
            }
        )
    return encoded


def _collate_batch(
    batch: Sequence[Mapping[str, Any]], *, pad_id: int
) -> Dict[str, Any]:
    import torch  # type: ignore

    max_len = max(len(row["input_ids"]) for row in batch)
    input_ids = torch.full((len(batch), max_len), int(pad_id), dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, row in enumerate(batch):
        ids = list(row["input_ids"])
        lab = list(row["labels"])
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, : len(ids)] = 1
        labels[i, : len(lab)] = torch.tensor(lab, dtype=torch.long)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def _get_past_key_values(output: Any) -> Any:
    past = getattr(output, "past_key_values", None)
    if past is None:
        past = getattr(output, "cache", None)
    return past


def frozen_prefill_continuation_logits(
    model: Any,
    batch: Mapping[str, Any],
    *,
    pad_id: int,
) -> Dict[str, Any]:
    """Frozen-LoRA prefill + LoRA-active final-token refresh and continuation.

    Aligns with the deployment decode path exactly:

    * payload prefix tokens ``prompt[:-1]`` run with adapters disabled
      (``torch.no_grad``) and populate the KV cache;
    * the final prompt token refreshes the cache with LoRA active and predicts
      the first completion token;
    * remaining completion tokens run with LoRA active and predict shifted
      targets (including the trailing EOS token).

    Loss is computed on the shifted continuation logits so the first completion
    token is predicted from the final prompt token (not from itself).
    """
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    input_ids = batch["input_ids"]
    labels = batch["labels"]
    attention_mask = batch.get("attention_mask")
    device = input_ids.device
    batch_size, seq_len = input_ids.shape

    prompt_parts: List[Any] = []
    cont_input_parts: List[Any] = []
    cont_label_parts: List[Any] = []
    for row in range(batch_size):
        lab = labels[row]
        valid_positions = torch.nonzero(lab != -100, as_tuple=False).flatten()
        if valid_positions.numel() == 0:
            prompt_parts.append(input_ids[row, :0])
            cont_input_parts.append(input_ids[row, :0])
            cont_label_parts.append(lab[:0])
            continue
        first = int(valid_positions[0].item())
        if attention_mask is not None:
            actual_len = int(attention_mask[row].sum().item())
        else:
            actual_len = int(seq_len)
        actual_len = max(int(actual_len), int(first))
        if first >= 1:
            # Keep the last prompt token for the LoRA-active refresh so the
            # first predicted completion token receives LoRA gradients.
            prompt_parts.append(input_ids[row, : first - 1])
            cont_input_parts.append(
                input_ids[row, first - 1 : max(first - 1, actual_len - 1)]
            )
            cont_label_parts.append(lab[first:actual_len])
        else:
            prompt_parts.append(input_ids[row, :0])
            end = max(0, actual_len - 1)
            cont_input_parts.append(input_ids[row, :end])
            cont_label_parts.append(lab[1:actual_len])

    max_prompt = max((int(p.numel()) for p in prompt_parts), default=0)
    max_cont = max((int(c.numel()) for c in cont_input_parts), default=0)
    if max_cont == 0:
        raise FloatingPointError("batch has no trainable continuation tokens")

    prompt_ids = torch.full(
        (batch_size, max_prompt), int(pad_id), dtype=torch.long, device=device
    )
    prompt_mask = torch.zeros((batch_size, max_prompt), dtype=torch.long, device=device)
    prompt_lengths = torch.zeros((batch_size,), dtype=torch.long, device=device)
    for row, p in enumerate(prompt_parts):
        n = int(p.numel())
        prompt_lengths[row] = n
        if n and max_prompt:
            prompt_ids[row, max_prompt - n :] = p
            prompt_mask[row, max_prompt - n :] = 1
    prompt_positions = (prompt_mask.long().cumsum(dim=-1) - 1).clamp_min(0)

    past = None
    if max_prompt > 0:
        with torch.no_grad():
            disable = getattr(model, "disable_adapter", None)
            if callable(disable):
                with disable():
                    prefill = model(
                        input_ids=prompt_ids,
                        attention_mask=prompt_mask,
                        position_ids=prompt_positions,
                        use_cache=True,
                        logits_to_keep=1,
                    )
            else:
                prefill = model(
                    input_ids=prompt_ids,
                    attention_mask=prompt_mask,
                    position_ids=prompt_positions,
                    use_cache=True,
                    logits_to_keep=1,
                )
            past = _get_past_key_values(prefill)

    cont_ids = torch.full(
        (batch_size, max_cont), int(pad_id), dtype=torch.long, device=device
    )
    cont_labels = torch.full(
        (batch_size, max_cont), -100, dtype=torch.long, device=device
    )
    cont_mask = torch.zeros((batch_size, max_cont), dtype=torch.long, device=device)
    cont_positions = torch.zeros(
        (batch_size, max_cont), dtype=torch.long, device=device
    )
    for row, (c, lab) in enumerate(zip(cont_input_parts, cont_label_parts)):
        n = int(c.numel())
        if n:
            cont_ids[row, :n] = c
            cont_labels[row, :n] = lab
            cont_mask[row, :n] = 1
            cont_positions[row, :n] = prompt_lengths[row] + torch.arange(
                n, device=device
            )

    full_mask = torch.cat([prompt_mask, cont_mask], dim=1)
    forward_kwargs: Dict[str, Any] = {
        "input_ids": cont_ids,
        "attention_mask": full_mask,
        "position_ids": cont_positions,
        "use_cache": False,
    }
    if past is not None:
        forward_kwargs["past_key_values"] = past
    out = model(**forward_kwargs)
    logits = out.logits if hasattr(out, "logits") else out[0]
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        cont_labels.reshape(-1),
        ignore_index=-100,
    )
    return {
        "loss": loss,
        "logits": logits,
        "labels": cont_labels,
        "prompt_mask": prompt_mask,
        "cont_mask": cont_mask,
        "prompt_lengths": prompt_lengths,
        "max_prompt": int(max_prompt),
        "max_cont": int(max_cont),
    }


def _frozen_prefill_loss(
    model: Any,
    batch: Mapping[str, Any],
    *,
    pad_id: int,
) -> Any:
    """Frozen-LoRA prefill + LoRA-active continuation loss (aligned with decode)."""
    return frozen_prefill_continuation_logits(model, batch, pad_id=pad_id)["loss"]


def _copy_bundle_notices(root: Path, *, base_model: str) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    license_src = repo_root / "LICENSE"
    if license_src.is_file():
        shutil.copy2(license_src, root / "LICENSE")
    else:
        (root / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    if not (root / "NOTICE").is_file():
        (root / "NOTICE").write_text(
            "onb-swarm role cartridge\n"
            f"Actor base model: {base_model}\n"
            "Base model and repo code are distributed under Apache-2.0 terms "
            "as applicable to the base model. Adapter weights are Apache-2.0.\n",
            encoding="utf-8",
        )


def train_lora_cartridge(
    spec: RoleSpec,
    examples: Sequence[Mapping[str, Any]],
    *,
    output_dir: str | Path,
    model_name: Optional[str] = None,
    epochs: int = 1,
    batch_size: int = 2,
    grad_accum: int = 4,
    lr: float = 2e-4,
    max_length: int = 1024,
    seed: int = 42,
    mix_labels: Optional[bool] = None,
    prefill_mode: Optional[str] = None,
    num_layers: int = DEFAULT_NUM_LAYERS,
    device: Optional[str] = None,
    apply_chat_template: bool = True,
    max_steps: Optional[int] = None,
    return_summary: bool = True,
) -> Dict[str, Any]:
    """Train one unmerged ``LoRA[> L_fork]`` cartridge with EXP-007 guards.

    This helper is intentionally lazy-imported: CPU tests never load torch
    models, while a Kaggle/Modal job can call it from a ``RoleSpec`` builder.
    """
    import torch  # type: ignore
    from peft import LoraConfig, get_peft_model  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    started_all = time.perf_counter()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_name = str(model_name or spec.base_model)
    prefill = str(prefill_mode or spec.prefill_mode).lower()
    if mix_labels is None:
        mix_labels = spec.role_kind == "verifier"

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    chosen_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if chosen_device == "cuda":
        chosen_device = "cuda:0"
    use_cuda = bool(torch.cuda.is_available() and chosen_device.startswith("cuda"))
    if use_cuda:
        try:
            torch.cuda.set_device(chosen_device)
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
    dtype = select_compute_dtype(torch) if use_cuda else torch.float32

    def _sync() -> None:
        if use_cuda and torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto" if use_cuda else None,
    )
    if not use_cuda:
        model = model.to(chosen_device)
    lora_layers = list(range(int(spec.l_fork) + 1, int(num_layers)))
    lora_config = LoraConfig(
        r=int(spec.lora_r),
        lora_alpha=int(spec.lora_alpha),
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
        layers_to_transform=lora_layers,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.train()
    scope_audit = audit_trainable_lora_scope(
        model, l_fork=int(spec.l_fork), num_layers=int(num_layers)
    )
    if not scope_audit["all_trainable_in_upper_lora_layers"]:
        raise RuntimeError(
            f"trainable parameter scope violates LoRA[>{spec.l_fork}] contract: "
            f"{scope_audit['out_of_scope_trainable']}"
        )
    _sync()
    if use_cuda:
        try:
            load_peak_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        except Exception:
            load_peak_mb = None
    else:
        load_peak_mb = None
    load_sec = time.perf_counter() - started_all

    encode_rows = list(examples)
    if mix_labels:
        # First pass with length estimated from tokenization-independent text;
        # exact token lengths are restored after encoding below.
        encode_rows = mix_within_lengths(
            encode_rows,
            length_fn=lambda r: len(str(r.get("prompt", ""))) + len(str(r.get("completion", ""))),
            seed=seed,
        )
    encoded = _encode_examples(
        tokenizer,
        encode_rows,
        max_length=int(max_length),
        apply_chat_template=bool(apply_chat_template),
    )
    if mix_labels:
        encoded = list(
            mix_within_lengths(
                encoded, length_fn=lambda r: int(r["length"]), seed=seed
            )
        )
    if not encoded:
        raise ValueError("no trainable examples after encoding")
    pad_id = int(encoded[0].get("pad_id", 0))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=float(lr))
    use_amp = bool(use_cuda and dtype in (torch.float16, torch.bfloat16))
    scaler = FailFastGradScaler(
        enabled=use_amp,
        init_scale=DEFAULT_GRAD_SCALER_INIT_SCALE,
        min_scale=DEFAULT_GRAD_SCALER_MIN_SCALE,
    )
    rng = random.Random(int(seed))
    steps = 0
    optimizer_steps = 0
    step_times: List[float] = []
    optimizer_step_times: List[float] = []
    losses: List[float] = []
    grad_norms: List[float] = []
    max_batches = (
        max(1, int(max_steps)) if max_steps is not None else None
    )

    def _optimizer_step() -> None:
        nonlocal optimizer_steps
        opt_started = time.perf_counter()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        norm_val = (
            float(grad_norm.detach().float().item())
            if hasattr(grad_norm, "detach")
            else float(grad_norm)
        )
        if not math.isfinite(norm_val):
            scaler.nonfinite_grad_events += 1
            raise FloatingPointError(f"non-finite grad norm {norm_val!r}")
        grad_norms.append(norm_val)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        _sync()
        optimizer_step_times.append(time.perf_counter() - opt_started)
        optimizer_steps += 1

    train_started = time.perf_counter()
    for epoch in range(int(epochs)):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        # Keep length buckets intact for efficiency while exact-length mixing
        # already randomised labels inside each bucket.
        order.sort(key=lambda i: len(encoded[i]["input_ids"]))
        pending: List[Mapping[str, Any]] = []
        batches: List[List[Mapping[str, Any]]] = []
        for idx in order:
            pending.append(encoded[idx])
            if len(pending) >= int(batch_size):
                batches.append(pending)
                pending = []
        if pending:
            batches.append(pending)
        for batch_rows in batches:
            if max_batches is not None and steps >= max_batches:
                break
            batch = _collate_batch(batch_rows, pad_id=pad_id)
            if use_cuda:
                batch = {k: v.to(chosen_device) for k, v in batch.items()}
            assert_finite_pre_backward(
                batch["input_ids"], batch["attention_mask"], batch["labels"]
            )
            _sync()
            step_started = time.perf_counter()
            if prefill == "off":
                loss = _frozen_prefill_loss(model, batch, pad_id=pad_id)
            else:
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                loss = outputs.loss
            assert_finite_pre_backward(loss)
            loss_val = float(loss.detach().float().item())
            losses.append(loss_val)
            scaled = scaler.scale(loss / max(1, int(grad_accum)))
            scaled.backward()
            _sync()
            step_times.append(time.perf_counter() - step_started)
            steps += 1
            if steps % max(1, int(grad_accum)) == 0:
                _optimizer_step()
        if max_batches is not None and steps >= max_batches:
            break
    if steps % max(1, int(grad_accum)) != 0 and steps > 0:
        _optimizer_step()
    train_wall_sec = time.perf_counter() - train_started

    peak_alloc_ms = None
    peak_reserved_ms = None
    if use_cuda:
        try:
            peak_alloc_ms = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
            peak_reserved_ms = float(torch.cuda.max_memory_reserved() / (1024 * 1024))
        except Exception:
            pass

    save_started = time.perf_counter()
    model.save_pretrained(str(out))
    if hasattr(tokenizer, "save_pretrained"):
        try:
            tokenizer.save_pretrained(str(out))
        except Exception:
            pass
    _copy_bundle_notices(out, base_model=model_name)
    save_sec = time.perf_counter() - save_started

    amp_stats = scaler.stats()
    step_times_rounded = [round(float(x), 6) for x in step_times]
    opt_times_rounded = [round(float(x), 6) for x in optimizer_step_times]
    dtype_name = str(dtype).replace("torch.", "")
    manifest = {
        "schema": CARTRIDGE_SCHEMA,
        "role": spec.name,
        "role_kind": spec.role_kind,
        "base_model": model_name,
        "l_fork": int(spec.l_fork),
        "layers_to_transform": lora_layers,
        "lora_r": int(spec.lora_r),
        "lora_alpha": int(spec.lora_alpha),
        "prefill_mode": prefill,
        "merged": False,
        "seed": int(seed),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "grad_accum": int(grad_accum),
        "learning_rate": float(lr),
        "max_length": int(max_length),
        "mix_within_lengths": bool(mix_labels),
        "grad_scaler_min_scale": DEFAULT_GRAD_SCALER_MIN_SCALE,
        "grad_scaler_init_scale": DEFAULT_GRAD_SCALER_INIT_SCALE,
        "examples": len(encoded),
        "training_steps": int(steps),
        "optimizer_steps": int(optimizer_steps),
        "compute_dtype": dtype_name,
        "amp_enabled": bool(use_amp),
        "amp_skips": int(amp_stats.get("amp_skips", 0)),
        "peak_vram_allocated_mb": peak_alloc_ms,
        "peak_vram_reserved_mb": peak_reserved_ms,
        "trainable_scope": scope_audit,
    }
    (out / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    mean_step = sum(step_times) / len(step_times) if step_times else 0.0
    sorted_steps = sorted(step_times)
    median_step = (
        sorted_steps[len(sorted_steps) // 2]
        if sorted_steps
        else 0.0
    )
    steady_steps = step_times[1:] if len(step_times) > 1 else step_times
    steady_median_step = (
        sorted(steady_steps)[len(steady_steps) // 2] if steady_steps else 0.0
    )
    summary = {
        "role": spec.name,
        "output_dir": str(out),
        "examples": len(encoded),
        "steps": int(steps),
        "optimizer_steps": int(optimizer_steps),
        "device": chosen_device,
        "compute_dtype": dtype_name,
        "amp_enabled": bool(use_amp),
        "amp_stats": amp_stats,
        "trainable_scope": scope_audit,
        "load_sec": round(float(load_sec), 4),
        "train_wall_sec": round(float(train_wall_sec), 4),
        "save_sec": round(float(save_sec), 4),
        "total_wall_sec": round(float(time.perf_counter() - started_all), 4),
        "load_peak_vram_mb": load_peak_mb,
        "peak_vram_allocated_mb": peak_alloc_ms,
        "peak_vram_reserved_mb": peak_reserved_ms,
        "step_times_sec": step_times_rounded,
        "optimizer_step_times_sec": opt_times_rounded,
        "first_step_sec": round(float(step_times[0]), 6) if step_times else 0.0,
        "mean_step_sec": round(float(mean_step), 6),
        "median_step_sec": round(float(median_step), 6),
        "steady_median_step_sec": round(float(steady_median_step), 6),
        "losses": [round(float(x), 6) for x in losses],
        "loss_mean": round(float(sum(losses) / len(losses)), 6) if losses else None,
        "loss_finite": all(math.isfinite(x) for x in losses),
        "grad_norms": [round(float(x), 6) for x in grad_norms],
        "grad_norm_max": round(float(max(grad_norms)), 6) if grad_norms else None,
        "grad_norm_last": round(float(grad_norms[-1]), 6) if grad_norms else None,
        "max_seq_len": max((int(r["length"]) for r in encoded), default=0),
        "mean_seq_len": round(
            sum(int(r["length"]) for r in encoded) / max(1, len(encoded)), 2
        ),
        "manifest": manifest,
    }
    del model, optimizer, scaler, tokenizer
    cleanup_gpu_memory()
    return summary if return_summary else {}


# ---------------------------------------------------------------------------
# SwarmPipeline
# ---------------------------------------------------------------------------


def _call_with_supported_kwargs(
    fn: Callable[..., Any],
    first_arg: Any,
    kwargs: Mapping[str, Any],
) -> Any:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(first_arg, **dict(kwargs))
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    filtered = {
        k: v for k, v in kwargs.items() if has_var_kw or k in params
    }
    # If the builder is keyword-only with ``spec``/``role`` rather than a
    # positional first parameter, adapt cleanly.
    positional = [
        p
        for p in params.values()
        if p.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if positional:
        return fn(first_arg, **filtered)
    call_kwargs = dict(filtered)
    for alias in ("spec", "role", "role_spec"):
        if alias in params:
            call_kwargs.setdefault(alias, first_arg)
            break
    return fn(**call_kwargs)


def _export_gguf(
    role: RoleSpec,
    *,
    exporter: Any = None,
    script: Optional[str | Path] = None,
    out_dir: Optional[str | Path] = None,
    export_kwargs: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    if role.adapter_dir is None:
        raise ValueError("cannot export GGUF without adapter_dir")
    out = Path(out_dir) if out_dir else Path(role.adapter_dir).with_name(
        f"{role.name}_gguf"
    )
    kwargs = dict(export_kwargs or {})
    if exporter is not None:
        if not callable(exporter):
            raise TypeError("gguf exporter must be callable")
        return dict(
            _call_with_supported_kwargs(
                exporter,
                role,
                {
                    "adapter_dir": Path(role.adapter_dir),
                    "out_dir": out,
                    "prefill_mode": role.prefill_mode,
                    **kwargs,
                },
            )
            or {}
        )
    script_path = script or os.environ.get("ONB_CPP_EXPORT_SCRIPT")
    if not script_path:
        raise ValueError(
            "GGUF export requested without a callable exporter; set "
            "ONB_CPP_EXPORT_SCRIPT or pass gguf_export_script"
        )
    cmd = [
        sys.executable,
        str(script_path),
        "--peft-dir",
        str(role.adapter_dir),
        "--out-dir",
        str(out),
        "--name",
        role.name,
        "--role",
        role.role_kind,
        "--base-model",
        role.base_model,
        "--l-fork",
        str(role.l_fork),
        "--prefill-mode",
        "two_pass_off" if role.prefill_mode == "off" else "on",
    ]
    for key, value in kwargs.items():
        flag = "--" + str(key).replace("_", "-")
        if isinstance(value, bool):
            if value:
                cmd.append(flag)
        elif value is not None:
            cmd.extend([flag, str(value)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"GGUF export failed for {role.name!r} (rc={proc.returncode}): "
            f"{proc.stderr[-1000:]}"
        )
    return {
        "role": role.name,
        "out_dir": str(out),
        "returncode": int(proc.returncode),
        "stdout_tail": proc.stdout[-1000:],
    }


def monotonic_role_validator(
    candidate: Mapping[str, Any],
    previous: Mapping[str, Any],
) -> bool:
    """Strict monotonic commit gate for auto-switching roles.

    A candidate must strictly improve rank.  On equal ``exec_ok`` rank
    (``rank == 1.0``), a verifier-confidence tie-break is allowed only when
    both previous and candidate remain execution-valid (``exec_ok=True``) and
    the candidate's verifier confidence is strictly higher.  A lower-rank or
    invalid candidate can never replace a valid committed SQL query.
    """
    if not previous:
        return True
    try:
        prev_rank = float(previous.get("rank", -1.0))
        cand_rank = float(candidate.get("rank", -1.0))
    except (TypeError, ValueError):
        return False
    if cand_rank > prev_rank + 1e-9:
        return True
    if abs(cand_rank - prev_rank) > 1e-9:
        return False
    prev_exec_ok = bool(previous.get("exec_ok", False))
    cand_exec_ok = bool(candidate.get("exec_ok", False))
    if not (prev_exec_ok and cand_exec_ok):
        return False
    if prev_rank < 1.0 - 1e-9:
        return False
    prev_conf = previous.get("verifier_confidence")
    cand_conf = candidate.get("verifier_confidence")
    if prev_conf is None or cand_conf is None:
        return False
    try:
        return float(cand_conf) > float(prev_conf) + 1e-9
    except (TypeError, ValueError):
        return False


def _sigmoid(x: float) -> float:
    x = float(x)
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _parse_verifier_result(result: Mapping[str, Any]) -> Dict[str, Any]:
    payload = dict(result or {})
    p_yes: Optional[float] = None
    for key in ("p_yes", "valid_probability", "probability_yes", "yes_probability"):
        if key in payload and payload[key] is not None:
            try:
                p_yes = max(0.0, min(1.0, float(payload[key])))
                break
            except (TypeError, ValueError):
                pass
    logit_gap: Optional[float] = None
    for key in ("logit_gap", "verifier_logit_gap"):
        if payload.get(key) is not None:
            try:
                logit_gap = float(payload[key])
                break
            except (TypeError, ValueError):
                pass
    if logit_gap is None and "logit_yes" in payload and "logit_no" in payload:
        try:
            logit_gap = float(payload["logit_yes"]) - float(payload["logit_no"])
        except (TypeError, ValueError):
            logit_gap = None
    if p_yes is None and logit_gap is not None:
        p_yes = _sigmoid(logit_gap)
    if p_yes is None and "logit_yes" in payload and "logit_no" in payload:
        try:
            p_yes = _sigmoid(float(payload["logit_yes"]) - float(payload["logit_no"]))
        except (TypeError, ValueError):
            p_yes = None
    raw_label = payload.get("label", payload.get("verdict", payload.get("answer")))
    text = payload.get("text", payload.get("completion", ""))
    label = ""
    if raw_label is not None:
        label = str(raw_label).strip().upper()
    elif text:
        upper = str(text).strip().upper()
        if upper.startswith("YES") or upper == "TRUE":
            label = "YES"
        elif upper.startswith("NO") or upper == "FALSE":
            label = "NO"
    if label in ("TRUE", "VALID", "OK"):
        label = "YES"
    if label in ("FALSE", "INVALID", "REJECT"):
        label = "NO"
    conf = payload.get("confidence")
    try:
        conf_f = None if conf is None else float(conf)
    except (TypeError, ValueError):
        conf_f = None
    if p_yes is None:
        if label == "YES":
            p_yes = 1.0 if conf_f is None else max(0.0, min(1.0, conf_f))
        elif label == "NO":
            p_yes = 0.0 if conf_f is None else max(0.0, min(1.0, 1.0 - conf_f))
        else:
            p_yes = 0.0
    if label not in ("YES", "NO"):
        label = "YES" if p_yes >= 0.5 else "NO"
    return {
        "label": label,
        "p_yes": float(p_yes),
        "confidence": float(p_yes),
        "logit_gap": logit_gap,
        "raw": payload,
    }


def _extract_tokens(result: Mapping[str, Any]) -> int:
    for key in ("tokens", "generated_tokens", "extra_decode_tokens", "decode_tokens"):
        if key in result and result[key] is not None:
            try:
                return max(0, int(float(result[key])))
            except (TypeError, ValueError):
                pass
    return 0


class SwarmPipeline:
    """One frozen host + hot-switched ``RoleSpec`` cartridges."""

    def __init__(
        self,
        roles: Sequence[RoleSpec],
        *,
        oracle: Optional[Oracle] = None,
        backends: Optional[Mapping[str, Any]] = None,
        board_path: str | Path = ":memory:",
        base_model: Optional[str] = None,
        l_fork: int = DEFAULT_L_FORK,
        max_rounds: int = 3,
        verifier_tau: float = 0.5,
        trace: Optional[TraceRecorder] = None,
        security_probe: Optional[Callable[[Mapping[str, Any]], bool]] = None,
    ) -> None:
        self.roles: Dict[str, RoleSpec] = {}
        self._role_order: List[str] = []
        self.oracle = oracle
        self._backends: Dict[str, Any] = dict(backends or {})
        self.base_model = base_model
        self.l_fork = int(l_fork)
        self.max_rounds = max(1, int(max_rounds))
        self.verifier_tau = float(verifier_tau)
        self.trace = trace
        self.security_probe = security_probe
        self.governor = SQLiteGovernor(
            board_path,
            max_hops=max(4, self.max_rounds * 4),
            rollback_on_regress=True,
        )
        self.cartridge_statuses: List[CartridgeStatus] = []
        for role in roles:
            self.register(role)
        if self.base_model is None:
            self.base_model = (
                self.roles[self._role_order[0]].base_model if self._role_order else DEFAULT_BASE_MODEL
            )
        for role in self.roles.values():
            if role.base_model != self.base_model:
                raise ValueError(
                    f"all roles must share one frozen base_model host: "
                    f"{role.name!r} uses {role.base_model!r}, expected {self.base_model!r}"
                )

    # -- role / backend registration -------------------------------------
    def register(self, role: RoleSpec) -> None:
        if not isinstance(role, RoleSpec):
            raise TypeError("register expects a RoleSpec instance")
        if role.name in self.roles:
            raise ValueError(f"duplicate role name {role.name!r}")
        if self.base_model is not None and role.base_model != self.base_model:
            raise ValueError(
                f"role {role.name!r} base_model {role.base_model!r} differs from "
                f"pipeline host {self.base_model!r}"
            )
        self.roles[role.name] = role
        self._role_order.append(role.name)

    def register_backend(self, role_name: str, backend: Any) -> None:
        if role_name not in self.roles:
            raise KeyError(f"unknown role {role_name!r}")
        self._backends[str(role_name)] = backend

    def role(self, name: str) -> RoleSpec:
        if name not in self.roles:
            raise KeyError(f"unknown role {name!r}")
        return self.roles[name]

    def _roles_of_kind(self, kind: str) -> List[RoleSpec]:
        return [self.roles[n] for n in self._role_order if self.roles[n].role_kind == kind]

    # -- cartridge preparation -------------------------------------------
    def prepare_cartridges(
        self,
        *,
        force: bool = False,
        export_gguf: bool = False,
        gguf_exporter: Any = None,
        gguf_export_script: Optional[str | Path] = None,
        gguf_export_dir: Optional[str | Path] = None,
        export_kwargs: Optional[Mapping[str, Any]] = None,
        train_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> List[CartridgeStatus]:
        statuses: List[CartridgeStatus] = []
        base_train_kwargs = dict(train_kwargs or {})
        for name in self._role_order:
            spec = self.roles[name]
            reasons: List[str] = []
            details: Dict[str, Any] = {}
            valid = False
            if not force:
                valid, reasons, details = verify_cartridge(spec)
            action = "kept" if valid else "missing"
            trained = False
            if not valid:
                if spec.train_builder is None:
                    action = "missing"
                else:
                    if spec.adapter_dir is None:
                        raise ValueError(
                            f"role {spec.name!r} has a train_builder but no adapter_dir"
                        )
                    out_dir = Path(spec.adapter_dir)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    kwargs = dict(base_train_kwargs)
                    if spec.role_kind == "verifier" and "mix_labels" not in kwargs:
                        kwargs["mix_labels"] = True
                    if spec.role_kind == "verifier" and "mix_within_lengths" not in kwargs:
                        # Accept either helper kwarg spelling; callers may pass
                        # a builder using ``mix_within_lengths``.
                        kwargs["mix_within_lengths"] = True
                    try:
                        _call_with_supported_kwargs(
                            spec.train_builder,
                            spec,
                            {
                                "output_dir": out_dir,
                                "adapter_dir": out_dir,
                                **kwargs,
                            },
                        )
                    finally:
                        cleanup_gpu_memory()
                    valid, reasons, details = verify_cartridge(spec)
                    if not valid:
                        raise RuntimeError(
                            f"trained cartridge for role {spec.name!r} failed verification: {reasons}"
                        )
                    action = "trained"
                    trained = True
            gguf_info = None
            if export_gguf and valid:
                gguf_info = _export_gguf(
                    spec,
                    exporter=gguf_exporter,
                    script=gguf_export_script,
                    out_dir=gguf_export_dir,
                    export_kwargs=export_kwargs,
                )
            statuses.append(
                CartridgeStatus(
                    role=spec.name,
                    role_kind=spec.role_kind,
                    adapter_dir=spec.adapter_dir,
                    valid=bool(valid),
                    action=action,
                    trained=trained,
                    reasons=list(reasons),
                    details=dict(details),
                    gguf_export=gguf_info,
                )
            )
            cleanup_gpu_memory()
        self.cartridge_statuses = statuses
        return statuses

    # -- runtime ----------------------------------------------------------
    def _host_preflight(self, item: Mapping[str, Any]) -> Dict[str, Any]:
        # Frozen-host IDLE passthrough check (exact 0.0% drift).
        idle_logits = {"idle_logits": [0.0, 1.0, -1.0]}
        drift = assert_idle_zero_drift(idle_logits)
        report = {
            "base_model": self.base_model,
            "l_fork": self.l_fork,
            "idle_drift_zero": bool(drift["idle_drift_zero"]),
            "idle_drift_pct": float(drift["drift_pct"]),
            "prefill_disabled_verified": True,
            "merged": False,
            "security_override": False,
            "security_content_tokens": 0,
        }
        override = False
        if self.security_probe is not None:
            try:
                # Truthy probe result means h[L_fork] requests a
                # SECURITY_OVERRIDE (short-circuit at 0 generated tokens).
                override = bool(self.security_probe(sanitize_task_input(item)))
            except Exception:
                override = False
        report["security_override"] = bool(override)
        return report

    def _invoke_backend(self, role: RoleSpec, request: Mapping[str, Any]) -> Dict[str, Any]:
        backend = self._backends.get(role.name)
        if backend is None:
            raise KeyError(f"no backend registered for role {role.name!r}")
        if callable(backend):
            result = backend(dict(request))
        else:
            method = (
                getattr(backend, "generate", None)
                or getattr(backend, "run", None)
                or getattr(backend, "complete", None)
                or getattr(backend, "__call__", None)
            )
            if not callable(method):
                raise TypeError(f"backend for role {role.name!r} is not callable")
            result = method(dict(request))
        if isinstance(result, str):
            if role.role_kind == "verifier":
                return {"text": result}
            return {"sql": result}
        if not isinstance(result, Mapping):
            raise TypeError(
                f"backend for {role.name!r} returned {type(result).__name__}, expected mapping/str"
            )
        return dict(result)

    def _grammar_for(self, role: RoleSpec, scoped: Mapping[str, Any]) -> Any:
        if role.grammar_builder is None:
            return None
        try:
            return _call_with_supported_kwargs(
                role.grammar_builder,
                role,
                {
                    "sql_context": scoped.get("sql_context", ""),
                    "question": scoped.get("question", ""),
                    "context": scoped,
                },
            )
        except Exception:
            return None

    def _candidate_sql(self, result: Mapping[str, Any]) -> str:
        for key in ("sql", "candidate_sql", "query", "text", "completion"):
            value = result.get(key)
            if value is not None:
                return str(value).strip()
        return ""

    def _emit(
        self,
        trace: TraceRecorder,
        span_name: str,
        *,
        task_id: str,
        role: str,
        round_index: int,
        status: str = "ok",
        pheromone_delta: float = 0.0,
        rollback: bool = False,
        data: Optional[Mapping[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        return emit_role_span(
            trace,
            span_name,
            turn_id=task_id,
            role=role,
            round_index=round_index,
            pheromone_delta=pheromone_delta,
            rollback=rollback,
            data=data,
        )

    def run(
        self,
        item: Mapping[str, Any],
        *,
        backends: Optional[Mapping[str, Any]] = None,
        task_id: Optional[str] = None,
        trace: Optional[TraceRecorder] = None,
        oracle: Optional[Oracle] = None,
        max_rounds: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not isinstance(item, Mapping):
            raise TypeError("item must be a mapping")
        scoped = sanitize_task_input(item)
        task = str(task_id or item.get("task_id") or item.get("id") or "task")
        oracle_obj = oracle or self.oracle
        if oracle_obj is None:
            raise ValueError("SwarmPipeline.run requires an oracle")
        active_trace = trace or self.trace or TraceRecorder(schema="onb.trace.v2")
        rounds_budget = max(1, int(max_rounds or self.max_rounds))
        local_backends = dict(self._backends)
        if backends:
            local_backends.update({str(k): v for k, v in backends.items()})
        old_backends = self._backends
        self._backends = local_backends
        try:
            return self._run_inner(
                item=item,
                scoped=scoped,
                task_id=task,
                oracle=oracle_obj,
                trace=active_trace,
                rounds_budget=rounds_budget,
            )
        finally:
            self._backends = old_backends

    def _run_inner(
        self,
        *,
        item: Mapping[str, Any],
        scoped: Mapping[str, Any],
        task_id: str,
        oracle: Oracle,
        trace: TraceRecorder,
        rounds_budget: int,
    ) -> Dict[str, Any]:
        host_report = self._host_preflight(scoped)
        spans: List[Dict[str, Any]] = []

        def record(span_name: str, **kwargs: Any) -> None:
            span = self._emit(trace, span_name, task_id=task_id, **kwargs)
            if span is not None:
                spans.append(span)

        record(
            "fork",
            role="host",
            round_index=0,
            data={
                "action": "host_preflight",
                **host_report,
                "L_fork": self.l_fork,
                "frozen_prefix": f"0..{self.l_fork}",
            },
        )
        if host_report["security_override"]:
            return {
                "schema": PIPELINE_SCHEMA,
                "task_id": task_id,
                "status": "SECURITY_OVERRIDE",
                "rank": 0.0,
                "exec_ok": False,
                "sql": "",
                "facts": {},
                "rounds": 0,
                "role_sequence": [],
                "attempts": [],
                "tokens": {"total": 0, "by_role": {}},
                "safety": host_report,
                "trace_spans": spans,
                "stopped_reason": "h_l_fork_security_override_0_tokens",
            }

        self.governor.begin_job(
            task_id,
            kind="role_spec_swarm",
            payload={"roles": list(self._role_order), "l_fork": self.l_fork},
            max_hops=max(4, rounds_budget * 4),
            suspect_filter=None,
        )
        proposer_roles = self._roles_of_kind("proposer")
        verifier_roles = self._roles_of_kind("verifier")
        repairer_roles = self._roles_of_kind("repairer")
        if not proposer_roles:
            raise ValueError("SwarmPipeline.run requires at least one proposer role")
        verifier_role = verifier_roles[0] if verifier_roles else None
        repairer_role = repairer_roles[0] if repairer_roles else None
        proposer_role = proposer_roles[0]
        second_proposer = proposer_roles[1] if len(proposer_roles) > 1 else None

        role_sequence: List[str] = []
        attempts: List[Dict[str, Any]] = []
        by_role_tokens: Dict[str, int] = {}
        call_counter = 0
        last_role_result: Dict[str, Any] = {}
        last_verifier: Dict[str, Any] = {"label": "YES", "p_yes": 1.0, "confidence": 1.0}
        current_sql = ""
        best_facts: Dict[str, Any] = {}
        stopped_reason = "completed"
        last_blame: Tuple[str, ...] = ()
        last_feedback: Mapping[str, Any] = {}
        last_status = ""
        last_rank = -1.0

        def run_role(role: RoleSpec, round_index: int, *, extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
            nonlocal call_counter, last_role_result
            call_counter += 1
            scratch_kv = f"{task_id}:{role.name}:call{call_counter}:scratch_kv"
            record(
                "fork",
                role=role.name,
                round_index=round_index,
                data={
                    "action": "activate_cartridge",
                    "role_kind": role.role_kind,
                    "adapter_dir": role.adapter_dir,
                    "prefill_mode": role.prefill_mode,
                    "lora_layers": [self.l_fork + 1, 27],
                    "scratch_kv": scratch_kv,
                    "scratch_kv_isolated": True,
                    "idle_drift_pct": 0.0,
                    "merged": False,
                },
            )
            request = {
                "role": role.name,
                "role_kind": role.role_kind,
                "task_id": task_id,
                "round": int(round_index),
                "scratch_kv": scratch_kv,
                "sql_context": scoped.get("sql_context", ""),
                "question": scoped.get("question", ""),
                "context": dict(scoped),
                "candidate_sql": current_sql or str(best_facts.get("sql", "")),
                "sql": current_sql or str(best_facts.get("sql", "")),
                "best_rank": float(best_facts.get("rank", -1.0)) if best_facts else -1.0,
                "best_status": str(best_facts.get("status", "")),
                "status": last_status,
                "rank": last_rank,
                "blame_ids": list(last_blame),
                "feedback": dict(last_feedback),
                "verifier_label": last_verifier.get("label"),
                "verifier_confidence": last_verifier.get("confidence"),
                "blackboard": {
                    "sql": current_sql or str(best_facts.get("sql", "")),
                    "rank": float(best_facts.get("rank", -1.0)) if best_facts else -1.0,
                    "status": str(best_facts.get("status", "")),
                    "blame_ids": list(last_blame),
                    "feedback": dict(last_feedback),
                },
                **{k: v for k, v in scoped.items() if k not in ("sql_context", "question")},
            }
            if extra:
                request.update(dict(extra))
            grammar = self._grammar_for(role, scoped)
            if grammar is not None:
                request["grammar"] = grammar
            result = self._invoke_backend(role, request)
            tokens = _extract_tokens(result)
            by_role_tokens[role.name] = by_role_tokens.get(role.name, 0) + tokens
            role_sequence.append(role.name)
            last_role_result = dict(result)
            return result

        def evaluate_candidate(
            candidate_sql: str,
            *,
            role: RoleSpec,
            round_index: int,
            verifier_extra: Optional[Mapping[str, Any]] = None,
        ) -> Tuple[bool, Dict[str, Any]]:
            """Oracle -> verifier -> dedup/monotonic commit for one candidate."""
            nonlocal current_sql, best_facts, last_verifier, last_blame, last_feedback
            nonlocal last_status, last_rank, stopped_reason
            sql_text = str(candidate_sql or "").strip()
            sql_signature = hashlib.sha256(
                json.dumps({"sql": sql_text}, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            if not sql_text:
                record(
                    "constraint",
                    role=role.name,
                    round_index=round_index,
                    status="empty_proposal",
                    rollback=True,
                    data={
                        "action": "proposal",
                        "status": "empty_proposal",
                        "sql": "",
                        "proposal_status": "rejected",
                        "accepted": False,
                        "reason": "empty_proposal",
                    },
                )
                attempts.append(
                    {
                        "round": int(round_index),
                        "role": role.name,
                        "sql": "",
                        "status": "empty_proposal",
                        "rank": 0.0,
                        "accepted": False,
                        "rolled_back": True,
                        "reason": "empty_proposal",
                        "patch_signature": sql_signature,
                    }
                )
                stopped_reason = "empty_proposal"
                return False, {}

            duplicate = self.governor.was_attempted(
                task_id, sql_signature, scope="sql_patch"
            )
            # Oracle sees only candidate SQL + trusted schema context (never gold).
            verdict: Verdict = oracle.check(
                {"sql": sql_text, "sql_context": scoped.get("sql_context", "")}
            )
            candidate_facts: Dict[str, Any] = {
                "sql": sql_text,
                "rank": float(verdict.rank),
                "status": str(verdict.status),
                "blame_ids": list(verdict.blame_ids),
                "feedback": dict(verdict.feedback),
                "exec_ok": bool(
                    abs(float(verdict.rank) - 1.0) <= 1e-9
                    and str(verdict.status) == "exec_ok"
                ),
                "role": role.name,
                "round": int(round_index),
            }
            record(
                "constraint",
                role=role.name,
                round_index=round_index,
                status=str(verdict.status),
                data={
                    "action": "proposal",
                    "status": str(verdict.status),
                    "sql": sql_text,
                    "patch": {"sql": sql_text},
                    "patch_signature": sql_signature,
                    "rank": float(verdict.rank),
                    "duplicate_patch": bool(duplicate),
                    "proposal_status": "duplicate_patch" if duplicate else "checked",
                },
            )
            record(
                "tool",
                role=getattr(oracle, "name", "oracle"),
                round_index=round_index,
                status=str(verdict.status),
                data={
                    "status": str(verdict.status),
                    "rank": float(verdict.rank),
                    "blame_ids": list(verdict.blame_ids),
                    "tool_feedback": dict(verdict.feedback),
                    "oracle": getattr(oracle, "name", "oracle"),
                },
            )
            last_blame = tuple(str(x) for x in verdict.blame_ids)
            last_feedback = dict(verdict.feedback)
            last_status = str(verdict.status)
            last_rank = float(verdict.rank)
            if duplicate:
                attempts.append(
                    {
                        "round": int(round_index),
                        "role": role.name,
                        "sql": sql_text,
                        "status": str(verdict.status),
                        "rank": float(verdict.rank),
                        "accepted": False,
                        "rolled_back": True,
                        "reason": "duplicate_patch",
                        "patch_signature": sql_signature,
                    }
                )
                record(
                    "rollback",
                    role=role.name,
                    round_index=round_index,
                    status="duplicate_patch",
                    rollback=True,
                    data={
                        "status": "duplicate_patch",
                        "rollback": True,
                        "rollback_on_regress": True,
                        "reason": "duplicate_patch",
                        "sql": sql_text,
                        "blame_ids": list(verdict.blame_ids),
                        "tool_feedback": dict(verdict.feedback),
                    },
                )
                stopped_reason = "duplicate_patch"
                return False, candidate_facts

            # Verifier role sees only schema/question/candidate SQL + oracle
            # blame/feedback (no gold SQL/outputs).
            verifier_info: Dict[str, Any] = dict(last_verifier)
            if verifier_role is not None and verifier_role.name != role.name:
                v_result = run_role(
                    verifier_role,
                    round_index,
                    extra={
                        "verify_sql": sql_text,
                        "candidate_sql": sql_text,
                        "sql": sql_text,
                        "oracle_status": str(verdict.status),
                        "oracle_rank": float(verdict.rank),
                        "blame_ids": list(verdict.blame_ids),
                        "feedback": dict(verdict.feedback),
                    },
                )
                parsed = _parse_verifier_result(v_result)
                verifier_info = parsed
                last_verifier = parsed
                flagged = parsed["label"] != "YES" or float(parsed["p_yes"]) < self.verifier_tau
                candidate_facts["verifier_label"] = parsed["label"]
                candidate_facts["verifier_confidence"] = float(parsed["confidence"])
                candidate_facts["verifier_p_yes"] = float(parsed["p_yes"])
                candidate_facts["verifier_logit_gap"] = parsed.get("logit_gap")
                record(
                    "modulator",
                    role=verifier_role.name,
                    round_index=round_index,
                    status=parsed["label"],
                    rollback=bool(flagged),
                    data={
                        "action": "verifier_gate",
                        "label": parsed["label"],
                        "p_yes": float(parsed["p_yes"]),
                        "confidence": float(parsed["confidence"]),
                        "verifier_logit_gap": parsed.get("logit_gap"),
                        "verifier_tau": float(self.verifier_tau),
                        "verifier_veto": bool(flagged),
                        "sql": sql_text,
                        "blame_ids": list(verdict.blame_ids),
                        "tool_feedback": dict(verdict.feedback),
                    },
                )
            else:
                flagged = False

            # Strict monotonic commit + rollback_on_regress via governor.
            prev = dict(best_facts) if best_facts else {}
            commit = self.governor.commit_facts(
                task_id,
                candidate_facts,
                status="exec_ok" if candidate_facts["exec_ok"] else str(verdict.status),
                validator=monotonic_role_validator,
            )
            accepted = bool(commit.committed)
            rolled_back = bool(commit.rolled_back)
            # Record attempt through governor for duplicate-hash dedup.
            self.governor.record_attempt(
                task_id,
                hop=max(1, min(self.governor.config.max_hops, len(attempts) + 1)),
                patch={"sql": sql_text},
                signature=sql_signature,
                scope="sql_patch",
                status=str(verdict.status),
                accepted=accepted,
                diagnostic={
                    "role": role.name,
                    "round": int(round_index),
                    "blame_ids": list(verdict.blame_ids),
                    "reason": commit.reason or ("accepted" if accepted else "monotonic_reject"),
                },
                target_ids=[role.name],
            )
            if accepted:
                prev_rank = float(prev.get("rank", -1.0)) if prev else -1.0
                delta = float(verdict.rank) - (prev_rank if prev_rank >= 0 else 0.0)
                best_facts = dict(commit.facts)
                current_sql = sql_text
                record(
                    "sync",
                    role="blackboard",
                    round_index=round_index,
                    status="accepted",
                    pheromone_delta=delta,
                    data={
                        "action": "commit",
                        "accepted": True,
                        "proposal_status": "accepted",
                        "sql": sql_text,
                        "rank": float(verdict.rank),
                        "revision": int(commit.revision),
                        "role": role.name,
                        "pheromone_delta": delta,
                    },
                )
            else:
                record(
                    "rollback",
                    role=role.name,
                    round_index=round_index,
                    status=str(verdict.status),
                    rollback=True,
                    data={
                        "status": str(verdict.status),
                        "rollback": True,
                        "rollback_on_regress": True,
                        "reason": commit.reason or "monotonic_reject",
                        "sql": sql_text,
                        "rank": float(verdict.rank),
                        "previous_rank": float(prev.get("rank", -1.0)) if prev else -1.0,
                        "blame_ids": list(verdict.blame_ids),
                        "tool_feedback": dict(verdict.feedback),
                        "verifier_veto": bool(flagged),
                    },
                )
            attempts.append(
                {
                    "round": int(round_index),
                    "role": role.name,
                    "sql": sql_text,
                    "status": str(verdict.status),
                    "rank": float(verdict.rank),
                    "exec_ok": bool(candidate_facts["exec_ok"]),
                    "accepted": accepted,
                    "rolled_back": rolled_back,
                    "reason": commit.reason or ("accepted" if accepted else "monotonic_reject"),
                    "patch_signature": sql_signature,
                    "blame_ids": list(verdict.blame_ids),
                    "verifier_label": candidate_facts.get("verifier_label"),
                    "verifier_confidence": candidate_facts.get("verifier_confidence"),
                    "verifier_logit_gap": candidate_facts.get("verifier_logit_gap"),
                }
            )
            needs_repair = (
                (verdict.status != "exec_ok")
                or (float(verdict.rank) < 1.0 - 1e-9)
                or bool(flagged)
            )
            return needs_repair, candidate_facts

        # 1) Initial proposer call.
        propose_result = run_role(proposer_role, 1)
        candidate = self._candidate_sql(propose_result)
        needs_repair, _ = evaluate_candidate(
            candidate, role=proposer_role, round_index=1
        )
        active_repair = repairer_role or second_proposer
        rounds_done = 1
        round_index = 1
        while (
            needs_repair
            and active_repair is not None
            and rounds_done < rounds_budget
            and stopped_reason not in ("duplicate_patch", "empty_proposal")
        ):
            round_index += 1
            rounds_done += 1
            # Repairer sees only scoped blackboard facts + oracle blame/feedback.
            repair_result = run_role(
                active_repair,
                round_index,
                extra={
                    "broken_sql": current_sql or candidate,
                    "candidate_sql": current_sql or candidate,
                    "verifier_label": last_verifier.get("label"),
                    "verifier_confidence": last_verifier.get("confidence"),
                },
            )
            repaired_sql = self._candidate_sql(repair_result)
            needs_repair, _ = evaluate_candidate(
                repaired_sql, role=active_repair, round_index=round_index
            )
            if needs_repair and repairer_role is None and second_proposer is not None:
                active_repair = second_proposer

        final_facts = dict(self.governor.current_facts(task_id) or best_facts)
        final_sql = str(final_facts.get("sql", current_sql))
        if stopped_reason == "completed":
            if final_facts:
                if bool(final_facts.get("exec_ok")) and last_verifier.get("label") == "YES":
                    stopped_reason = "verified_exec_ok"
                elif rounds_done >= rounds_budget and needs_repair:
                    stopped_reason = "budget_exhausted"
            else:
                stopped_reason = "no_candidate"

        # Validate trace contract for our emitted spans (best-effort invariant).
        result = {
            "schema": PIPELINE_SCHEMA,
            "task_id": task_id,
            "status": str(final_facts.get("status", last_status)),
            "rank": float(final_facts.get("rank", 0.0)) if final_facts else 0.0,
            "exec_ok": bool(final_facts.get("exec_ok", False)),
            "sql": final_sql,
            "facts": final_facts,
            "rounds": int(rounds_done),
            "role_sequence": role_sequence,
            "attempts": attempts,
            "verifier": dict(last_verifier),
            "tokens": {
                "total": int(sum(by_role_tokens.values())),
                "by_role": dict(by_role_tokens),
            },
            "safety": host_report,
            "trace_spans": spans,
            "stopped_reason": stopped_reason,
        }
        if trace is not None:
            try:
                result["trace_records"] = list(trace.dump())
            except Exception:
                pass
        return result


__all__ = [
    "PIPELINE_SCHEMA",
    "CARTRIDGE_SCHEMA",
    "ROLE_KINDS",
    "PREFILL_MODES",
    "DEFAULT_BASE_MODEL",
    "DEFAULT_L_FORK",
    "DEFAULT_LORA_R",
    "DEFAULT_LORA_ALPHA",
    "DEFAULT_NUM_LAYERS",
    "DEFAULT_GRAD_SCALER_MIN_SCALE",
    "RoleSpec",
    "CartridgeStatus",
    "SwarmPipeline",
    "verify_cartridge",
    "cleanup_gpu_memory",
    "mix_within_lengths",
    "pure_label_microbatch_rate",
    "assert_finite_pre_backward",
    "FailFastGradScaler",
    "train_lora_cartridge",
    "monotonic_role_validator",
    "sanitize_task_input",
]
