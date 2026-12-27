"""Dory2.0 ``coda`` LoRA + GDP/Attention cache fork adapter (CPU-verifiable).

Inspects the lightweight Dory2.0 layout (52 layers = **14 prelude** input
layers, **24 core** shared recurrent layers run ``k`` times, **14 coda** output
layers) and provides a small, model-agnostic adapter for:

* mounting PEFT LoRA strictly on the **coda** mixer projection layers of the
  output block (zero LoRA modules / zero trainable parameters in the frozen
  ``prelude`` and ``core`` blocks);
* switching latent recurrence loops ``k ∈ {1..4}`` independently for the
  frozen ``IDLE`` path (``k_idle``) and the active ``ACTIVE`` coda path
  (``k_active``);
* keeping GDP recurrent/conv states and Attention KV caches separated per mode
  (with explicit cloning/forking between ``IDLE`` and ``ACTIVE`` paths) so the
  ``IDLE`` bypass with LoRA mounted produces exact ``0.0`` ``max_logits_abs_diff``
  against the vanilla model;
* rendering Dory2 ChatML prompts with ``enable_thinking=False`` and compiling
  the order-preserving (``sort_keys=False``, ``op`` first) ``atom1``/``atom2``
  XGrammar JSON schema used by the FOL compiler.

License attribution: Dory2.0 model weights are **OpenMDW-1.1**, distinct from
this repository core's Apache-2.0/MIT.  Layout/cache notes are based on the
public Hugging Face ``config.json`` metadata and NVIDIA NeMo Automodel
``dory2`` reference modeling code (Apache-2.0, Copyright NVIDIA Corporation),
inspected without downloading checkpoint weights.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

DORY2_MODEL_ID = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
DORY2_WEIGHT_LICENSE = "OpenMDW-1.1"
DORY2_REFERENCE_MODELING_LICENSE = "Apache-2.0 (NVIDIA NeMo Automodel dory2)"
ALLOWED_LOOP_COUNTS: Tuple[int, ...] = (1, 2, 3, 4)
MODE_IDLE = "IDLE"
MODE_ACTIVE = "ACTIVE"
DEFAULT_PROJECTION_NAMES: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "z_proj",
    "b_proj",
    "a_proj",
    "out_proj",
    "up_proj",
    "down_proj",
)

# Exact cache structure verified from the standalone inference wrapper used by
# EXP-005 and the NeMo Automodel reference Dory2Cache.
DORY2_CACHE_STRUCTURE: Dict[str, Any] = {
    "standalone_dory2_model_py": {
        "class": "Dory2Cache",
        "fields": {
            "attn_k": "dict[int, Tensor] full-attention key cache per slot [rows, KV heads, tokens, head_dim]",
            "attn_v": "dict[int, Tensor] full-attention value cache per slot",
            "conv_states": "dict[int, Tensor] GDP causal-conv window per slot [rows, conv_dim, width-1]",
            "recurrent_states": "dict[int, Tensor] GDP recurrent matrix per slot [rows, value_heads, key_dim, value_dim]",
            "tokens": "int cached token count",
            "num_loops": "int|None loop count the cache was built with; mismatch guard rejects reuse across k",
        },
        "slot_rule": "slot = layer_idx + loop * num_hidden_layers for core layers; coda uses slot = layer_idx",
    },
    "nemo_automodel_reference": {
        "class": "nemo_automodel.components.models.dory2.streams.Dory2Cache",
        "base": "DoryCache (DynamicCache attention KV layers + conv_states/recurrent_states/tokens)",
        "per_loop_mode": "appends deep-copied recurrent cache layers per loop; slot layer_idx + loop * num_hidden_layers",
        "last_loop_mode": "single attention KV cache per recurrent attention layer; loops 0..k-2 read it via DoryPastReader, only the last loop writes; memory stays at one-loop footprint",
    },
    "coda_cache_note": (
        "Only prelude/core layers are executed inside the recurrence loops; the 14 coda "
        "layers run once after loop aggregation (conditioned on conds[num_loops]). Cache "
        "separation between IDLE and ACTIVE must therefore isolate both the per-loop core "
        "GDP/Attention states and the shared coda GDP/Attention state."
    ),
}


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return int(default)


@dataclass(frozen=True)
class Dory2Layout:
    """Exact Dory2 block partition and cache-slot map."""

    num_hidden_layers: int
    n_input_layers: int
    n_recurrent_layers: int
    n_output_layers: int
    n_recurrent_loops: int
    loop_conditioning_max_loops: int
    layer_types: Tuple[str, ...]

    @classmethod
    def from_config(cls, config: Any) -> "Dory2Layout":
        num_layers = _as_int(_cfg_get(config, "num_hidden_layers", 52), 52)
        n_input = _as_int(_cfg_get(config, "n_input_layers", 14), 14)
        n_output = _as_int(_cfg_get(config, "n_output_layers", 14), 14)
        n_recurrent = _as_int(
            _cfg_get(config, "n_recurrent_layers", num_layers - n_input - n_output),
            num_layers - n_input - n_output,
        )
        if n_input < 0 or n_recurrent < 1 or n_output < 0:
            raise ValueError("invalid Dory2 layer partition")
        if n_input + n_recurrent + n_output != num_layers:
            raise ValueError(
                "n_input_layers + n_recurrent_layers + n_output_layers must equal num_hidden_layers"
            )
        layer_types_raw = _cfg_get(config, "layer_types", None)
        if layer_types_raw is None:
            layer_types = tuple("linear_attention" for _ in range(num_layers))
        else:
            layer_types = tuple(str(x) for x in layer_types_raw)
        if len(layer_types) != num_layers:
            raise ValueError(
                f"layer_types has {len(layer_types)} entries, expected {num_layers}"
            )
        n_loops = _as_int(_cfg_get(config, "n_recurrent_loops", 4), 4)
        max_loops = _as_int(
            _cfg_get(config, "loop_conditioning_max_loops", 4), 4
        )
        return cls(
            num_hidden_layers=num_layers,
            n_input_layers=n_input,
            n_recurrent_layers=n_recurrent,
            n_output_layers=n_output,
            n_recurrent_loops=n_loops,
            loop_conditioning_max_loops=max_loops,
            layer_types=layer_types,
        )

    @property
    def prelude_range(self) -> range:
        return range(0, self.n_input_layers)

    @property
    def core_range(self) -> range:
        return range(self.n_input_layers, self.n_input_layers + self.n_recurrent_layers)

    @property
    def coda_range(self) -> range:
        return range(
            self.n_input_layers + self.n_recurrent_layers,
            self.num_hidden_layers,
        )

    def classify_layer(self, layer_idx: int) -> Optional[str]:
        idx = int(layer_idx)
        if idx in self.prelude_range:
            return "prelude"
        if idx in self.core_range:
            return "core"
        if idx in self.coda_range:
            return "coda"
        return None

    def layer_role_slices(self) -> Dict[str, Dict[str, int]]:
        return {
            "prelude": {
                "start": self.prelude_range.start,
                "end": self.prelude_range.stop,
                "count": len(self.prelude_range),
            },
            "core": {
                "start": self.core_range.start,
                "end": self.core_range.stop,
                "count": len(self.core_range),
            },
            "coda": {
                "start": self.coda_range.start,
                "end": self.coda_range.stop,
                "count": len(self.coda_range),
            },
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_hidden_layers": self.num_hidden_layers,
            "n_input_layers": self.n_input_layers,
            "n_recurrent_layers": self.n_recurrent_layers,
            "n_output_layers": self.n_output_layers,
            "n_recurrent_loops": self.n_recurrent_loops,
            "loop_conditioning_max_loops": self.loop_conditioning_max_loops,
            "roles": self.layer_role_slices(),
            "layer_types": list(self.layer_types),
            "prelude_attention_layers": [
                i for i in self.prelude_range if self.layer_types[i] == "full_attention"
            ],
            "prelude_gdp_layers": [
                i for i in self.prelude_range if self.layer_types[i] == "linear_attention"
            ],
            "core_attention_layers": [
                i for i in self.core_range if self.layer_types[i] == "full_attention"
            ],
            "core_gdp_layers": [
                i for i in self.core_range if self.layer_types[i] == "linear_attention"
            ],
            "coda_attention_layers": [
                i for i in self.coda_range if self.layer_types[i] == "full_attention"
            ],
            "coda_gdp_layers": [
                i for i in self.coda_range if self.layer_types[i] == "linear_attention"
            ],
            "coda_mlp_layers": [
                i for i in self.coda_range if self.layer_types[i] == "mlp"
            ],
        }


def inspect_dory2_config(config: Any, *, prefix: str = "model") -> Dict[str, Any]:
    """Return module paths, block partition and cache/slot structure metadata."""
    layout = Dory2Layout.from_config(config)
    roles = layout.layer_role_slices()

    def _layer_paths(layer_range: Iterable[int]) -> List[Dict[str, Any]]:
        out = []
        for idx in layer_range:
            out.append(
                {
                    "layer_idx": int(idx),
                    "layer_type": layout.layer_types[int(idx)],
                    "module_path": f"{prefix}.layers.{int(idx)}",
                    "mixer_path": f"{prefix}.layers.{int(idx)}.mixer",
                    "norm_path": f"{prefix}.layers.{int(idx)}.norm",
                    "has_loop_conditioning": bool(idx >= layout.n_input_layers),
                    "loop_conditioning_path": (
                        f"{prefix}.layers.{int(idx)}.loop_conditioning"
                        if idx >= layout.n_input_layers
                        else None
                    ),
                }
            )
        return out

    return {
        "model_id": DORY2_MODEL_ID,
        "weight_license": DORY2_WEIGHT_LICENSE,
        "reference_modeling_license": DORY2_REFERENCE_MODELING_LICENSE,
        "config": {
            "model_type": _cfg_get(config, "model_type", "dory2"),
            "architectures": list(_cfg_get(config, "architectures", ["Dory2ForCausalLM"]) or []),
            "vocab_size": _as_int(_cfg_get(config, "vocab_size", 131072)),
            "hidden_size": _as_int(_cfg_get(config, "hidden_size", 3072)),
            "num_hidden_layers": layout.num_hidden_layers,
            "n_input_layers": layout.n_input_layers,
            "n_recurrent_layers": layout.n_recurrent_layers,
            "n_output_layers": layout.n_output_layers,
            "n_recurrent_loops": layout.n_recurrent_loops,
            "loop_conditioning_hidden_size": _as_int(
                _cfg_get(config, "loop_conditioning_hidden_size", 256)
            ),
            "loop_conditioning_max_loops": layout.loop_conditioning_max_loops,
            "loop_adapter_rank": _as_int(_cfg_get(config, "loop_adapter_rank", 256)),
            "linear_num_householder": _as_int(
                _cfg_get(config, "linear_num_householder", 3)
            ),
        },
        "layout": layout.to_dict(),
        "module_paths": {
            "embed_tokens": f"{prefix}.embed_tokens",
            "layers_prefix": f"{prefix}.layers",
            "norm_f": f"{prefix}.norm_f",
            "loop_conditioner": f"{prefix}.loop_conditioner",
            "loop_seam": f"{prefix}.loop_seam",
            "state_update": f"{prefix}.state_update",
            "lm_head": "lm_head",
            "prelude": {
                "range": [roles["prelude"]["start"], roles["prelude"]["end"]],
                "count": roles["prelude"]["count"],
                "layers": _layer_paths(layout.prelude_range),
            },
            "core": {
                "range": [roles["core"]["start"], roles["core"]["end"]],
                "count": roles["core"]["count"],
                "layers": _layer_paths(layout.core_range),
            },
            "coda": {
                "range": [roles["coda"]["start"], roles["coda"]["end"]],
                "count": roles["coda"]["count"],
                "layers": _layer_paths(layout.coda_range),
            },
        },
        "cache_slots": {
            "prelude_slots": list(layout.prelude_range),
            "core_slots_per_loop": {
                str(loop): [
                    int(idx) + loop * layout.num_hidden_layers
                    for idx in layout.core_range
                ]
                for loop in range(layout.n_recurrent_loops)
            },
            "coda_slots": list(layout.coda_range),
            "core_attention_slots_per_loop": {
                str(loop): [
                    int(idx) + loop * layout.num_hidden_layers
                    for idx in layout.core_range
                    if layout.layer_types[int(idx)] == "full_attention"
                ]
                for loop in range(layout.n_recurrent_loops)
            },
            "core_gdp_slots_per_loop": {
                str(loop): [
                    int(idx) + loop * layout.num_hidden_layers
                    for idx in layout.core_range
                    if layout.layer_types[int(idx)] == "linear_attention"
                ]
                for loop in range(layout.n_recurrent_loops)
            },
            "coda_attention_slots": [
                int(idx)
                for idx in layout.coda_range
                if layout.layer_types[int(idx)] == "full_attention"
            ],
            "coda_gdp_slots": [
                int(idx)
                for idx in layout.coda_range
                if layout.layer_types[int(idx)] == "linear_attention"
            ],
        },
        "cache_structure": copy.deepcopy(DORY2_CACHE_STRUCTURE),
    }


def unwrap_dory2_base_model(model: Any) -> Any:
    """Return the underlying Dory2 causal-LM module (unwrap PEFT if needed)."""
    current = model
    for _ in range(4):
        if hasattr(current, "peft_config"):
            if hasattr(current, "get_base_model"):
                try:
                    base = current.get_base_model()
                except Exception:
                    base = None
                if base is not None and base is not current:
                    current = base
                    continue
            base_model = getattr(current, "base_model", None)
            if base_model is not None and hasattr(base_model, "model"):
                current = base_model.model
                continue
        break
    return current


def _get_layout_and_layers(model: Any) -> Tuple[Any, Dory2Layout, Any, str]:
    base = unwrap_dory2_base_model(model)
    config = getattr(base, "config", None)
    if config is None:
        raise ValueError("Dory2 model must expose a .config")
    layout = Dory2Layout.from_config(config)
    if hasattr(base, "model") and hasattr(base.model, "layers"):
        return base, layout, base.model.layers, "model"
    if hasattr(base, "layers"):
        return base, layout, base.layers, ""
    raise ValueError("cannot locate Dory2 layers (expected model.model.layers or model.layers)")


def _coda_projection_spec(model: Any) -> Dict[str, Any]:
    base, layout, layers, prefix = _get_layout_and_layers(model)
    prefix = prefix or ""
    coda_layers = list(layout.coda_range)
    try:
        import torch
    except Exception:  # pragma: no cover - torch is an optional eval extra
        torch = None  # type: ignore[assignment]

    projection_names: List[str] = []
    target_full_paths: List[str] = []
    for idx in coda_layers:
        if idx >= len(layers):
            continue
        mixer = getattr(layers[idx], "mixer", None)
        if mixer is None:
            continue
        for name, child in mixer.named_children():
            is_linear = False
            if torch is not None:
                is_linear = isinstance(child, torch.nn.Linear)
            if not is_linear:
                is_linear = (
                    name in DEFAULT_PROJECTION_NAMES
                    and hasattr(child, "weight")
                )
            if not is_linear:
                continue
            if name not in projection_names:
                projection_names.append(name)
            path_prefix = f"{prefix}.layers.{idx}.mixer" if prefix else f"layers.{idx}.mixer"
            target_full_paths.append(f"{path_prefix}.{name}")
    projection_names = sorted(set(projection_names)) or sorted(DEFAULT_PROJECTION_NAMES)
    layer_alt = "|".join(str(i) for i in coda_layers)
    proj_alt = "|".join(re.escape(n) for n in projection_names)
    if prefix:
        regex = (
            rf"^{re.escape(prefix)}\.layers\.(?:{layer_alt})\.mixer\."
            rf"(?:{proj_alt})$"
        )
    else:
        regex = rf"^layers\.(?:{layer_alt})\.mixer\.(?:{proj_alt})$"
    return {
        "base_model": base,
        "layout": layout,
        "layers": layers,
        "prefix": prefix,
        "coda_layers": coda_layers,
        "projection_names": projection_names,
        "target_regex": regex,
        "target_full_paths": target_full_paths,
        "target_module_count": len(target_full_paths),
    }


def _clone_value(value: Any) -> Any:
    try:
        import torch

        if torch.is_tensor(value):
            return value.detach().clone()
    except Exception:
        pass
    if isinstance(value, dict):
        return {k: _clone_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_clone_value(v) for v in value)
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


def clone_dory2_cache(cache: Any) -> Any:
    """Deep-clone GDP recurrent/conv state + Attention KV cache tensors."""
    if cache is None:
        return None
    try:
        cloned = type(cache)()
    except Exception:
        cloned = SimpleNamespace()
    handled: set = set()
    for attr in ("attn_k", "attn_v", "conv_states", "recurrent_states"):
        if hasattr(cache, attr):
            mapping = getattr(cache, attr)
            if isinstance(mapping, Mapping):
                setattr(
                    cloned,
                    attr,
                    {k: _clone_value(v) for k, v in mapping.items()},
                )
            else:
                setattr(cloned, attr, _clone_value(mapping))
            handled.add(attr)
    if hasattr(cache, "layers"):
        try:
            setattr(cloned, "layers", copy.deepcopy(cache.layers))
        except Exception:
            pass
        handled.add("layers")
    for attr, value in getattr(cache, "__dict__", {}).items():
        if attr in handled or attr in ("attn_k", "attn_v", "conv_states", "recurrent_states", "layers"):
            continue
        setattr(cloned, attr, _clone_value(value))
    return cloned


def _iter_cache_tensors(cache: Any) -> Iterable[Any]:
    try:
        import torch
    except Exception:
        return
    if cache is None:
        return
    for attr in ("attn_k", "attn_v", "conv_states", "recurrent_states"):
        mapping = getattr(cache, attr, None)
        if isinstance(mapping, Mapping):
            for value in mapping.values():
                if torch.is_tensor(value):
                    yield value
    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple)):
        for layer in layers:
            for name in ("keys", "values"):
                value = getattr(layer, name, None)
                if torch.is_tensor(value):
                    yield value


def caches_share_storage(cache_a: Any, cache_b: Any) -> bool:
    """Return True if two caches alias any tensor storage (for tests)."""
    ptrs_a = {int(t.untyped_storage().data_ptr()) for t in _iter_cache_tensors(cache_a)}
    ptrs_b = {int(t.untyped_storage().data_ptr()) for t in _iter_cache_tensors(cache_b)}
    return bool(ptrs_a & ptrs_b)


def describe_dory2_cache(cache: Any) -> Dict[str, Any]:
    """JSON-friendly summary of GDP recurrent/conv and Attention KV cache shapes."""
    out: Dict[str, Any] = {
        "class": type(cache).__name__ if cache is not None else None,
        "tokens": getattr(cache, "tokens", None),
        "num_loops": getattr(cache, "num_loops", None),
    }
    def _shapes(mapping: Any) -> Dict[str, List[int]]:
        shapes: Dict[str, List[int]] = {}
        if isinstance(mapping, Mapping):
            for key, value in mapping.items():
                shape = getattr(value, "shape", None)
                shapes[str(key)] = [int(x) for x in shape] if shape is not None else []
        return shapes

    out["attn_k"] = _shapes(getattr(cache, "attn_k", {}))
    out["attn_v"] = _shapes(getattr(cache, "attn_v", {}))
    out["conv_states"] = _shapes(getattr(cache, "conv_states", {}))
    out["recurrent_states"] = _shapes(getattr(cache, "recurrent_states", {}))
    out["has_reference_dynamic_cache_layers"] = bool(
        getattr(cache, "layers", None)
    )
    return out


class Dory2CacheManager:
    """Keeps separate cache slots for each ``(mode, k)`` path."""

    def __init__(self) -> None:
        self._caches: Dict[Tuple[str, int], Any] = {}

    @staticmethod
    def _key(mode: Any, k: Any) -> Tuple[str, int]:
        return str(mode).upper(), int(k)

    def get(self, mode: str, k: int) -> Any:
        return self._caches.get(self._key(mode, k))

    def set(self, mode: str, k: int, cache: Any) -> None:
        if cache is None:
            return
        cache_loops = getattr(cache, "num_loops", None)
        if cache_loops is not None and int(cache_loops) != int(k):
            raise ValueError(
                f"cache built with num_loops={cache_loops} cannot be stored for k={k}"
            )
        self._caches[self._key(mode, k)] = cache

    def clear(self, mode: Optional[str] = None, k: Optional[int] = None) -> None:
        if mode is None and k is None:
            self._caches.clear()
            return
        keys = list(self._caches)
        for key in keys:
            if mode is not None and key[0] != str(mode).upper():
                continue
            if k is not None and key[1] != int(k):
                continue
            del self._caches[key]

    def keys(self) -> List[List[Any]]:
        return [[key[0], key[1]] for key in sorted(self._caches)]

    def clone_between(
        self,
        from_mode: str,
        from_k: int,
        to_mode: str,
        to_k: Optional[int] = None,
    ) -> Any:
        source = self.get(from_mode, from_k)
        if source is None:
            raise KeyError(f"no cached Dory2 cache for {(from_mode, from_k)}")
        target_k = int(from_k if to_k is None else to_k)
        target = clone_dory2_cache(source)
        if target is not None and hasattr(target, "num_loops"):
            if getattr(target, "num_loops", None) is not None:
                target.num_loops = target_k
        self.set(to_mode, target_k, target)
        return target


class Dory2ForkAdapter:
    """``IDLE``/``ACTIVE`` loop switcher + coda-only PEFT LoRA + cache isolation."""

    def __init__(
        self,
        model: Any,
        *,
        mount_coda_lora: bool = False,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
        lora_init_weights: bool = True,
        k_idle: Optional[int] = None,
        k_active: Optional[int] = None,
        max_loops: int = 4,
        cache_manager: Optional[Dory2CacheManager] = None,
    ) -> None:
        base, layout, _layers, _prefix = _get_layout_and_layers(model)
        self.vanilla_model = base
        self.model = model
        self.config = getattr(base, "config", None)
        self.layout = layout
        self.max_loops = min(int(max_loops), max(ALLOWED_LOOP_COUNTS))
        default_k = min(max(1, int(layout.n_recurrent_loops)), self.max_loops)
        self.k_idle = int(default_k if k_idle is None else k_idle)
        self.k_active = int(default_k if k_active is None else k_active)
        self._validate_loop(self.k_idle)
        self._validate_loop(self.k_active)
        self.mode = MODE_IDLE
        self.caches = cache_manager or Dory2CacheManager()
        self.peft_model: Any = None
        self.lora_attached = False
        self.lora_scope: Optional[Dict[str, Any]] = None
        if mount_coda_lora:
            self.attach_coda_lora(
                r=lora_r,
                alpha=lora_alpha,
                dropout=lora_dropout,
                init_lora_weights=lora_init_weights,
            )
        else:
            self.set_mode(MODE_IDLE)

    # ---------------------------------------------------------------- loops
    def _validate_loop(self, k: Any) -> int:
        value = int(k)
        if value not in ALLOWED_LOOP_COUNTS or value > self.max_loops:
            raise ValueError(
                f"loop count k must be in 1..{self.max_loops} "
                f"(supported {ALLOWED_LOOP_COUNTS}), got {k!r}"
            )
        return value

    def effective_k(self) -> int:
        return self.k_idle if self.mode == MODE_IDLE else self.k_active

    def set_loops(self, k: int, *, mode: Optional[str] = None) -> Dict[str, Any]:
        value = self._validate_loop(k)
        if mode is None:
            self.k_idle = value
            self.k_active = value
            self.caches.clear()
        else:
            target = str(mode).upper()
            if target == MODE_IDLE:
                self.k_idle = value
                self.caches.clear(mode=MODE_IDLE)
            elif target == MODE_ACTIVE:
                self.k_active = value
                self.caches.clear(mode=MODE_ACTIVE)
            else:
                raise ValueError(f"unknown mode {mode!r}")
        return self.state()

    def set_mode(self, mode: str) -> Dict[str, Any]:
        target = str(mode).upper()
        if target not in (MODE_IDLE, MODE_ACTIVE):
            raise ValueError(f"unknown mode {mode!r}; expected IDLE or ACTIVE")
        if self.lora_attached and self.peft_model is not None:
            if target == MODE_IDLE:
                self.peft_model.disable_adapter_layers()
            else:
                self.peft_model.enable_adapter_layers()
        self.mode = target
        return self.state()

    def switch(
        self,
        *,
        mode: Optional[str] = None,
        k: Optional[int] = None,
        refresh_cache: bool = True,
    ) -> Dict[str, Any]:
        if mode is not None:
            self.set_mode(mode)
        if k is not None:
            self.set_loops(k, mode=self.mode)
        if refresh_cache:
            self.caches.clear()
        return self.state()

    def state(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "k_idle": int(self.k_idle),
            "k_active": int(self.k_active),
            "effective_k": int(self.effective_k()),
            "lora_attached": bool(self.lora_attached),
            "max_loops": int(self.max_loops),
            "cache_keys": self.caches.keys(),
        }

    # -------------------------------------------------------- coda-only LoRA
    def attach_coda_lora(
        self,
        *,
        r: int = 8,
        alpha: int = 16,
        dropout: float = 0.0,
        init_lora_weights: bool = True,
    ) -> Dict[str, Any]:
        if self.lora_attached:
            return dict(self.lora_scope or {})
        try:
            from peft import LoraConfig, get_peft_model
        except Exception as exc:  # pragma: no cover - optional extra
            raise RuntimeError("PEFT is required for coda LoRA") from exc
        base, layout, _layers, _prefix = _get_layout_and_layers(self.model)
        target_spec = _coda_projection_spec(base)
        for param in base.parameters():
            param.requires_grad_(False)
        peft_config = LoraConfig(
            r=int(r),
            lora_alpha=int(alpha),
            lora_dropout=float(dropout),
            bias="none",
            target_modules=target_spec["target_regex"],
            init_lora_weights=bool(init_lora_weights),
        )
        peft_model = get_peft_model(base, peft_config)
        self.model = peft_model
        self.peft_model = peft_model
        self.lora_attached = True
        self.lora_scope = self._build_lora_scope_report(
            peft_model,
            layout,
            target_spec=target_spec,
            r=r,
            alpha=alpha,
            dropout=dropout,
        )
        self.set_mode(MODE_IDLE)
        return dict(self.lora_scope)

    def _layer_index_from_module_name(self, name: str) -> Optional[int]:
        match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", str(name))
        if match:
            return int(match.group(1))
        return None

    def _build_lora_scope_report(
        self,
        model: Any,
        layout: Dory2Layout,
        *,
        target_spec: Mapping[str, Any],
        r: int,
        alpha: int,
        dropout: float,
    ) -> Dict[str, Any]:
        lora_modules_by_role: Dict[str, List[str]] = {
            "prelude": [],
            "core": [],
            "coda": [],
            "other": [],
        }
        for name, module in model.named_modules():
            lname = str(name)
            if ".lora_" not in f".{lname}" and "lora_" not in lname:
                continue
            if not any(
                token in lname
                for token in ("lora_A", "lora_B", "lora_dropout", "lora_embedding", "lora_magnitude")
            ):
                continue
            idx = self._layer_index_from_module_name(lname)
            role = layout.classify_layer(idx) if idx is not None else None
            role_key = role or "other"
            lora_modules_by_role[role_key].append(lname)

        trainable_by_role: Dict[str, int] = {
            "prelude": 0,
            "core": 0,
            "coda": 0,
            "other": 0,
        }
        total_trainable = 0
        base_params_total = 0
        base_params_trainable = 0
        for name, param in model.named_parameters():
            idx = self._layer_index_from_module_name(name)
            role = layout.classify_layer(idx) if idx is not None else None
            role_key = role or "other"
            if "lora_" in str(name):
                count = int(param.numel())
                trainable_by_role[role_key] += count
                total_trainable += count
            else:
                base_params_total += int(param.numel())
                if bool(getattr(param, "requires_grad", False)):
                    base_params_trainable += int(param.numel())

        modified_prelude_core = (
            len(lora_modules_by_role["prelude"]) + len(lora_modules_by_role["core"])
        )
        prelude_core_trainable = (
            trainable_by_role["prelude"] + trainable_by_role["core"]
        )
        scope_ok = bool(
            modified_prelude_core == 0
            and prelude_core_trainable == 0
            and total_trainable > 0
            and base_params_trainable == 0
            and len(lora_modules_by_role["coda"]) > 0
        )
        return {
            "lora_attached": True,
            "merged": False,
            "r": int(r),
            "alpha": float(alpha),
            "dropout": float(dropout),
            "target_regex": str(target_spec["target_regex"]),
            "coda_layers": [int(x) for x in target_spec["coda_layers"]],
            "coda_projection_names": list(target_spec["projection_names"]),
            "coda_projection_targets": list(target_spec["target_full_paths"]),
            "coda_projection_module_count": int(target_spec["target_module_count"]),
            "lora_module_counts": {
                role: len(names) for role, names in lora_modules_by_role.items()
            },
            "prelude_lora_modules": list(lora_modules_by_role["prelude"]),
            "core_lora_modules": list(lora_modules_by_role["core"]),
            "coda_lora_modules_sample": list(lora_modules_by_role["coda"][:8]),
            "modified_params_prelude_core": 0 if modified_prelude_core == 0 else modified_prelude_core,
            "trainable_params_by_role": trainable_by_role,
            "prelude_trainable_params": int(trainable_by_role["prelude"]),
            "core_trainable_params": int(trainable_by_role["core"]),
            "coda_trainable_params": int(trainable_by_role["coda"]),
            "total_trainable_params": int(total_trainable),
            "base_params_total": int(base_params_total),
            "base_params_trainable": int(base_params_trainable),
            "base_params_frozen": bool(base_params_trainable == 0),
            "prelude_core_frozen_verified": bool(
                modified_prelude_core == 0 and prelude_core_trainable == 0
            ),
            "scope_ok": scope_ok,
        }

    def lora_scope_report(self) -> Dict[str, Any]:
        if not self.lora_attached or not self.lora_scope:
            return {"lora_attached": False}
        return dict(self.lora_scope)

    def enable_coda_only_training(self, enabled: bool = True) -> Dict[str, Any]:
        """Run frozen prelude/core x k under no_grad and detach before coda.

        This keeps autograd (and gradient checkpointing) on the coda-only LoRA
        graph instead of propagating through the 14 frozen prelude + 24*k
        core layer executions.
        """
        base, layout, _layers, _prefix = _get_layout_and_layers(self.model)
        inner = getattr(base, "model", None)
        if inner is None:
            return {
                "enabled": False,
                "reason": "model does not expose inner Dory2Model",
            }
        inner.coda_autograd_only = bool(enabled)
        return {
            "enabled": bool(enabled),
            "prelude_core_no_grad": bool(enabled),
            "coda_input_detach": bool(enabled),
            "coda_input_requires_grad": bool(enabled),
            "prelude_layer_count": len(list(layout.prelude_range)),
            "core_layer_count": len(list(layout.core_range)),
            "coda_layer_count": len(list(layout.coda_range)),
            "prelude_layers": [int(x) for x in layout.prelude_range],
            "core_layers": [int(x) for x in layout.core_range],
            "coda_layers": [int(x) for x in layout.coda_range],
            "inner_flag_verified": bool(
                getattr(inner, "coda_autograd_only", False) is bool(enabled)
            ),
        }

    # --------------------------------------------------------------- caches
    def get_cache(self, mode: Optional[str] = None, k: Optional[int] = None) -> Any:
        target_mode = self.mode if mode is None else str(mode).upper()
        target_k = self.effective_k() if k is None else int(k)
        return self.caches.get(target_mode, target_k)

    def reset_cache(self, mode: Optional[str] = None, k: Optional[int] = None) -> None:
        self.caches.clear(mode=mode, k=k)

    def fork_cache(
        self,
        from_mode: str = MODE_IDLE,
        to_mode: str = MODE_ACTIVE,
        *,
        k: Optional[int] = None,
        to_k: Optional[int] = None,
    ) -> Any:
        source_k = (
            int(k)
            if k is not None
            else (self.k_idle if str(from_mode).upper() == MODE_IDLE else self.k_active)
        )
        return self.caches.clone_between(
            str(from_mode).upper(), source_k, str(to_mode).upper(), to_k
        )

    def forward(
        self,
        *args: Any,
        mode: Optional[str] = None,
        k: Optional[int] = None,
        past_key_values: Any = None,
        use_cache: bool = True,
        fresh_cache: bool = False,
        **kwargs: Any,
    ) -> Any:
        if mode is not None and str(mode).upper() != self.mode:
            self.set_mode(mode)
        kw_num_loops = kwargs.pop("num_loops", None)
        if kw_num_loops is not None:
            if k is None:
                k = int(kw_num_loops)
            elif int(k) != int(kw_num_loops):
                raise ValueError(
                    f"conflicting k={k} and num_loops={kw_num_loops}"
                )
        if k is not None:
            self.set_loops(k, mode=self.mode)
        k_use = self.effective_k()
        if past_key_values is not None:
            cache_loops = getattr(past_key_values, "num_loops", None)
            if cache_loops is not None and int(cache_loops) != int(k_use):
                raise ValueError(
                    f"Dory2 cache num_loops={cache_loops} cannot be reused for k={k_use}"
                )
        if fresh_cache:
            past_key_values = None
            self.caches.clear(self.mode, k_use)
        if past_key_values is None and use_cache:
            # A new prefill always creates a fresh cache for this mode/k slot.
            self.caches.clear(self.mode, k_use)
        out = self.model(
            *args,
            past_key_values=past_key_values,
            use_cache=use_cache,
            num_loops=int(k_use),
            **kwargs,
        )
        if use_cache:
            new_cache = getattr(out, "past_key_values", None)
            if new_cache is not None:
                if getattr(new_cache, "num_loops", None) is None:
                    try:
                        new_cache.num_loops = int(k_use)
                    except Exception:
                        pass
                self.caches.set(self.mode, k_use, new_cache)
        return out

    __call__ = forward

    # ------------------------------------------------------- idle drift check
    def idle_bypass_check(
        self,
        input_ids: Any,
        reference_model: Any,
        *,
        k: Optional[int] = None,
        attention_mask: Any = None,
        position_ids: Any = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Verify ``IDLE`` (LoRA OFF) logits match the vanilla model exactly."""
        try:
            import torch
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("torch is required for idle bypass check") from exc
        if k is not None:
            self.set_loops(k, mode=MODE_IDLE)
        self.set_mode(MODE_IDLE)
        k_use = self.k_idle
        ref = unwrap_dory2_base_model(reference_model)
        ref_config = getattr(ref, "config", None)
        call_kwargs: Dict[str, Any] = {"use_cache": False, "logits_to_keep": 0}
        if attention_mask is not None:
            call_kwargs["attention_mask"] = attention_mask
        if position_ids is not None:
            call_kwargs["position_ids"] = position_ids
        call_kwargs.update(kwargs)
        with torch.no_grad():
            idle_out = self.forward(
                input_ids=input_ids,
                mode=MODE_IDLE,
                fresh_cache=True,
                use_cache=False,
                **{k2: v for k2, v in call_kwargs.items() if k2 not in ("use_cache",)},
            )
            ref_kwargs = dict(call_kwargs)
            ref_kwargs["num_loops"] = int(k_use)
            ref_out = ref(input_ids=input_ids, **ref_kwargs)
        idle_logits = idle_out.logits
        ref_logits = ref_out.logits
        if tuple(idle_logits.shape) != tuple(ref_logits.shape):
            raise RuntimeError(
                f"idle/reference logits shape mismatch: {tuple(idle_logits.shape)} vs {tuple(ref_logits.shape)}"
            )
        diff = (idle_logits.float() - ref_logits.float()).abs()
        max_diff = float(diff.max().item()) if diff.numel() else 0.0
        return {
            "max_logits_abs_diff": max_diff,
            "max_logits_abs_diff_exact": max_diff,
            "exact_zero": bool(max_diff == 0.0),
            "drift_pct": float(max_diff * 100.0),
            "max_logits_abs_diff_pct": float(max_diff * 100.0),
            "mode": MODE_IDLE,
            "k_idle": int(self.k_idle),
            "k_active": int(self.k_active),
            "effective_k": int(k_use),
            "reference_num_loops": int(k_use),
            "lora_attached": bool(self.lora_attached),
            "lora_scope_ok": bool(self.lora_scope.get("scope_ok", False))
            if self.lora_scope
            else False,
            "reference_model_config_type": getattr(ref_config, "model_type", None),
        }


# ---------------------------------------------------------------------------
# Chat-template + XGrammar integration helpers
# ---------------------------------------------------------------------------


def render_dory2_chat_prompt(
    tokenizer: Any, prompt: str, *, enable_thinking: bool = False
) -> str:
    """Render Dory2 ChatML with explicit ``enable_thinking`` switch."""
    try:
        from onb.chat import render_chat_prompt
    except Exception:
        render_chat_prompt = None  # type: ignore[assignment]
    if render_chat_prompt is not None:
        return render_chat_prompt(
            tokenizer,
            prompt,
            use_chat_template=True,
            enable_thinking=bool(enable_thinking),
        )
    template = str(getattr(tokenizer, "chat_template", "") or "")
    kwargs: Dict[str, Any] = {}
    if "enable_thinking" in template:
        kwargs["enable_thinking"] = bool(enable_thinking)
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": str(prompt)}],
        tokenize=False,
        add_generation_prompt=True,
        **kwargs,
    )


def render_dory2_chat_ids(
    tokenizer: Any, prompt: str, *, enable_thinking: bool = False
) -> List[int]:
    rendered = render_dory2_chat_prompt(
        tokenizer, prompt, enable_thinking=bool(enable_thinking)
    )
    enc = tokenizer(rendered, add_special_tokens=False)
    ids = enc.input_ids if hasattr(enc, "input_ids") else enc["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def dory2_chat_template_contract(
    tokenizer: Any, prompt: str = "Reply with exactly one word: True."
) -> Dict[str, Any]:
    """Check the Dory2 template switches on ``enable_thinking=False``."""
    template = str(getattr(tokenizer, "chat_template", "") or "")
    false_text = render_dory2_chat_prompt(
        tokenizer, prompt, enable_thinking=False
    )
    true_text = render_dory2_chat_prompt(
        tokenizer, prompt, enable_thinking=True
    )
    false_ids = render_dory2_chat_ids(tokenizer, prompt, enable_thinking=False)
    return {
        "has_chat_template": bool(template),
        "template_honors_enable_thinking": bool("enable_thinking" in template),
        "enable_thinking_false_rendered": false_text,
        "enable_thinking_true_rendered": true_text,
        "false_has_empty_closed_think_block": bool(
            "<think></think>" in false_text
        ),
        "false_ends_with_open_think": bool(
            false_text.rstrip().endswith("<think>")
        ),
        "false_equals_true": bool(false_text == true_text),
        "false_prompt_token_count": len(false_ids),
    }


def order_preserving_schema_text(schema: Mapping[str, Any]) -> str:
    """Serialize a schema with property insertion order preserved (no sort)."""
    return json.dumps(dict(schema), sort_keys=False, separators=(",", ":"))


def compile_dory2_xgrammar(
    schema: Mapping[str, Any], tokenizer: Any
) -> Dict[str, Any]:
    """Compile the order-preserving atom1/atom2 schema with XGrammar."""
    try:
        from onb.backends.constrained_json import _XGrammarMask
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("constrained JSON backend is unavailable") from exc
    mask = _XGrammarMask(schema, tokenizer)
    ok = bool(mask._ensure())
    return {
        "ok": ok,
        "mask": mask if ok else None,
        "schema_text_ordered": order_preserving_schema_text(schema),
        "compile_ms": float(getattr(mask, "_compile_ms", 0.0) or 0.0),
        "grammar_vocab_size": int(getattr(mask, "_grammar_vocab_size", 0) or 0),
    }


__all__ = [
    "DORY2_MODEL_ID",
    "DORY2_WEIGHT_LICENSE",
    "DORY2_REFERENCE_MODELING_LICENSE",
    "DORY2_CACHE_STRUCTURE",
    "ALLOWED_LOOP_COUNTS",
    "MODE_IDLE",
    "MODE_ACTIVE",
    "Dory2Layout",
    "Dory2ForkAdapter",
    "Dory2CacheManager",
    "inspect_dory2_config",
    "unwrap_dory2_base_model",
    "clone_dory2_cache",
    "caches_share_storage",
    "describe_dory2_cache",
    "render_dory2_chat_prompt",
    "render_dory2_chat_ids",
    "dory2_chat_template_contract",
    "order_preserving_schema_text",
    "compile_dory2_xgrammar",
]
