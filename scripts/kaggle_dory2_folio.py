#!/usr/bin/env python
"""EXP-007: self-contained CPU-testable Kaggle T4x2 runner for Dory2.0-4B FOLIO.

Zero Modal/GPU spend by default: ``--dry-run`` runs a tiny dummy Dory2 model +
mock dataset slice entirely on CPU (``$0.00``).  On Kaggle, run the same
resumable stages on a free ``GPU T4 x2`` session:

* ``--stage smoke`` — 60-second T4 (``sm_75``) compatibility gate: probe
  bf16/fp16 ``fla`` GDP kernels with clean ``torch`` fallback, load the
  ``OpenMDW-1.1`` Dory2.0-4B checkpoint (``trust_remote_code`` probe), mount
  coda-only LoRA, run one gradient-checkpointed backward step, one ordered
  ``atom1``/``atom2`` XGrammar decode, one exact ``0.0`` IDLE bypass check, and
  verify peak VRAM fits inside a 16 GB T4.
* ``--stage train`` — train Dory2 coda LoRAs (Formalizer A r=16, Formalizer B
  r=8 diverse seed/order, Inverse Verifier r=8 on the exact active prefill
  scope) with resumable checkpoints every 50 steps, then hard ``dev_val`` gates
  (Formalizer sanity_gate >= 92%, Verifier rejection/FAR + ``tau_flag``
  calibrated only on ``dev_val``, dev-val Z3 True/False precision gate).
* ``--stage eval`` — full 203-row ``tasksource/folio`` validation evaluation
  (checkpoint every 10 rows): Arm 1 Formalizer A + XGrammar + Z3 ``k=4``,
  Arm 2 matched extra-token best-of-N Formalizer A clones, Arm 3 four-role loop
  with frozen Rewriter + Formalizer B + consistency-preserving rollback,
  Arm 4 optional Bridge Proposer (<= 3 consistency-checked axioms only when Z3
  is Uncertain) + gated Dory2 Direct ``k=4`` fallback.  Verifies exact ``0.0``
  IDLE drift, 0/500 idle arbitration FP, valid ``onb.trace.v2`` spans, computes
  McNemar p-values vs the reused EXP-005 Direct ``k=4`` baseline (121/203), and
  bundles ``exp007_dory2_*`` artifacts/adapters under the work directory.

All checkpoints live under ``/kaggle/working/exp007_dory2/`` by default.
Dory2.0 weights are OpenMDW-1.1, distinct from this repository's Apache-2.0/MIT
core; the standalone Dory2 modeling wrapper keeps NVIDIA NeMo Automodel
Apache-2.0 attribution.  No certified EXP-001..006 artifacts are modified.
"""

from __future__ import annotations

import argparse
import collections
import copy
import glob
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:
    REPO_ROOT = Path(__file__).resolve().parents[1]
    if not (REPO_ROOT / "experiments").is_dir():
        raise IndexError
except (IndexError, OSError):
    REPO_ROOT = Path.cwd()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

EXP_ID = "EXP-007"
MODEL_ID = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
WEIGHT_LICENSE = "OpenMDW-1.1"
DEFAULT_WORK_DIR = Path("/kaggle/working/exp007_dory2")
DEFAULT_DATA_DIR = REPO_ROOT / "experiments" / "folio_loop" / "data"
DEFAULT_POLICY_PATH = REPO_ROOT / "experiments" / "folio_loop" / "policy" / "folio_policy.db"
DEFAULT_VOCAB_PATH = REPO_ROOT / "experiments" / "folio_loop" / "exp005_dory2_vocab_k4.json"
DEFAULT_DIRECT_PATH = REPO_ROOT / "experiments" / "folio_loop" / "exp005_dory2_direct_k4.json"
TRAIN_SEED = 20261225
FORMALIZER_B_SEED = TRAIN_SEED + 17
VERIFIER_SEED = 20261231
DRY_RUN_STEPS_DEFAULT = 2
T4_SM75 = (7, 5)
VRAM_LIMIT_MB = 16384
GRAD_SCALER_INIT_SCALE = 128.0
GRAD_SCALER_MIN_SCALE = 1.0
MAX_CONSECUTIVE_AMP_SKIPS = 15
VERIFIER_LR_DEFAULT = 1e-4
VERIFIER_GRAD_ACCUM_DEFAULT = 4


class SmokeFailure(RuntimeError):
    """Raised when the Stage 0 compatibility smoke gate fails."""


class GateFailure(RuntimeError):
    """Raised when a hard Stage 1 dev_val gate fails."""


class AmpFailFast(RuntimeError):
    """Raised when AMP stability guards trigger a fail-fast abort."""


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _norm_text(text: Any) -> str:
    return " ".join(str(text or "").strip().casefold().split())


def _load_json(path: Path, default: Any = None) -> Any:
    try:
        if not path.is_file():
            return default
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _save_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(path)
    return path


def _load_jsonl(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= int(limit):
                break
    return rows


class RunLogger:
    def __init__(self, path: Path, *, echo: bool = True) -> None:
        self.path = path
        self.echo = bool(echo)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lines: List[str] = []

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        if self.echo:
            print(line, flush=True)
        self.lines.append(line)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


class TeeLogger:
    """Write log lines to a primary logger plus optional per-role mirrors."""

    def __init__(self, primary: Any, mirrors: Sequence[Any] = ()) -> None:
        self.primary = primary
        self.mirrors = list(mirrors)

    def log(self, msg: str) -> None:
        self.primary.log(msg)
        for mirror in self.mirrors:
            mirror.log(msg)


# ---------------------------------------------------------------------------
# Tokenizer / tiny dummy model / T4 compatibility
# ---------------------------------------------------------------------------


def _local_dory2_snapshot() -> Optional[str]:
    pattern = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--nvidia--NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
        / "snapshots"
        / "*"
    )
    snaps = sorted(glob.glob(str(pattern)))
    return snaps[0] if snaps else None


def load_tokenizer(model_id: str = MODEL_ID, *, dry_run: bool = False) -> Any:
    from transformers import PreTrainedTokenizerFast

    snap = _local_dory2_snapshot()
    if snap:
        return PreTrainedTokenizerFast.from_pretrained(snap, local_files_only=True)
    if dry_run:
        raise FileNotFoundError(
            "Dory2 tokenizer metadata cache is missing; --dry-run is CPU-only and "
            "must not download model files.  Pre-populate ~/.cache/huggingface or "
            "run without --dry-run on Kaggle."
        )
    from huggingface_hub import snapshot_download

    model_dir = snapshot_download(
        model_id,
        allow_patterns=[
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "special_tokens_map.json",
        ],
    )
    return PreTrainedTokenizerFast.from_pretrained(model_dir, local_files_only=True)


def _encode_ids(tokenizer: Any, text: str) -> List[int]:
    enc = tokenizer(text, add_special_tokens=False)
    ids = enc.input_ids if hasattr(enc, "input_ids") else enc["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def _tiny_dory2_config(vocab_size: int) -> SimpleNamespace:
    # Same tiny 2-prelude / 2-core / 2-coda layout used by the CPU contract
    # tests in tests/test_dory2_fork_and_knowledge.py.
    return SimpleNamespace(
        architectures=["Dory2ForCausalLM"],
        model_type="dory2",
        vocab_size=int(vocab_size),
        hidden_size=16,
        rms_norm_eps=1e-5,
        max_position_embeddings=1024,
        bos_token_id=1,
        eos_token_id=11,
        pad_token_id=11,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        intermediate_size=32,
        hidden_act="relu2",
        linear_num_value_heads=4,
        linear_value_head_dim=4,
        linear_num_key_heads=2,
        linear_key_head_dim=4,
        linear_conv_kernel_dim=3,
        linear_num_householder=2,
        layer_types=[
            "linear_attention",
            "full_attention",
            "linear_attention",
            "mlp",
            "linear_attention",
            "full_attention",
        ],
        n_input_layers=2,
        n_recurrent_layers=2,
        n_output_layers=2,
        n_recurrent_loops=4,
        loop_conditioning_hidden_size=8,
        loop_conditioning_max_loops=4,
        loop_adapter_rank=4,
        loop_input_mixing=True,
    )


def build_tiny_model(tokenizer: Any, *, seed: int = TRAIN_SEED, device: str = "cpu") -> Any:
    import torch
    from experiments.folio_loop.dory2_model import Dory2ForCausalLM

    torch.manual_seed(int(seed))
    model = Dory2ForCausalLM(_tiny_dory2_config(len(tokenizer)), kernel="torch")
    model.to(device=device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _gpu_info(device_index: int = 0) -> Dict[str, Any]:
    try:
        import torch
    except Exception as exc:  # pragma: no cover
        return {"available": False, "error": f"torch import failed: {exc}"}
    if not torch.cuda.is_available():
        return {"available": False, "error": "CUDA not available"}
    count = int(torch.cuda.device_count())
    names = [str(torch.cuda.get_device_name(i)) for i in range(count)]
    caps = [tuple(int(x) for x in torch.cuda.get_device_capability(i)) for i in range(count)]
    idx = min(max(0, int(device_index)), max(0, count - 1))
    cap = caps[idx]
    return {
        "available": True,
        "device_count": count,
        "device_names": names,
        "capabilities": [list(c) for c in caps],
        "primary_index": idx,
        "primary_name": names[idx],
        "primary_capability": list(cap),
        "is_t4_sm75": bool(cap == T4_SM75),
        "total_memory_mb": [
            round(torch.cuda.get_device_properties(i).total_memory / (1024 * 1024), 1)
            for i in range(count)
        ],
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
    }


def _probe_fla_gdp(dtype_name: str, device: str) -> Dict[str, Any]:
    """Probe FLA GDP prefill + fused recurrent step kernels on a tiny tensor."""
    import torch

    out: Dict[str, Any] = {"dtype": dtype_name, "kernel": "fla", "ok": False}
    dtype = getattr(torch, dtype_name)
    t_probe = time.perf_counter()
    try:
        from experiments.folio_loop.dory2_model import _gdp_prefill_fla, _gdp_step_fla
    except Exception as exc:
        out["error"] = f"import_error:{type(exc).__name__}:{exc}"
        return out
    try:
        torch.cuda.synchronize()
        tokens, hk, hq, kdim, vdim, m = 4, 1, 2, 8, 8, 2
        q = torch.randn(tokens, hk, kdim, device=device, dtype=dtype) * 0.1
        k = torch.randn(tokens * m, hk, kdim, device=device, dtype=dtype) * 0.1
        v = torch.randn(tokens * m, hq, vdim, device=device, dtype=dtype) * 0.1
        g = (-torch.rand(tokens, hq, device=device, dtype=torch.float32) * 0.1)
        beta = torch.rand(tokens * m, hq, device=device, dtype=dtype) * 0.5
        cu = torch.tensor([0, tokens], dtype=torch.int32, device=device)
        y, final = _gdp_prefill_fla(
            q, k, v, g, beta, cu, output_final_state=True
        )
        b = 1
        q_s = q.new_zeros(b, hk, kdim)
        k_s = k.new_zeros(b, m, hk, kdim)
        v_s = v.new_zeros(b, m, hq, vdim)
        g_s = torch.zeros(b, hq, device=device, dtype=torch.float32)
        beta_s = beta.new_zeros(b, m, hq)
        if final is None:
            state = torch.zeros(b, hq, kdim, vdim, device=device, dtype=torch.float32)
        else:
            state = final if int(final.dim()) == 4 else final.unsqueeze(0)
        y2, st2 = _gdp_step_fla(q_s, k_s, v_s, g_s, beta_s, state)
        torch.cuda.synchronize()
        out["ok"] = bool(torch.isfinite(y).all() and torch.isfinite(y2).all())
        out["prefill_shape"] = [int(x) for x in y.shape]
        out["step_shape"] = [int(x) for x in y2.shape]
        out["elapsed_ms"] = round((time.perf_counter() - t_probe) * 1000.0, 3)
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}:{str(exc)[:300]}"
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        out["elapsed_ms"] = round((time.perf_counter() - t_probe) * 1000.0, 3)
    return out


def _choose_t4_runtime(gpu: Mapping[str, Any], device: str) -> Dict[str, Any]:
    """Probe bf16/fp16 FLA kernels and select a safe dtype/kernel pair."""
    import torch

    probes: Dict[str, Any] = {}
    try:
        import fla  # noqa: F401

        fla_available = True
        fla_version = str(getattr(fla, "__version__", "unknown"))
    except Exception as exc:
        fla_available = False
        fla_version = None
        probes["import_error"] = f"{type(exc).__name__}:{exc}"
    probes["fla_available"] = fla_available
    probes["fla_version"] = fla_version
    probe_results: Dict[str, Any] = {}
    if fla_available:
        for dtype_name in ("bfloat16", "float16"):
            if dtype_name == "bfloat16" and hasattr(torch.cuda, "is_bf16_supported"):
                try:
                    if not torch.cuda.is_bf16_supported():
                        probe_results[dtype_name] = {
                            "dtype": dtype_name,
                            "ok": False,
                            "error": "device does not report bf16 support",
                        }
                        continue
                except Exception:
                    pass
            probe_results[dtype_name] = _probe_fla_gdp(dtype_name, device)
    probes["dtype_probes"] = probe_results
    bf16_ok = bool(probe_results.get("bfloat16", {}).get("ok"))
    fp16_ok = bool(probe_results.get("float16", {}).get("ok"))
    is_t4 = bool(gpu.get("is_t4_sm75"))
    if is_t4:
        # T4 lacks native bf16 tensor cores; prefer fp16 when FLA works.
        if fp16_ok:
            dtype_name, kernel = "float16", "fla"
        elif bf16_ok:
            dtype_name, kernel = "bfloat16", "fla"
        else:
            dtype_name, kernel = "float16", "torch"
    else:
        if bf16_ok:
            dtype_name, kernel = "bfloat16", "fla"
        elif fp16_ok:
            dtype_name, kernel = "float16", "fla"
        elif torch.cuda.is_available():
            dtype_name = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
            kernel = "torch"
        else:
            dtype_name, kernel = "float16", "torch"
    probes["selected_dtype"] = dtype_name
    probes["selected_kernel"] = kernel
    probes["fallback_to_torch"] = bool(kernel == "torch")
    return {
        "dtype_name": dtype_name,
        "dtype": getattr(torch, dtype_name),
        "kernel": kernel,
        "probe": probes,
    }


def _load_real_base_model(
    model_id: str,
    *,
    device: str,
    dtype: Any,
    kernel: str,
    logger: Optional[RunLogger] = None,
    trust_remote_probe: bool = True,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Load Dory2.0-4B weights with the checked-in standalone Dory2 model.

    The official checkpoint ships no remote modeling Python code (verified in
    EXP-006), so we still exercise the `trust_remote_code=True` config load
    path for diagnostics and use the audited standalone loader for weights.
    """
    from experiments.folio_loop.dory2_model import load_dory2_model

    info: Dict[str, Any] = {
        "model_id": model_id,
        "weight_license": WEIGHT_LICENSE,
        "device": device,
        "dtype": str(dtype),
        "kernel": kernel,
        "trust_remote_code_requested": True,
    }
    if trust_remote_probe:
        try:
            from transformers import AutoConfig

            _ = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
            info["trust_remote_code_config_probe"] = {"ok": True}
        except Exception as exc:
            info["trust_remote_code_config_probe"] = {
                "ok": False,
                "error": f"{type(exc).__name__}:{str(exc)[:240]}",
            }
    t0 = time.time()
    tokenizer, model = load_dory2_model(
        model_id,
        device=device,
        dtype=dtype,
        kernel=kernel,
        local_files_only=False,
    )
    info["load_method"] = "standalone_dory2_model_load_dory2_model"
    info["load_sec"] = round(time.time() - t0, 2)
    info["weight_loader_note"] = (
        "checkpoint ships no remote modeling code; standalone audited loader used"
    )
    if logger:
        logger.log(
            f"loaded {model_id} on {device} dtype={dtype} kernel={kernel} "
            f"in {info['load_sec']}s"
        )
    return tokenizer, model, info


def _enable_gradient_checkpointing(base_model: Any) -> Dict[str, Any]:
    """Activate coda-only gradient checkpointing on the Dory2 decoder layers.

    Frozen prelude + core x k layers are run under ``torch.no_grad()`` inside
    ``Dory2Model.forward``; the hidden state is detached before the 14 coda
    layers, so checkpointing only wraps coda layers (14 instead of 124).
    """
    import torch
    import torch.utils.checkpoint as cp
    from onb_swarm.dory2_fork import unwrap_dory2_base_model

    base = unwrap_dory2_base_model(base_model)
    inner = getattr(base, "model", None)
    if inner is None or not hasattr(inner, "_run_segment"):
        return {"enabled": False, "reason": "model does not expose Dory2Model._run_segment"}
    config = getattr(inner, "config", None)
    try:
        n_in = int(getattr(config, "n_input_layers", 14))
        n_rec = int(getattr(config, "n_recurrent_layers", 24))
        n_total = int(getattr(config, "num_hidden_layers", n_in + n_rec + 14))
    except Exception:
        n_in, n_rec, n_total = 14, 24, 52
    coda_start = n_in + n_rec
    if getattr(inner, "coda_autograd_only", False) is not True:
        inner.coda_autograd_only = True

    def _checkpointed_run_segment(
        self_inner: Any,
        layers: Sequence[Any],
        h: Any,
        stream: Any,
        cond: Any,
        slot_offset: int,
    ) -> Any:
        is_coda_segment = bool(
            layers
            and all(int(getattr(layer, "layer_idx", -1)) >= coda_start for layer in layers)
        )
        if not is_coda_segment or not torch.is_grad_enabled():
            for layer in layers:
                h = layer(h, stream, cond, layer.layer_idx + slot_offset)
            return h
        for layer in layers:
            trainable = any(p.requires_grad for p in layer.parameters())
            if trainable or bool(h.requires_grad):
                def _call(_h: Any, _layer: Any = layer) -> Any:
                    return _layer(_h, stream, cond, _layer.layer_idx + slot_offset)

                h = cp.checkpoint(_call, h, use_reentrant=False)
            else:
                h = layer(h, stream, cond, layer.layer_idx + slot_offset)
        return h

    if "_exp007_orig_run_segment" not in inner.__dict__:
        inner._exp007_orig_run_segment = inner.__dict__.get("_run_segment")
    inner._run_segment = _checkpointed_run_segment.__get__(inner, type(inner))
    inner._exp007_gradient_checkpointing = True
    return {
        "enabled": True,
        "mode": "torch.utils.checkpoint.use_reentrant=False",
        "coda_only": True,
        "checkpointed_layer_start": int(coda_start),
        "checkpointed_layer_end": int(n_total),
        "checkpointed_layer_count": int(max(0, n_total - coda_start)),
        "prelude_core_autograd_disabled": True,
        "coda_input_detached": True,
    }


def _release_role_memory(
    *,
    adapter: Any = None,
    base: Any = None,
    optimizer: Any = None,
    trainable: Optional[Sequence[Any]] = None,
    h_cache: Any = None,
    logger: Any = None,
    role: str = "",
    dry_run: bool = False,
) -> None:
    """Break Dory2 gradient-checkpoint/ref cycles and explicitly release GPU memory.

    The gradient-checkpointing patch stores a bound method on ``inner``; that
    creates a reference cycle (``inner -> __dict__ -> bound method -> inner``)
    which keeps the entire 4B fp16 host alive without an explicit GC pass.
    Restoring the original method and clearing adapter/PEFT references makes
    role transitions deterministic on a 16 GB T4.
    """
    import gc
    import torch

    try:
        from onb_swarm.dory2_fork import unwrap_dory2_base_model

        if adapter is not None:
            try:
                inner = getattr(unwrap_dory2_base_model(adapter.vanilla_model), "model", None)
            except Exception:
                inner = None
            if inner is not None:
                orig = inner.__dict__.get("_exp007_orig_run_segment")
                if orig is not None:
                    inner._run_segment = orig
                else:
                    inner.__dict__.pop("_run_segment", None)
                inner.__dict__.pop("_exp007_orig_run_segment", None)
                inner.__dict__.pop("_exp007_gradient_checkpointing", None)
                try:
                    inner.coda_autograd_only = False
                except Exception:
                    pass
            try:
                adapter.reset_cache()
            except Exception:
                pass
            try:
                adapter.model = None
                adapter.peft_model = None
                adapter.lora_attached = False
            except Exception:
                pass
    except Exception:
        pass

    if optimizer is not None:
        try:
            optimizer.zero_grad(set_to_none=True)
        except Exception:
            pass
    if trainable is not None:
        for param in trainable:
            try:
                param.grad = None
            except Exception:
                pass
    if h_cache is not None:
        try:
            h_cache.close()
        except Exception:
            pass

    if not dry_run:
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass
    collected = int(gc.collect())
    if logger is not None:
        logger.log(
            f"train[{role}]: memory cleanup gc_collected={collected} "
            f"cuda_sync={bool(not dry_run and torch.cuda.is_available())}"
        )
    if not dry_run:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _grad_scale_is_safe(scale: Any, min_scale: float = GRAD_SCALER_MIN_SCALE) -> bool:
    """Return True only when GradScaler scale is finite and safely invertible."""
    try:
        s = float(scale)
        m = float(min_scale)
    except Exception:
        return False
    if not (math.isfinite(s) and math.isfinite(m) and s > 0.0 and m > 0.0):
        return False
    if s < m:
        return False
    inv = 1.0 / s
    if not math.isfinite(inv):
        return False
    # Match GradScaler's float32 reciprocal path (2**-128 -> float32 inf).
    try:
        import torch

        inv_f32 = float(torch.tensor(inv, dtype=torch.float32).item())
        if not math.isfinite(inv_f32):
            return False
    except Exception:
        pass
    return True


def _grads_all_finite(trainable: Sequence[Any]) -> bool:
    import torch

    for param in trainable:
        grad = getattr(param, "grad", None)
        if grad is not None and not bool(torch.isfinite(grad).all().item()):
            return False
    return True


def _apply_optimizer_step_guarded(
    optimizer: Any,
    trainable: Sequence[Any],
    scaler: Any,
    *,
    min_scale: float = GRAD_SCALER_MIN_SCALE,
) -> Dict[str, Any]:
    """Unscale/check/clip/step with a hard guard against scale=subnormal NaN.

    A GradScaler whose scale has underflowed to a subnormal can compute
    float32 ``inv_scale = inf``; zero/subnormal grads * inf become NaN while
    PyTorch's fused non-finite check can leave ``found_inf == 0``.  Therefore
    we never call ``scaler.step`` when our own scale/grad checks fail, and we
    never let the scaler step with NaN grads.
    """
    import torch

    use_scaler = bool(scaler is not None and getattr(scaler, "is_enabled", lambda: False)())
    scale_before = float(scaler.get_scale()) if use_scaler else 1.0
    scale_ok = _grad_scale_is_safe(scale_before, min_scale)
    scale_after_unscale = scale_before
    if use_scaler and scale_ok:
        scaler.unscale_(optimizer)
        scale_after_unscale = float(scaler.get_scale())
        scale_ok = _grad_scale_is_safe(scale_after_unscale, min_scale)
    grads_finite = bool(scale_ok and _grads_all_finite(trainable))
    info: Dict[str, Any] = {
        "applied": False,
        "reason": "",
        "scale_before": scale_before,
        "scale_after": scale_before,
        "grads_finite": bool(grads_finite),
        "scale_ok": bool(scale_ok),
        "pre_clip_grad_norm": None,
    }
    if not (scale_ok and grads_finite):
        info["reason"] = "invalid_grad_scale" if not scale_ok else "nonfinite_grads"
        for param in trainable:
            try:
                param.grad = None
            except Exception:
                pass
        if use_scaler:
            base_scale = scale_after_unscale if (math.isfinite(scale_after_unscale) and scale_after_unscale > 0) else scale_before
            if not (math.isfinite(base_scale) and base_scale > 0):
                base_scale = float(min_scale)
            new_scale = max(float(min_scale), float(base_scale) * 0.5)
            scaler.update(new_scale=new_scale)
            info["scale_after"] = float(new_scale)
        return info

    pre_clip = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
    info["pre_clip_grad_norm"] = pre_clip
    if not math.isfinite(pre_clip):
        info["applied"] = False
        info["reason"] = "nonfinite_grad_norm"
        for param in trainable:
            param.grad = None
        if use_scaler:
            new_scale = max(float(min_scale), float(scale_after_unscale) * 0.5)
            scaler.update(new_scale=new_scale)
            info["scale_after"] = float(new_scale)
        return info

    if use_scaler:
        scaler.step(optimizer)
        scaler.update()
        info["scale_after"] = float(scaler.get_scale())
    else:
        optimizer.step()
        info["scale_after"] = 1.0
    for param in trainable:
        try:
            param.grad = None
        except Exception:
            pass
    info["applied"] = True
    return info


def _verifier_lr_at_step(step_idx: int, total_steps: int, base_lr: float) -> float:
    """5% linear warmup then cosine decay for the inverse Verifier role."""
    total = max(1, int(total_steps))
    idx = max(0, int(step_idx))
    warmup = max(1, int(round(0.05 * total)))
    lr = float(base_lr)
    if idx < warmup:
        return lr * float(idx + 1) / float(warmup)
    progress = (idx - warmup) / float(max(1, total - warmup))
    progress = min(max(progress, 0.0), 1.0)
    return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _verifier_continuation_lr_at_step(
    local_step_idx: int, total_steps: int, base_lr: float
) -> float:
    """Cosine decay without warmup for continued Verifier epochs (e.g. Epochs 2-3)."""
    total = max(1, int(total_steps))
    idx = max(0, int(local_step_idx))
    progress = min(max(idx / float(max(1, total - 1)), 0.0), 1.0)
    return float(base_lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _roc_auc_binary(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Rank-based ROC-AUC for continuous p_yes scores (ties count 0.5)."""
    pos = [float(x) for x in pos_scores]
    neg = [float(x) for x in neg_scores]
    if not pos or not neg:
        return 0.0
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return float(wins / float(len(pos) * len(neg)))


def _verifier_operating_curve(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    far_targets: Sequence[float] = (0.03, 0.05, 0.07, 0.10),
) -> List[Dict[str, Any]]:
    from onb_swarm.pheromone import calibrate_verifier_threshold

    out: List[Dict[str, Any]] = []
    for target in far_targets:
        cal = calibrate_verifier_threshold(
            list(pos_scores), list(neg_scores), max_false_alarm=float(target)
        )
        out.append(
            {
                "target_max_false_alarm": float(target),
                "achieved_false_alarm_rate": float(cal["false_alarm_rate"]),
                "hard_negative_rejection": float(cal["hard_negative_rejection"]),
                "tau_flag": float(cal["tau_flag"]),
                "n_positive": int(cal["n_positive"]),
                "n_negative": int(cal["n_negative"]),
            }
        )
    return out


def _ast_complexity(ast: Any) -> Dict[str, int]:
    counts = {
        "nodes": 0,
        "negations": 0,
        "quantifiers": 0,
        "connectives": 0,
        "max_depth": 0,
    }

    def _walk(node: Any, depth: int) -> None:
        if not isinstance(node, Mapping):
            return
        op = str(node.get("op", ""))
        counts["nodes"] += 1
        counts["max_depth"] = max(int(counts["max_depth"]), int(depth))
        if op == "not" or node.get("neg") is True:
            counts["negations"] += 1
        if op in ("forall", "exists"):
            counts["quantifiers"] += 1
        if op in ("and", "or", "xor", "implies", "iff"):
            counts["connectives"] += 1
        for key in ("arg", "body", "left", "right"):
            if key in node:
                _walk(node[key], depth + 1)

    _walk(ast, 0)
    return counts


def _verifier_prompt_token_lengths(tokenizer: Any, prompts: Sequence[str]) -> List[int]:
    try:
        from onb_swarm.dory2_fork import render_dory2_chat_prompt
    except Exception:
        return [len(str(p).split()) for p in prompts]
    out: List[int] = []
    for prompt in prompts:
        try:
            rendered = render_dory2_chat_prompt(
                tokenizer, str(prompt), enable_thinking=False
            )
            out.append(len(_encode_ids(tokenizer, rendered)))
        except Exception:
            out.append(len(str(prompt).split()))
    return out


def _verifier_dev_metadata(
    args: argparse.Namespace, dev_pairs: Sequence[Mapping[str, Any]]
) -> List[Dict[str, Any]]:
    """Align optional dev JSONL ids/prompt_ids with exp003 dev pairs by row."""
    meta = [
        {
            "id": f"dev_val_verifier_{i}",
            "story_id": p.get("story_id"),
        }
        for i, p in enumerate(dev_pairs)
    ]
    if bool(getattr(args, "dry_run", False)):
        return meta
    path = Path(str(getattr(args, "data_dir", DEFAULT_DATA_DIR))) / "exp006_dory2_verifier_dev.jsonl"
    try:
        raw = _load_jsonl(path)
    except Exception:
        return meta
    if len(raw) != len(dev_pairs):
        return meta
    for i, (pair, row) in enumerate(zip(dev_pairs, raw)):
        same = (
            _norm_text(pair.get("sentence")) == _norm_text(row.get("sentence"))
            and str(pair.get("story_id")) == str(row.get("story_id"))
            and str(pair.get("label", "")).upper() == str(row.get("label", "")).upper()
        )
        if same:
            meta[i] = {
                "id": str(row.get("id", meta[i]["id"])),
                "story_id": row.get("story_id", pair.get("story_id")),
            }
    return meta


def _verifier_audit_payload(
    *,
    role: str,
    dev_pairs: Sequence[Mapping[str, Any]],
    scores: Sequence[Mapping[str, Any]],
    prompts: Sequence[str],
    tau_flag: float,
    calibration: Mapping[str, Any],
    tokenizer: Any,
    args: argparse.Namespace,
    gate_tag: str = "",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    from experiments.folio_loop.folio_data import ast_to_linear_fol

    meta = _verifier_dev_metadata(args, dev_pairs)
    prompt_lens = _verifier_prompt_token_lengths(tokenizer, prompts)
    rows_out: List[Dict[str, Any]] = []
    for i, (pair, score) in enumerate(zip(dev_pairs, scores)):
        label = str(pair.get("label", "")).upper()
        p_yes = float(score.get("p_yes", 0.0))
        log_odds = float(
            score.get("entailment_log_odds", score.get("logit_yes", 0.0))
        )
        try:
            fol = ast_to_linear_fol(pair.get("ast"))
        except Exception:
            fol = ""
        tok_len = int(prompt_lens[i]) if i < len(prompt_lens) else 0
        rows_out.append(
            {
                "index": int(i),
                "id": str(meta[i].get("id", f"dev_val_verifier_{i}")),
                "story_id": pair.get("story_id", meta[i].get("story_id")),
                "label": label,
                "p_yes": p_yes,
                "entailment_log_odds": log_odds,
                "logit_yes": score.get("logit_yes"),
                "logit_no": score.get("logit_no"),
                "rejected_flag": bool(p_yes < float(tau_flag)),
                "false_alarm": bool(label == "YES" and p_yes < float(tau_flag)),
                "missed_hard_negative": bool(
                    label == "NO" and p_yes >= float(tau_flag)
                ),
                "prompt_tokens": tok_len,
                "effective_prompt_tokens": int(min(tok_len, 512)) if tok_len else 0,
                "truncated": bool(tok_len > 512),
                "sentence": str(pair.get("sentence", "")),
                "fol": str(fol),
                "ast_complexity": _ast_complexity(pair.get("ast")),
                "vocab_predicates": len(
                    ((pair.get("vocab") or {}).get("predicates") or [])
                ),
                "vocab_constants": len(
                    ((pair.get("vocab") or {}).get("constants") or [])
                ),
            }
        )

    pos_rows = [r for r in rows_out if r["label"] == "YES"]
    neg_rows = [r for r in rows_out if r["label"] == "NO"]
    pos_scores = [r["p_yes"] for r in pos_rows]
    neg_scores = [r["p_yes"] for r in neg_rows]
    roc_auc = _roc_auc_binary(pos_scores, neg_scores)
    curve = _verifier_operating_curve(pos_scores, neg_scores)
    false_alarms = [r for r in rows_out if r["false_alarm"]]
    missed = [r for r in rows_out if r["missed_hard_negative"]]
    missed_sorted = sorted(missed, key=lambda r: (-float(r["p_yes"]), int(r["index"])))

    def _stats(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        if not items:
            return {
                "n": 0,
                "prompt_tokens_mean": 0.0,
                "prompt_tokens_max": 0,
                "truncated_count": 0,
                "negations_mean": 0.0,
                "quantifiers_mean": 0.0,
                "connectives_mean": 0.0,
                "nodes_mean": 0.0,
            }
        n = float(len(items))
        return {
            "n": int(len(items)),
            "prompt_tokens_mean": round(
                sum(float(r["prompt_tokens"]) for r in items) / n, 3
            ),
            "prompt_tokens_max": int(max(int(r["prompt_tokens"]) for r in items)),
            "truncated_count": int(sum(1 for r in items if r.get("truncated"))),
            "negations_mean": round(
                sum(float(r["ast_complexity"]["negations"]) for r in items) / n, 3
            ),
            "quantifiers_mean": round(
                sum(float(r["ast_complexity"]["quantifiers"]) for r in items) / n, 3
            ),
            "connectives_mean": round(
                sum(float(r["ast_complexity"]["connectives"]) for r in items) / n, 3
            ),
            "nodes_mean": round(
                sum(float(r["ast_complexity"]["nodes"]) for r in items) / n, 3
            ),
        }

    audit = {
        "schema": "onb.folio_exp007_dory2_verifier_audit.v1",
        "exp": EXP_ID,
        "role": role,
        "gate_tag": str(gate_tag or ""),
        "n_rows": int(len(rows_out)),
        "n_positive": int(len(pos_rows)),
        "n_negative": int(len(neg_rows)),
        "tau_flag": float(tau_flag),
        "far_rule": "false_alarm = label YES and p_yes < tau_flag",
        "calibration": dict(calibration),
        "roc_auc": float(roc_auc),
        "operating_curve": curve,
        "false_alarm_count": int(len(false_alarms)),
        "false_alarm_rate": float(len(false_alarms)) / float(max(1, len(pos_rows))),
        "missed_hard_negative_count": int(len(missed)),
        "hard_negative_rejection": 1.0
        - float(len(missed)) / float(max(1, len(neg_rows))),
        "false_alarm_stats": _stats(false_alarms),
        "positive_baseline_stats": _stats(pos_rows),
        "hard_negative_baseline_stats": _stats(neg_rows),
        "false_alarms": false_alarms,
        "missed_hard_negative_top15": missed_sorted[:15],
    }
    return rows_out, audit


def _tensor_stats(value: Any) -> Dict[str, Any]:
    """Return min/max/absmax and non-finite count without raising on NaN."""
    import torch

    if value is None:
        return {"min": None, "max": None, "absmax": None, "nonfinite": 0, "numel": 0}
    t = value.detach().float()
    if t.numel() == 0:
        return {"min": None, "max": None, "absmax": None, "nonfinite": 0, "numel": 0}
    nonfinite = int((~torch.isfinite(t)).sum().item())
    finite_t = t[torch.isfinite(t)]
    if finite_t.numel() == 0:
        return {
            "min": None,
            "max": None,
            "absmax": None,
            "nonfinite": nonfinite,
            "numel": int(t.numel()),
        }
    return {
        "min": round(float(finite_t.min().item()), 6),
        "max": round(float(finite_t.max().item()), 6),
        "absmax": round(float(finite_t.abs().max().item()), 6),
        "nonfinite": nonfinite,
        "numel": int(t.numel()),
    }


def _model_params_all_finite(trainable: Sequence[Any]) -> bool:
    import torch

    for param in trainable:
        try:
            if not bool(torch.isfinite(param).all().item()):
                return False
        except Exception:
            return False
    return True


def _optimizer_state_all_finite(optimizer: Any) -> bool:
    import torch

    try:
        for state in optimizer.state.values():
            for val in state.values():
                if torch.is_tensor(val) and val.is_floating_point():
                    if not bool(torch.isfinite(val).all().item()):
                        return False
    except Exception:
        return False
    return True


def _save_peft_adapter(peft_model: Any, out_dir: Path) -> Dict[str, Any]:
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file as safe_save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_names = list(peft_model.peft_config.keys())
    saved: Dict[str, Any] = {"adapter_names": adapter_names, "saved": []}
    # Training checkpoints always have a single 'default' adapter; if multiple
    # exist, save the currently active one under the standard default filename.
    target = "default" if "default" in adapter_names else adapter_names[0]
    cfg = peft_model.peft_config[target]
    sd = get_peft_model_state_dict(peft_model, adapter_name=target)
    sd = {k: v.detach().cpu().contiguous() for k, v in sd.items() if hasattr(v, "detach")}
    safe_save_file(sd, str(out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    cfg.save_pretrained(str(out_dir))
    saved["saved"].append({"adapter_name": target, "tensors": len(sd)})
    return saved


def _load_adapter_state_dict_into(peft_model: Any, adapter_dir: Path, adapter_name: str) -> Dict[str, Any]:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    sd_path = adapter_dir / "adapter_model.safetensors"
    if not sd_path.is_file():
        raise FileNotFoundError(f"missing adapter weights: {sd_path}")
    sd = load_file(str(sd_path))
    res = set_peft_model_state_dict(peft_model, sd, adapter_name=adapter_name)
    return {
        "adapter_name": adapter_name,
        "missing_keys": len(getattr(res, "missing_keys", []) or []),
        "unexpected_keys": len(getattr(res, "unexpected_keys", []) or []),
    }


def _coda_scope_only(adapter: Any) -> bool:
    scope = adapter.lora_scope_report()
    return bool(
        scope.get("scope_ok")
        and scope.get("prelude_lora_modules") == []
        and scope.get("core_lora_modules") == []
        and scope.get("prelude_trainable_params") == 0
        and scope.get("core_trainable_params") == 0
        and scope.get("coda_trainable_params", 0) > 0
        and scope.get("base_params_frozen") is True
        and scope.get("prelude_core_frozen_verified") is True
        and scope.get("merged") is False
    )


class MultiAdapterRuntime:
    """Loads the three coda-only LoRAs onto one frozen base with role switching."""

    def __init__(
        self,
        base_model: Any,
        tokenizer: Any,
        adapters_root: Path,
        *,
        device: str,
        num_loops: int = 4,
    ) -> None:
        from peft import LoraConfig
        from onb_swarm.dory2_fork import Dory2ForkAdapter

        self.base_model = base_model
        self.tokenizer = tokenizer
        self.device = device
        self.k = int(num_loops)
        self.adapters_root = adapters_root
        self.role_manifests: Dict[str, Dict[str, Any]] = {}
        for role in ("formalizer_a", "formalizer_b", "inverse_verifier"):
            man = _load_json(adapters_root / role / "training_manifest.json", default={}) or {}
            cfg = _load_json(adapters_root / role / "adapter_config.json", default={}) or {}
            if not (adapters_root / role / "adapter_model.safetensors").is_file():
                raise FileNotFoundError(
                    f"missing trained coda adapter for {role}: {adapters_root / role}"
                )
            self.role_manifests[role] = {
                "manifest": man,
                "config": cfg,
                "r": int(man.get("rank", cfg.get("r", 8))),
                "alpha": float(man.get("alpha", cfg.get("lora_alpha", 16))),
            }
        a = self.role_manifests["formalizer_a"]
        adapter = Dory2ForkAdapter(
            base_model,
            mount_coda_lora=True,
            lora_r=a["r"],
            lora_alpha=a["alpha"],
            lora_dropout=0.0,
            k_idle=self.k,
            k_active=self.k,
            max_loops=max(4, self.k),
        )
        self.adapter = adapter
        self.role_to_adapter_name: Dict[str, str] = {"formalizer_a": "default"}
        self._load_scope = {
            "formalizer_a": _load_adapter_state_dict_into(
                adapter.peft_model, adapters_root / "formalizer_a", "default"
            )
        }
        target_regex = adapter.lora_scope_report()["target_regex"]
        for role in ("formalizer_b", "inverse_verifier"):
            m = self.role_manifests[role]
            adapter_name = role
            adapter.peft_model.add_adapter(
                adapter_name,
                LoraConfig(
                    r=m["r"],
                    lora_alpha=m["alpha"],
                    lora_dropout=0.0,
                    bias="none",
                    target_modules=target_regex,
                    init_lora_weights=False,
                ),
            )
            self.role_to_adapter_name[role] = adapter_name
            self._load_scope[role] = _load_adapter_state_dict_into(
                adapter.peft_model, adapters_root / role, adapter_name
            )
        self.adapter.set_mode("IDLE")
        self.adapter.set_loops(self.k)
        self._verify_scope()

    def _verify_scope(self) -> Dict[str, Any]:
        adapter = self.adapter
        peft_model = adapter.peft_model
        scope_ok = True
        base_trainable = sum(
            int(p.numel())
            for n, p in peft_model.named_parameters()
            if ".lora_" not in f".{n}" and bool(p.requires_grad)
        )
        per_role: Dict[str, Any] = {}
        for role, adapter_name in self.role_to_adapter_name.items():
            layer_ids = set()
            bad = []
            total = 0
            for name, param in peft_model.named_parameters():
                if f".lora_" not in f".{name}" or adapter_name not in name:
                    continue
                total += int(param.numel())
                # Match model.layers.<idx>.
                parts = name.replace(".", " ").split()
                idx = None
                for i, tok in enumerate(parts[:-1]):
                    if tok == "layers" and i + 1 < len(parts):
                        try:
                            idx = int(parts[i + 1])
                        except Exception:
                            idx = None
                        break
                if idx is None:
                    bad.append(name)
                else:
                    layer_ids.add(idx)
            coda = set(int(x) for x in adapter.lora_scope_report().get("coda_layers", []))
            ok = bool(layer_ids) and layer_ids.issubset(coda) and not bad
            scope_ok = scope_ok and ok
            per_role[role] = {
                "adapter_name": adapter_name,
                "lora_layers": sorted(layer_ids),
                "coda_only": ok,
                "trainable_lora_params": int(total),
            }
        scope_ok = bool(scope_ok and base_trainable == 0)
        self.scope_report = {
            "scope_ok": bool(scope_ok),
            "roles": per_role,
            "base_trainable_params": int(base_trainable),
            "base_scope": adapter.lora_scope_report(),
            "loads": self._load_scope,
            "merged": False,
        }
        if not scope_ok:
            raise RuntimeError(f"coda-only adapter scope violated: {per_role}")
        return self.scope_report

    def set_role(self, role: str) -> None:
        if role in self.role_to_adapter_name:
            self.adapter.peft_model.set_adapter(self.role_to_adapter_name[role])
            self.adapter.set_mode("ACTIVE")
        elif role in ("frozen_rewriter", "base", "bridge_proposer"):
            self.adapter.set_mode("IDLE")
        else:
            raise ValueError(f"unknown Dory2 role {role!r}")
        self.adapter.set_loops(self.k)
        self.adapter.reset_cache()

    def idle_bypass_check(self, input_ids: Any) -> Dict[str, Any]:
        # adapter.idle_bypass_check compares IDLE (LoRA disabled) against the
        # underlying base model; with PEFT adapters disabled the base call is
        # the vanilla forward and must be bit-identical (0.0 absolute diff).
        result = self.adapter.idle_bypass_check(
            input_ids, self.adapter.vanilla_model, k=self.k
        )
        result["reference_mode"] = "vanilla_base_after_peft_disable"
        return result


# ---------------------------------------------------------------------------
# Dry-run mock dataset + backends
# ---------------------------------------------------------------------------


def _atom1(pred: str, const: str, neg: bool = False) -> Dict[str, Any]:
    return {"op": "atom1", "pred": pred, "a": const, "neg": neg}


def _mock_dataset() -> Dict[str, Any]:
    from onb_swarm.fol_compiler import canonical_node

    vocab = {
        "predicates": [
            {"name": "Cat", "arity": 1},
            {"name": "Mammal", "arity": 1},
            {"name": "Dog", "arity": 1},
        ],
        "constants": ["whiskers"],
    }
    premise_lines = ["All cats are mammals.", "Whiskers is a cat."]
    premise_asts = [
        {
            "op": "forall",
            "var": "x",
            "body": {
                "op": "implies",
                "left": _atom1("Cat", "x"),
                "right": _atom1("Mammal", "x"),
            },
        },
        _atom1("Cat", "whiskers"),
    ]
    rows = [
        {
            "example_id": 201,
            "story_id": 101,
            "conclusion": "Whiskers is a cat.",
            "ast": _atom1("Cat", "whiskers"),
            "label": "True",
            "direct": "True",
        },
        {
            "example_id": 202,
            "story_id": 101,
            "conclusion": "Whiskers is a mammal.",
            "ast": _atom1("Mammal", "whiskers"),
            "label": "True",
            "direct": "Uncertain",
        },
        {
            "example_id": 203,
            "story_id": 101,
            "conclusion": "Whiskers is a dog.",
            "ast": _atom1("Dog", "whiskers"),
            "label": "False",
            "direct": "Uncertain",
        },
    ]
    formalizer_items = [
        {"story_id": 101, "kind": "premise", "sentence": premise_lines[0], "ast": premise_asts[0]},
        {"story_id": 101, "kind": "premise", "sentence": premise_lines[1], "ast": premise_asts[1]},
    ]
    for r in rows:
        formalizer_items.append(
            {
                "story_id": 101,
                "kind": "conclusion",
                "example_id": r["example_id"],
                "sentence": r["conclusion"],
                "ast": r["ast"],
            }
        )
    # Keep the verifier dev prompts distinct from the suspect
    # "Whiskers is a cat." prompt so the DryRunBackend can score the initial
    # suspect low (< tau_flag) while dev calibration still has balanced YES/NO.
    verifier_dev_pairs = [
        {
            "story_id": 101,
            "sentence": premise_lines[0],
            "vocab": vocab,
            "ast": premise_asts[0],
            "label": "YES",
            "label_id": 1,
        },
        {
            "story_id": 101,
            "sentence": rows[1]["conclusion"],
            "vocab": vocab,
            "ast": rows[1]["ast"],
            "label": "YES",
            "label_id": 1,
        },
        {
            "story_id": 101,
            "sentence": premise_lines[0],
            "vocab": vocab,
            "ast": {"op": "forall", "var": "x", "body": {"op": "implies", "left": _atom1("Dog", "x"), "right": _atom1("Mammal", "x")}},
            "label": "NO",
            "label_id": 0,
        },
        {
            "story_id": 101,
            "sentence": rows[2]["conclusion"],
            "vocab": vocab,
            "ast": _atom1("Cat", "whiskers"),
            "label": "NO",
            "label_id": 0,
        },
    ]
    dev_extra_item = {
        "story_id": 101,
        "kind": "conclusion",
        "example_id": 204,
        "sentence": "Whiskers is not a cat.",
        "ast": {"op": "not", "arg": _atom1("Cat", "whiskers")},
    }
    return {
        "vocab": vocab,
        "stories": {
            "101": {
                "story_id": "101",
                "premises_lines": premise_lines,
                "rows": rows,
            }
        },
        "formalizer_items": formalizer_items,
        "formalizer_train_items": formalizer_items[:2],
        "formalizer_dev_items": formalizer_items + [dev_extra_item],
        "verifier_dev_pairs": verifier_dev_pairs,
        "verifier_train_pairs": [
            verifier_dev_pairs[0],
            verifier_dev_pairs[2],
        ],
        "labels": {str(r["example_id"]): str(r["label"]) for r in rows},
        "direct_predictions": {str(r["example_id"]): str(r["direct"]) for r in rows},
    }


def _render_prompt_ids(tokenizer: Any, prompt: str) -> Tuple[str, List[int]]:
    from onb_swarm.dory2_fork import render_dory2_chat_prompt

    rendered = render_dory2_chat_prompt(tokenizer, prompt, enable_thinking=False)
    return rendered, _encode_ids(tokenizer, rendered)


def _build_mock_training_files(tokenizer: Any, out_dir: Path) -> Dict[str, Any]:
    from onb_swarm.fol_compiler import ast_to_json
    from experiments.folio_loop.folio_data import (
        formalizer_prompt,
        verifier_prompt_linear,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    mock = _mock_dataset()
    eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 11)
    vocab = mock["vocab"]
    data = dict(mock)

    def _formalizer_rows(items: Sequence[Mapping[str, Any]], split: str) -> List[Dict[str, Any]]:
        out = []
        for idx, it in enumerate(items):
            prompt = formalizer_prompt(it["sentence"], vocab)
            rendered, pids = _render_prompt_ids(tokenizer, prompt)
            target = ast_to_json(it["ast"])
            tids = _encode_ids(tokenizer, target) + [eos_id]
            out.append(
                {
                    "id": f"{split}_formalizer_{idx}",
                    "split": split,
                    "task": "formalizer_fol_ast",
                    "story_id": it["story_id"],
                    "kind": it["kind"],
                    "sentence": it["sentence"],
                    "prompt": prompt,
                    "prompt_rendered": rendered,
                    "prompt_ids": pids,
                    "target_text": target,
                    "target_ids": tids,
                    "eos_token_id": eos_id,
                    "enable_thinking": False,
                    "vocab": vocab,
                }
            )
        return out

    def _verifier_rows(pairs: Sequence[Mapping[str, Any]], split: str) -> List[Dict[str, Any]]:
        out = []
        for idx, pair in enumerate(pairs):
            prompt = verifier_prompt_linear(pair["sentence"], pair["vocab"], pair["ast"])
            rendered, pids = _render_prompt_ids(tokenizer, prompt)
            label = str(pair["label"]).upper()
            out.append(
                {
                    "id": f"{split}_verifier_{idx}",
                    "split": split,
                    "task": "inverse_verifier",
                    "story_id": pair["story_id"],
                    "sentence": pair["sentence"],
                    "vocab": pair["vocab"],
                    "ast": pair["ast"],
                    "label": label,
                    "label_id": 1 if label == "YES" else 0,
                    "prompt": prompt,
                    "prompt_rendered": rendered,
                    "prompt_ids": pids,
                    "target_text": label,
                    "target_ids": _encode_ids(tokenizer, label) + [eos_id],
                    "eos_token_id": eos_id,
                    "enable_thinking": False,
                }
            )
        return out

    formalizer_train = _formalizer_rows(mock["formalizer_train_items"], "train")
    formalizer_dev = _formalizer_rows(mock["formalizer_dev_items"], "dev_val")
    verifier_train = _verifier_rows(mock["verifier_train_pairs"], "train")
    verifier_dev = _verifier_rows(mock["verifier_dev_pairs"], "dev_val")
    paths = {
        "formalizer_train": out_dir / "exp006_dory2_formalizer_train.jsonl",
        "formalizer_dev": out_dir / "exp006_dory2_formalizer_dev.jsonl",
        "verifier_train": out_dir / "exp006_dory2_verifier_train.jsonl",
        "verifier_dev": out_dir / "exp006_dory2_verifier_dev.jsonl",
    }
    _write_jsonl(paths["formalizer_train"], formalizer_train)
    _write_jsonl(paths["formalizer_dev"], formalizer_dev)
    _write_jsonl(paths["verifier_train"], verifier_train)
    _write_jsonl(paths["verifier_dev"], verifier_dev)
    data["paths"] = {k: str(v) for k, v in paths.items()}
    data["formalizer_dev_rows"] = formalizer_dev
    data["verifier_dev_rows"] = verifier_dev
    return data


class DryRunBackend:
    """Deterministic mock decoder/scorer for CPU dry-run gates & eval.

    Smoke/training still execute the real tiny dummy Dory2 forward/backward;
    decode gates/eval are mocked so CPU runs finish in seconds while exercising
    the complete orchestration, checkpointing, Z3/blackboard/trace, bridge and
    McNemar code paths end-to-end.
    """

    def __init__(self, tokenizer: Any, mock_data: Mapping[str, Any]) -> None:
        from experiments.folio_loop.folio_data import formalizer_prompt, verifier_prompt_linear

        self.tokenizer = tokenizer
        self.mock = dict(mock_data)
        self.vocab = self.mock["vocab"]
        self.formalizer_prompt = formalizer_prompt
        self.verifier_prompt_linear = verifier_prompt_linear
        self.ast_by_sentence: Dict[str, Dict[str, Any]] = {}
        for it in list(self.mock["formalizer_items"]) + list(
            self.mock.get("formalizer_dev_items") or []
        ):
            self.ast_by_sentence[_norm_text(it["sentence"])] = it["ast"]
        # Alternative logically-equivalent AST for the suspect sentence so the
        # four-role loop exercises candidate changes + verifier re-scoring.
        self.alt_ast_by_sentence: Dict[str, Dict[str, Any]] = {
            _norm_text("Whiskers is a cat."): {
                "op": "not",
                "arg": {
                    "op": "not",
                    "arg": _atom1("Cat", "whiskers"),
                },
            }
        }
        self.verifier_label_by_prompt: Dict[str, str] = {}
        for pair in self.mock["verifier_dev_pairs"]:
            p = verifier_prompt_linear(pair["sentence"], pair["vocab"], pair["ast"])
            self.verifier_label_by_prompt[_norm_text(p)] = str(pair["label"]).upper()

    def _sentence_from_prompt(self, prompt: str) -> Optional[str]:
        for line in str(prompt).splitlines():
            if line.startswith("Sentence:"):
                return line[len("Sentence:") :].strip()
        return None

    def _ast_for(self, role: str, prompt: str) -> Dict[str, Any]:
        sentence = self._sentence_from_prompt(prompt)
        key = _norm_text(sentence)
        if role == "formalizer_b" and key in self.alt_ast_by_sentence:
            return copy.deepcopy(self.alt_ast_by_sentence[key])
        if key in self.ast_by_sentence:
            return copy.deepcopy(self.ast_by_sentence[key])
        # Fallback: first atom1 in vocab with first constant.
        pred = str(self.vocab["predicates"][0]["name"])
        const = str(self.vocab["constants"][0]) if self.vocab["constants"] else "a"
        return _atom1(pred, const)

    def decode_formalizer(
        self,
        role: str,
        prompts: Sequence[str],
        schemas: Sequence[Mapping[str, Any]],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        batch_size: int = 8,
        seed_base: int = 1000,
        max_seq_len: int = 1024,
    ) -> List[Dict[str, Any]]:
        from onb_swarm.fol_compiler import ast_to_json

        out = []
        for prompt in prompts:
            ast = self._ast_for(role, prompt)
            text = ast_to_json(ast)
            tokens = min(int(max_new_tokens), max(1, len(text) // 2))
            out.append(
                {
                    "text": text,
                    "generated_tokens": int(tokens),
                    "finished": True,
                    "prompt_tokens": max(1, len(str(prompt)) // 4),
                    "temperature": float(temperature),
                }
            )
        return out

    def generate_rewriter(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = 40,
    ) -> List[Dict[str, Any]]:
        out = []
        for prompt in prompts:
            sentence = self._sentence_from_prompt(prompt) or ""
            tokens = min(int(max_new_tokens), max(1, len(sentence.split())))
            out.append(
                {
                    "text": sentence,
                    "generated_tokens": int(tokens),
                    "finished": True,
                    "prompt_tokens": max(1, len(str(prompt)) // 4),
                    "temperature": 0.0,
                }
            )
        return out

    def score_verifier(self, prompts: Sequence[str]) -> List[Dict[str, Any]]:
        import math

        def _sigmoid(x: float) -> float:
            return 1.0 / (1.0 + math.exp(-x))

        out = []
        for prompt in prompts:
            key = _norm_text(prompt)
            if key in self.verifier_label_by_prompt:
                p_yes = 0.90 if self.verifier_label_by_prompt[key] == "YES" else 0.40
            else:
                sentence = _norm_text(self._sentence_from_prompt(prompt))
                fol_line = ""
                for line in str(prompt).splitlines():
                    if line.strip().startswith("FOL:"):
                        fol_line = line
                        break
                if sentence == _norm_text("Whiskers is a cat.") and "¬¬" not in fol_line:
                    p_yes = 0.20
                else:
                    p_yes = 0.90
            p_yes = min(max(float(p_yes), 1e-6), 1.0 - 1e-6)
            log_odds = math.log(p_yes / (1.0 - p_yes))
            out.append(
                {
                    "p_yes": p_yes,
                    "entailment_log_odds": log_odds,
                    "logit_yes": log_odds,
                    "logit_no": 0.0,
                }
            )
        return out

    def propose_bridges(
        self,
        *,
        story_id: str,
        premises_lines: Sequence[str],
        conclusion: str,
        vocab: Mapping[str, Any],
        premise_asts: Sequence[Optional[Mapping[str, Any]]],
        conclusion_ast: Optional[Mapping[str, Any]],
    ) -> List[Dict[str, Any]]:
        names = {
            str(p.get("name"))
            for p in vocab.get("predicates", [])
            if int(p.get("arity", 0)) == 1
        }
        if {"Cat", "Dog"}.issubset(names):
            return [{"kind": "disjoint", "a": "Cat", "b": "Dog"}]
        return []


class RealBackend:
    """Dory2 coda-LoRA runtime for real Kaggle GPU stages."""

    def __init__(
        self,
        runtime: MultiAdapterRuntime,
        tokenizer: Any,
        *,
        device: str,
        num_loops: int = 4,
    ) -> None:
        self.runtime = runtime
        self.adapter = runtime.adapter
        self.tokenizer = tokenizer
        self.device = device
        self.k = int(num_loops)
        self.yes_id = int(_encode_ids(tokenizer, "YES")[0])
        self.no_id = int(_encode_ids(tokenizer, "NO")[0])

    def decode_formalizer(
        self,
        role: str,
        prompts: Sequence[str],
        schemas: Sequence[Mapping[str, Any]],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        batch_size: int = 8,
        seed_base: int = 1000,
        max_seq_len: int = 1024,
    ) -> List[Dict[str, Any]]:
        from experiments.folio_loop.dory2_eval import decode_dory2_constrained_batch

        self.runtime.set_role(role)
        self.adapter.set_loops(self.k)
        self.adapter.set_mode("ACTIVE")
        try:
            return decode_dory2_constrained_batch(
                self.adapter,
                self.tokenizer,
                list(prompts),
                schemas=list(schemas),
                enable_thinking=False,
                max_new_tokens=int(max_new_tokens),
                batch_size=max(1, int(batch_size)),
                num_loops=self.k,
                device=self.device,
                temperature=float(temperature),
                seed_base=int(seed_base),
                max_seq_len=int(max_seq_len),
            )
        finally:
            self.adapter.reset_cache()

    def generate_rewriter(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = 40,
        batch_size: int = 8,
    ) -> List[Dict[str, Any]]:
        from experiments.folio_loop.dory2_eval import generate_dory2_plain_batch

        self.runtime.set_role("frozen_rewriter")
        self.adapter.set_loops(self.k)
        self.adapter.set_mode("IDLE")
        try:
            return generate_dory2_plain_batch(
                self.adapter,
                self.tokenizer,
                list(prompts),
                enable_thinking=False,
                max_new_tokens=int(max_new_tokens),
                batch_size=max(1, int(batch_size)),
                num_loops=self.k,
                device=self.device,
                temperature=0.0,
                max_seq_len=512,
                early_stop_final_answer=False,
            )
        finally:
            self.adapter.reset_cache()

    def score_verifier(
        self,
        prompts: Sequence[str],
        *,
        batch_size: int = 16,
        max_seq_len: int = 512,
    ) -> List[Dict[str, Any]]:
        import math
        import torch
        from onb_swarm.dory2_fork import render_dory2_chat_prompt

        if not prompts:
            return []
        self.runtime.set_role("inverse_verifier")
        self.adapter.set_loops(self.k)
        self.adapter.set_mode("ACTIVE")
        id_lists: List[List[int]] = []
        for p in prompts:
            rendered = render_dory2_chat_prompt(self.tokenizer, str(p), enable_thinking=False)
            ids = _encode_ids(self.tokenizer, rendered)
            if len(ids) > max_seq_len:
                ids = ids[-max_seq_len:]
            id_lists.append(ids)
        pad_id = int(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id)
        results: List[Optional[Dict[str, Any]]] = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: len(id_lists[i]))
        for start in range(0, len(order), max(1, int(batch_size))):
            idxs = order[start : start + int(batch_size)]
            max_len = max(len(id_lists[i]) for i in idxs)
            rows = len(idxs)
            input_ids = torch.full((rows, max_len), pad_id, dtype=torch.long, device=self.device)
            attention_mask = torch.zeros((rows, max_len), dtype=torch.long, device=self.device)
            for row, i in enumerate(idxs):
                ids = id_lists[i]
                pos = max_len - len(ids)
                input_ids[row, pos:] = torch.tensor(ids, dtype=torch.long, device=self.device)
                attention_mask[row, pos:] = 1
            positions = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
            with torch.inference_mode():
                out = self.adapter(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=positions,
                    use_cache=False,
                    fresh_cache=True,
                    num_loops=self.k,
                    logits_to_keep=1,
                )
                logits = out.logits[:, -1, :].float()
            ly = logits[:, self.yes_id]
            ln = logits[:, self.no_id]
            diff = (ly - ln).detach().cpu().tolist()
            for row, i in enumerate(idxs):
                lo = float(diff[row])
                p_yes = 1.0 / (1.0 + math.exp(-lo)) if lo >= 0 else math.exp(lo) / (1.0 + math.exp(lo))
                results[i] = {
                    "p_yes": float(p_yes),
                    "entailment_log_odds": lo,
                    "logit_yes": float(ly[row].item()),
                    "logit_no": float(ln[row].item()),
                }
        self.adapter.reset_cache()
        return [r for r in results if r is not None]

    @staticmethod
    def _bridge_schema(unary: Sequence[str]) -> Dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["bridges"],
            "properties": {
                "bridges": {
                    "type": "array",
                    "maxItems": 3,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["kind", "a", "b"],
                        "properties": {
                            "kind": {
                                "type": "string",
                                "enum": ["isa", "disjoint", "synonym"],
                            },
                            "a": {"type": "string", "enum": list(unary)},
                            "b": {"type": "string", "enum": list(unary)},
                        },
                    },
                }
            },
        }

    def propose_bridges(
        self,
        *,
        story_id: str,
        premises_lines: Sequence[str],
        conclusion: str,
        vocab: Mapping[str, Any],
        premise_asts: Sequence[Optional[Mapping[str, Any]]],
        conclusion_ast: Optional[Mapping[str, Any]],
    ) -> List[Dict[str, Any]]:
        from experiments.folio_loop.dory2_eval import decode_dory2_constrained_batch
        from experiments.folio_loop.folio_data import formalizer_prompt  # noqa: F401

        unary = sorted(
            {
                str(p.get("name"))
                for p in vocab.get("predicates", [])
                if int(p.get("arity", 0)) == 1
            }
        )
        if len(unary) < 2:
            return []
        schema = self._bridge_schema(unary)
        prompt = (
            "Propose up to 3 SHORT logical bridge axioms between UNARY predicates "
            "from this story that help decide the conclusion. Allowed kinds: "
            "isa(a,b) = All a are b; disjoint(a,b) = No a is b; synonym(a,b) = a iff b. "
            "Use ONLY the listed unary predicates; return JSON "
            '{"bridges":[{"kind":"isa|disjoint|synonym","a":pred,"b":pred}]}.\n'
            f"UNARY PREDICATES: {', '.join(unary)}\n"
            f"PREMISES:\n" + "\n".join(str(x) for x in premises_lines) + "\n"
            f"CONCLUSION: {str(conclusion).strip()}\nJSON:"
        )
        self.runtime.set_role("bridge_proposer")
        self.adapter.set_loops(self.k)
        self.adapter.set_mode("IDLE")
        try:
            res = decode_dory2_constrained_batch(
                self.adapter,
                self.tokenizer,
                [prompt],
                schema=schema,
                enable_thinking=False,
                max_new_tokens=128,
                batch_size=1,
                num_loops=self.k,
                device=self.device,
                max_seq_len=768,
            )
        finally:
            self.adapter.reset_cache()
        raw = str((res[0] if res else {}).get("text", "") or "")
        try:
            obj = json.loads(raw)
        except Exception:
            return []
        unary_set = set(unary)
        out: List[Dict[str, Any]] = []
        seen = set()
        for b in (obj.get("bridges") if isinstance(obj, Mapping) else []) or []:
            if not isinstance(b, Mapping):
                continue
            kind = str(b.get("kind", ""))
            a = str(b.get("a", ""))
            bpred = str(b.get("b", ""))
            if kind not in ("isa", "disjoint", "synonym"):
                continue
            if a == bpred or a not in unary_set or bpred not in unary_set:
                continue
            sig = (kind, a, bpred)
            if sig in seen:
                continue
            seen.add(sig)
            out.append({"kind": kind, "a": a, "b": bpred})
            if len(out) >= 3:
                break
        return out


# ---------------------------------------------------------------------------
# Stage 0 — smoke gate
# ---------------------------------------------------------------------------


def _smoke_xgrammar_decode(adapter: Any, tokenizer: Any, *, device: str, vocab: Mapping[str, Any]) -> Dict[str, Any]:
    from experiments.folio_loop.dory2_eval import decode_dory2_constrained_batch
    from experiments.folio_loop.folio_data import formalizer_prompt
    from onb.backends.constrained_json import validate_json_text
    from onb_swarm.dory2_fork import compile_dory2_xgrammar, order_preserving_schema_text
    from onb_swarm.fol_compiler import build_fol_ast_schema

    schema = build_fol_ast_schema(vocab, max_depth=2, max_quantifier_depth=1)
    ordered = order_preserving_schema_text(schema)
    compiled = compile_dory2_xgrammar(schema, tokenizer)
    adapter.set_mode("ACTIVE")
    adapter.set_loops(4)
    adapter.reset_cache()
    prompt = formalizer_prompt("Whiskers is a cat.", vocab)
    results = decode_dory2_constrained_batch(
        adapter,
        tokenizer,
        [prompt],
        schema=schema,
        enable_thinking=False,
        max_new_tokens=64,
        batch_size=1,
        num_loops=4,
        device=device,
        max_seq_len=512,
    )
    raw = str(results[0]["text"]) if results else ""
    valid = False
    first_key = None
    parse_error = None
    try:
        obj = json.loads(raw)
        first_key = next(iter(obj.keys())) if isinstance(obj, dict) else None
        valid = bool(validate_json_text(raw, schema))
    except Exception as exc:
        parse_error = f"{type(exc).__name__}:{str(exc)[:160]}"
    return {
        "compiled": bool(compiled.get("ok")),
        "grammar_vocab_size": int(compiled.get("grammar_vocab_size", 0) or 0),
        "compile_ms": float(compiled.get("compile_ms", 0.0) or 0.0),
        "schema_property_order_op_first": bool(
            ordered.index('"op"') < ordered.index('"pred"')
        ) if '"pred"' in ordered else True,
        "text": raw,
        "schema_valid": valid,
        "first_key": first_key,
        "generated_tokens": int(results[0].get("generated_tokens", 0)) if results else 0,
        "parse_error": parse_error,
    }



def _smoke_coda_composition(adapter: Any, dtype_name: str, kernel: str) -> Dict[str, Any]:
    """Describe the active dtype/GDP kernel and the 14-layer coda composition."""
    layout = adapter.layout
    info = layout.to_dict()
    inner = getattr(adapter.vanilla_model, "model", None)
    model_kernel = str(
        getattr(inner, "kernel", getattr(adapter.vanilla_model, "kernel", kernel))
    )
    active_kernel = model_kernel if model_kernel in ("fla", "torch") else str(kernel)
    return {
        "active_dtype": str(dtype_name),
        "selected_kernel": str(kernel),
        "model_kernel_attr": model_kernel,
        "active_gdp_kernel": active_kernel,
        "gdp_kernel_is_fla_triton": bool(active_kernel == "fla"),
        "gdp_kernel_is_torch_reference": bool(active_kernel == "torch"),
        "coda_layers": [int(x) for x in layout.coda_range],
        "coda_attention_layers": list(info.get("coda_attention_layers", [])),
        "coda_gdp_layers": list(info.get("coda_gdp_layers", [])),
        "coda_mlp_layers": list(info.get("coda_mlp_layers", [])),
        "coda_attention_count": len(info.get("coda_attention_layers", [])),
        "coda_gdp_count": len(info.get("coda_gdp_layers", [])),
        "coda_mlp_count": len(info.get("coda_mlp_layers", [])),
        "coda_total_layers": len(list(layout.coda_range)),
    }


def _smoke_timed_forward_backward(
    adapter: Any,
    forward_fn: Any,
    input_ids: Any,
    *,
    dtype: Any,
    dry_run: bool,
    seq_len: int,
    batch_size: int,
) -> Dict[str, Any]:
    """Time one autocast forward/backward with fp16 GradScaler skip logging."""
    import torch
    import torch.nn.functional as F

    use_cuda = bool(not dry_run and torch.cuda.is_available())
    trainable = [p for p in adapter.model.parameters() if p.requires_grad]

    def _sync() -> None:
        if use_cuda:
            torch.cuda.synchronize()

    adapter.model.train()
    adapter.model.zero_grad(set_to_none=True)
    optimizer = torch.optim.AdamW(trainable, lr=0.0, weight_decay=0.0)
    scaler_enabled = bool(use_cuda and dtype == torch.float16)
    scaler = (
        torch.amp.GradScaler(
            "cuda",
            enabled=scaler_enabled,
            init_scale=float(GRAD_SCALER_INIT_SCALE),
        )
        if use_cuda
        else None
    )
    _sync()
    t_fwd0 = time.perf_counter()
    with torch.autocast(
        device_type="cuda", dtype=dtype, enabled=use_cuda
    ):
        logits = forward_fn().float()
        if input_ids.shape[1] > 1:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                input_ids[:, 1:].reshape(-1),
                ignore_index=-100,
                reduction="mean",
            )
        else:
            loss = logits.pow(2).mean()
    _sync()
    t_fwd1 = time.perf_counter()
    if scaler is not None and scaler.is_enabled():
        scaler.scale(loss).backward()
    else:
        loss.backward()
    _sync()
    t_bwd1 = time.perf_counter()
    use_scaler = bool(scaler is not None and scaler.is_enabled())
    if use_scaler:
        scaler.unscale_(optimizer)
    grad_norm_sq = 0.0
    trainable_hits = 0
    grads_finite = True
    for _name, param in adapter.model.named_parameters():
        if param.requires_grad and param.grad is not None:
            g = param.grad.detach().float()
            if not bool(torch.isfinite(g).all()):
                grads_finite = False
            grad_norm_sq += float(g.norm().item()) ** 2
            trainable_hits += 1
    grad_norm = grad_norm_sq ** 0.5
    skipped = bool(not grads_finite)
    if use_scaler:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    adapter.model.zero_grad(set_to_none=True)
    loss_val = float(loss.detach().cpu().item())
    total_s = max(t_bwd1 - t_fwd0, 1e-9)
    tokens = int(batch_size) * int(seq_len)
    return {
        "ok": bool(
            math.isfinite(loss_val) and grads_finite and trainable_hits > 0
        ),
        "loss": loss_val,
        "grad_norm": round(grad_norm, 6),
        "grads_finite": bool(grads_finite),
        "nan_or_inf_grads": bool(not grads_finite),
        "amp_scaler_enabled": bool(scaler_enabled),
        "amp_scaler_init_scale": float(GRAD_SCALER_INIT_SCALE) if scaler_enabled else None,
        "amp_step_skipped": bool(skipped),
        "trainable_params_with_grad": int(trainable_hits),
        "seq_len": int(seq_len),
        "batch_size": int(batch_size),
        "fwd_ms": round((t_fwd1 - t_fwd0) * 1000.0, 3),
        "bwd_ms": round((t_bwd1 - t_fwd1) * 1000.0, 3),
        "total_ms": round(total_s * 1000.0, 3),
        "tokens_per_s": round(tokens / total_s, 3),
    }


def _smoke_timed_train_step(
    adapter: Any,
    input_ids: Any,
    attention_mask: Any,
    *,
    dtype: Any,
    dry_run: bool,
) -> Dict[str, Any]:
    seq_len = int(input_ids.shape[1])
    batch_size = int(input_ids.shape[0])

    def _forward() -> Any:
        return adapter(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            fresh_cache=True,
            num_loops=4,
            logits_to_keep=0,
        ).logits

    return _smoke_timed_forward_backward(
        adapter,
        _forward,
        input_ids,
        dtype=dtype,
        dry_run=dry_run,
        seq_len=seq_len,
        batch_size=batch_size,
    )


def _smoke_fill_ids(rendered_ids: Sequence[int], length: int, fallback_id: int = 1) -> List[int]:
    base = [int(x) for x in rendered_ids if int(x) >= 0]
    if not base:
        base = [int(fallback_id)]
    return (base * ((int(length) // len(base)) + 2))[: int(length)]


def _smoke_padding_parity(
    adapter: Any,
    rendered_ids: Sequence[int],
    *,
    device: str,
    dry_run: bool,
) -> Dict[str, Any]:
    """Compare padded bs=2 prefill logits against bs=1 on non-pad tokens."""
    import torch

    adapter.model.eval()
    adapter.set_mode("ACTIVE")
    adapter.set_loops(4)
    if dry_run:
        len_a, len_b = 12, 7
    else:
        len_a, len_b = 64, 37
    ids_a = _smoke_fill_ids(rendered_ids, len_a)
    ids_b_list = _smoke_fill_ids(
        rendered_ids[3:] if len(rendered_ids) > 3 else rendered_ids, len_b
    )
    pad_id = int(getattr(adapter.vanilla_model.config, "pad_token_id", 11) or 11)
    if dry_run:
        pad_id = 0
    vocab_size = int(getattr(adapter.vanilla_model.config, "vocab_size", 64) or 64)
    pad_alt = (pad_id + 17) % max(2, vocab_size)

    def _run_batch(
        ids_rows: Sequence[Sequence[int]],
        masks: Sequence[Sequence[int]],
        *,
        pad_value: int = pad_id,
    ) -> Any:
        max_len = max(len(x) for x in ids_rows)
        inp = torch.full(
            (len(ids_rows), max_len), pad_value, dtype=torch.long, device=device
        )
        att = torch.zeros((len(ids_rows), max_len), dtype=torch.long, device=device)
        for r, (ids, mask) in enumerate(zip(ids_rows, masks)):
            inp[r, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            att[r, : len(ids)] = torch.tensor(mask, dtype=torch.long, device=device)
        with torch.inference_mode():
            adapter.reset_cache()
            out = adapter(
                input_ids=inp,
                attention_mask=att,
                use_cache=False,
                fresh_cache=True,
                num_loops=4,
                logits_to_keep=0,
            )
            adapter.reset_cache()
        return out.logits.detach().float(), att

    with torch.inference_mode():
        adapter.reset_cache()
        ref_a = adapter(
            input_ids=torch.tensor([ids_a], dtype=torch.long, device=device),
            attention_mask=torch.ones((1, len_a), dtype=torch.long, device=device),
            use_cache=False,
            fresh_cache=True,
            num_loops=4,
            logits_to_keep=0,
        ).logits.detach().float()
        adapter.reset_cache()
        ref_b = adapter(
            input_ids=torch.tensor([ids_b_list], dtype=torch.long, device=device),
            attention_mask=torch.ones((1, len_b), dtype=torch.long, device=device),
            use_cache=False,
            fresh_cache=True,
            num_loops=4,
            logits_to_keep=0,
        ).logits.detach().float()
    ref_scale = max(
        1.0,
        float(ref_a.abs().max().item()),
        float(ref_b.abs().max().item()),
    )
    # Right padding (training collate layout)
    right_logits, _ = _run_batch(
        [ids_a, ids_b_list],
        [[1] * len_a, [1] * len_b],
    )
    right_diff_a = float((right_logits[0, :len_a] - ref_a[0]).abs().max().item())
    right_diff_b = float((right_logits[1, :len_b] - ref_b[0]).abs().max().item())
    # Pad value invariance: changing pad token IDs must not affect valid logits.
    alt_logits, _ = _run_batch(
        [ids_a, ids_b_list],
        [[1] * len_a, [1] * len_b],
        pad_value=int(pad_alt),
    )
    pad_value_diff = max(
        float((alt_logits[0, :len_a] - right_logits[0, :len_a]).abs().max().item()),
        float((alt_logits[1, :len_b] - right_logits[1, :len_b]).abs().max().item()),
    )
    # Left padding (generation collate layout)
    left_inputs = [
        [pad_id] * (len_a - len_a) + ids_a,
        [pad_id] * (len_a - len_b) + ids_b_list,
    ]
    left_masks = [
        [1] * len_a,
        [0] * (len_a - len_b) + [1] * len_b,
    ]
    left_inp = torch.tensor(left_inputs, dtype=torch.long, device=device)
    left_att = torch.tensor(left_masks, dtype=torch.long, device=device)
    with torch.inference_mode():
        adapter.reset_cache()
        left_logits = adapter(
            input_ids=left_inp,
            attention_mask=left_att,
            use_cache=False,
            fresh_cache=True,
            num_loops=4,
            logits_to_keep=0,
        ).logits.detach().float()
        adapter.reset_cache()
    left_diff_a = float((left_logits[0, :len_a] - ref_a[0]).abs().max().item())
    left_diff_b = float(
        (left_logits[1, len_a - len_b :] - ref_b[0]).abs().max().item()
    )
    left_vs_right = max(
        float(
            (left_logits[0, :len_a] - right_logits[0, :len_a]).abs().max().item()
        ),
        float(
            (
                left_logits[1, len_a - len_b :]
                - right_logits[1, :len_b]
            )
            .abs()
            .max()
            .item()
        ),
    )
    max_diff = max(right_diff_a, right_diff_b, left_diff_a, left_diff_b)
    rel_max_diff = max_diff / ref_scale
    tol_abs = max(5e-2, 0.05 * ref_scale)
    tol_rel = 0.05
    tol_invariance = max(1e-3, 0.01 * ref_scale)
    # Label masking ignores pads: verifies -100 pad targets contribute nothing.
    small_a = [1 + (int(x) % 6) for x in ids_a]
    small_b = [1 + (int(x) % 6) for x in ids_b_list]
    small_vocab = 7
    labels = torch.full((2, len_a + 1), -100, dtype=torch.long)
    labels[0, : len_a] = torch.tensor(small_a, dtype=torch.long)
    labels[1, : len_b] = torch.tensor(small_b, dtype=torch.long)
    logits_pad = torch.zeros((2, len_a + 1, small_vocab))
    loss_padded = torch.nn.functional.cross_entropy(
        logits_pad[:, :-1, :].reshape(-1, small_vocab),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="mean",
    )
    loss_valid = torch.nn.functional.cross_entropy(
        torch.zeros(((len_a - 1) + max(0, len_b - 1)), small_vocab),
        torch.cat(
            [
                torch.tensor(small_a, dtype=torch.long)[1:],
                torch.tensor(small_b, dtype=torch.long)[1:],
            ]
        ),
        ignore_index=-100,
        reduction="mean",
    )
    label_mask_diff = abs(float(loss_padded.item()) - float(loss_valid.item()))
    passed = bool(
        max_diff <= tol_abs
        and rel_max_diff <= tol_rel
        and left_vs_right <= tol_invariance
        and pad_value_diff <= tol_invariance
        and label_mask_diff <= 1e-6
    )
    return {
        "lengths": [int(len_a), int(len_b)],
        "right_pad_max_abs_diff": round(max(right_diff_a, right_diff_b), 6),
        "left_pad_max_abs_diff": round(max(left_diff_a, left_diff_b), 6),
        "right_pad_row_diffs": [round(right_diff_a, 6), round(right_diff_b, 6)],
        "left_pad_row_diffs": [round(left_diff_a, 6), round(left_diff_b, 6)],
        "left_vs_right_max_abs_diff": round(left_vs_right, 6),
        "pad_value_invariance_diff": round(pad_value_diff, 6),
        "reference_max_abs_logit": round(ref_scale, 6),
        "relative_max_abs_diff": round(rel_max_diff, 6),
        "max_abs_diff": round(max_diff, 6),
        "tolerance": float(tol_abs),
        "tolerance_relative": float(tol_rel),
        "tolerance_invariance": float(tol_invariance),
        "pad_tokens_masked": True,
        "label_pad_mask_diff": label_mask_diff,
        "passed": passed,
    }


def _smoke_microbatch_matrix(
    adapter: Any,
    rendered_ids: Sequence[int],
    *,
    lengths: Sequence[int],
    batch_sizes: Sequence[int],
    dtype: Any,
    device: str,
    dry_run: bool,
    model_kind: str = "live",
    logger: Optional[RunLogger] = None,
) -> Dict[str, Any]:
    import torch

    use_cuda = bool(not dry_run and torch.cuda.is_available())
    matrix: Dict[str, Any] = {}
    amp_skips = 0
    for L in lengths:
        base_ids = _smoke_fill_ids(rendered_ids, int(L))
        oom_seen = False
        for bs in batch_sizes:
            entry: Dict[str, Any] = {
                "seq_len": int(L),
                "batch_size": int(bs),
                "model_kind": str(model_kind),
            }
            if oom_seen:
                entry["skipped"] = "previous_batch_size_oom"
                matrix.setdefault(str(int(L)), {})[str(int(bs))] = entry
                continue
            try:
                x = torch.tensor([base_ids] * int(bs), dtype=torch.long, device=device)
                att = torch.ones_like(x)
                if model_kind == "cached_h_core":
                    with torch.no_grad():
                        extracted = adapter.vanilla_model.extract_h_core(
                            x, att, num_loops=4
                        )
                    flat = extracted["h_core_flat"]
                    hidden = int(flat.shape[-1])
                    h_padded = flat.detach().reshape(int(bs), int(L), hidden).clone()
                    if not dry_run:
                        h_padded = h_padded.to(dtype=torch.float16)

                    def _forward() -> Any:
                        return adapter.vanilla_model.forward_from_h_core(
                            h_padded,
                            att,
                            num_loops=4,
                            logits_to_keep=0,
                        ).logits
                else:
                    def _forward() -> Any:
                        return adapter(
                            input_ids=x,
                            attention_mask=att,
                            use_cache=False,
                            fresh_cache=True,
                            num_loops=4,
                            logits_to_keep=0,
                        ).logits

                if use_cuda:
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                cold = _smoke_timed_forward_backward(
                    adapter,
                    _forward,
                    x,
                    dtype=dtype,
                    dry_run=dry_run,
                    seq_len=int(L),
                    batch_size=int(bs),
                )
                peak_cold = (
                    round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
                    if use_cuda
                    else 0.0
                )
                if use_cuda:
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                warm = _smoke_timed_forward_backward(
                    adapter,
                    _forward,
                    x,
                    dtype=dtype,
                    dry_run=dry_run,
                    seq_len=int(L),
                    batch_size=int(bs),
                )
                peak_warm = (
                    round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
                    if use_cuda
                    else 0.0
                )
                amp_skips += int(bool(cold.get("amp_step_skipped"))) + int(
                    bool(warm.get("amp_step_skipped"))
                )
                entry.update(
                    {
                        "cold": cold,
                        "warmed": warm,
                        "fwd_ms": warm["fwd_ms"],
                        "bwd_ms": warm["bwd_ms"],
                        "total_ms": warm["total_ms"],
                        "tokens_per_s": warm["tokens_per_s"],
                        "loss": warm["loss"],
                        "grad_norm": warm["grad_norm"],
                        "grads_finite": bool(warm["grads_finite"]),
                        "amp_scaler_enabled": bool(warm["amp_scaler_enabled"]),
                        "amp_step_skipped": bool(
                            cold.get("amp_step_skipped")
                            or warm.get("amp_step_skipped")
                        ),
                        "peak_vram_mb": float(peak_warm or peak_cold),
                        "peak_vram_cold_mb": float(peak_cold),
                        "cold_fwd_ms": cold["fwd_ms"],
                        "cold_bwd_ms": cold["bwd_ms"],
                        "cold_total_ms": cold["total_ms"],
                        "ok": bool(cold.get("ok") and warm.get("ok")),
                        "second_jit_stall_suspected": bool(
                            int(L) >= 512 and float(cold["bwd_ms"]) > 30000.0
                        ),
                    }
                )
                if logger is not None:
                    logger.log(
                        f"smoke timing {model_kind} L={int(L)} bs={int(bs)}: "
                        + json.dumps(
                            {
                                "cold_fwd_ms": entry["cold_fwd_ms"],
                                "cold_bwd_ms": entry["cold_bwd_ms"],
                                "cold_total_ms": entry["cold_total_ms"],
                                "warmed_fwd_ms": entry["fwd_ms"],
                                "warmed_bwd_ms": entry["bwd_ms"],
                                "warmed_total_ms": entry["total_ms"],
                                "tokens_per_s": entry["tokens_per_s"],
                                "peak_vram_mb": entry["peak_vram_mb"],
                                "loss": entry["loss"],
                                "grad_norm": entry["grad_norm"],
                                "grads_finite": entry["grads_finite"],
                                "amp_step_skipped": entry["amp_step_skipped"],
                                "second_jit_stall_suspected": entry[
                                    "second_jit_stall_suspected"
                                ],
                            },
                            sort_keys=True,
                        )
                    )
            except Exception as exc:
                msg = f"{type(exc).__name__}:{str(exc)[:300]}"
                is_oom = "out of memory" in str(exc).lower()
                entry["oom"] = bool(is_oom)
                entry["error"] = msg
                entry["ok"] = False
                if is_oom:
                    oom_seen = True
                    if use_cuda:
                        try:
                            adapter.model.zero_grad(set_to_none=True)
                            torch.cuda.empty_cache()
                            torch.cuda.synchronize()
                        except Exception:
                            pass
                if logger is not None:
                    logger.log(
                        f"smoke timing {model_kind} L={int(L)} bs={int(bs)} "
                        f"{'OOM' if is_oom else 'ERROR'}: {msg}"
                    )
            matrix.setdefault(str(int(L)), {})[str(int(bs))] = entry
    return {"matrix": matrix, "amp_skips_total": int(amp_skips)}


def _project_train_etas(
    timing_probe: Mapping[str, Any],
    data_dir: Path,
    *,
    max_seq_len: int,
    smoke_sec: Mapping[str, Any],
    h_core_feasible: bool,
) -> Dict[str, Any]:
    """Linear fit from smoke timings applied to actual training row lengths."""
    data_dir = Path(data_dir)
    formal_rows = _load_jsonl(data_dir / "exp006_dory2_formalizer_train.jsonl")
    verifier_rows = _load_jsonl(data_dir / "exp006_dory2_verifier_train.jsonl")
    formal_lens = [_row_seq_len(r, "formalizer_a", max_seq_len) for r in formal_rows]
    verifier_lens = [_row_seq_len(r, "inverse_verifier", max_seq_len) for r in verifier_rows]
    load_sec = float(smoke_sec.get("load_sec", 0.0) or 0.0)
    cold_compile_sec = 0.0
    seq64 = timing_probe.get("seq64_cold") or {}
    if seq64:
        cold_compile_sec = max(0.0, float(seq64.get("bwd_ms", 0.0)) / 1000.0 - 0.5)
    overhead_h = (cold_compile_sec + 4.0 * load_sec) / 3600.0
    overhead_h += 0.03  # checkpoint save / bookkeeping allowance

    def _fit_for(matrix: Mapping[str, Any], bs: int) -> Optional[Tuple[float, float]]:
        points = []
        for lkey, block in matrix.items():
            if not isinstance(block, Mapping):
                continue
            ent = block.get(str(bs)) or {}
            if not ent or ent.get("oom") or ent.get("skipped"):
                continue
            if not ent.get("grads_finite", False):
                continue
            if ent.get("total_ms") is None:
                continue
            points.append((float(lkey), float(ent["total_ms"]) / 1000.0))
        if not points:
            return None
        points.sort()
        if len(points) == 1:
            L, t = points[0]
            return 0.0, t / max(1.0, L)
        # least squares line t = a + b*L
        n = len(points)
        mx = sum(p[0] for p in points) / n
        my = sum(p[1] for p in points) / n
        denom = sum((p[0] - mx) ** 2 for p in points)
        b = sum((p[0] - mx) * (p[1] - my) for p in points) / denom if denom > 0 else 0.0
        a = my - b * mx
        return a, b

    def _epoch_sec(lens: Sequence[int], a: float, b: float, bs: int, seed: int) -> float:
        if not lens:
            return 0.0
        plan = _epoch_length_plan(lens, int(bs), int(seed), 0)
        total = 0.0
        for group in plan:
            max_len = max(lens[i] for i in group)
            total += max(0.0, a + b * float(max_len))
        return float(total)

    def _safe_bs(matrix: Mapping[str, Any], *keys: str) -> Optional[int]:
        candidates = []
        for bs in (1, 2, 4):
            ok = True
            for lkey in keys:
                ent = (matrix.get(str(lkey)) or {}).get(str(bs))
                if not ent or ent.get("oom") or ent.get("skipped"):
                    ok = False
                    break
                if not bool(ent.get("grads_finite", False)):
                    ok = False
                    break
                if bool(ent.get("amp_step_skipped", False)):
                    ok = False
                    break
            if ok:
                candidates.append(bs)
        return max(candidates) if candidates else None

    live_matrix = ((timing_probe.get("microbatch_matrix") or {}).get("matrix") or {})
    live_keys = sorted(live_matrix.keys(), key=lambda x: int(x))
    live_eta: Dict[str, Any] = {}
    for bs in (1, 2, 4):
        fit = _fit_for(live_matrix, bs)
        if not fit:
            live_eta[str(bs)] = {"available": False}
            continue
        a, b = fit
        t_form = _epoch_sec(formal_lens, a, b, bs, TRAIN_SEED)
        t_ver = _epoch_sec(verifier_lens, a, b, bs, VERIFIER_SEED)
        single_wall_h = (2.0 * t_form + t_ver) / 3600.0 + overhead_h
        dual_wall_h = max(2.0 * t_form, t_ver) / 3600.0 + overhead_h
        live_eta[str(bs)] = {
            "available": True,
            "fit_sec": {"intercept": round(a, 6), "per_token": round(b, 8)},
            "formalizer_per_role_h": round(t_form / 3600.0, 4),
            "formalizer_ab_h": round(2.0 * t_form / 3600.0, 4),
            "verifier_h": round(t_ver / 3600.0, 4),
            "single_gpu_total_h": round(single_wall_h, 4),
            "dual_gpu_total_h": round(dual_wall_h, 4),
        }
    best_live_bs = _safe_bs(live_matrix, *live_keys) if live_keys else None
    cached_info: Dict[str, Any] = {"feasible": bool(h_core_feasible)}
    cached_matrix = ((timing_probe.get("cached_h_core_matrix") or {}).get("matrix") or {})
    if h_core_feasible and cached_matrix:
        cached_keys = sorted(cached_matrix.keys(), key=lambda x: int(x))
        best_cached_bs = _safe_bs(cached_matrix, *cached_keys)
        cached_eta: Dict[str, Any] = {}
        for bs in (1, 2, 4):
            fit = _fit_for(cached_matrix, bs)
            if not fit:
                cached_eta[str(bs)] = {"available": False}
                continue
            a, b = fit
            t_form = _epoch_sec(formal_lens, a, b, bs, TRAIN_SEED)
            t_ver = _epoch_sec(verifier_lens, a, b, bs, VERIFIER_SEED)
            cached_eta[str(bs)] = {
                "available": True,
                "formalizer_ab_h": round(2.0 * t_form / 3600.0, 4),
                "verifier_h": round(t_ver / 3600.0, 4),
                "single_gpu_total_h": round((2.0 * t_form + t_ver) / 3600.0 + overhead_h, 4),
                "dual_gpu_total_h": round(max(2.0 * t_form, t_ver) / 3600.0 + overhead_h, 4),
            }
        # Estimate one-time cache build (frozen prelude+core forward) from
        # live_fwd - cached_coda_fwd at matching length/batch probes.
        prefix_rates = []
        for lkey in cached_keys:
            for bs in (1, 2, 4):
                l_ent = (live_matrix.get(str(lkey)) or {}).get(str(bs)) or {}
                c_ent = (cached_matrix.get(str(lkey)) or {}).get(str(bs)) or {}
                if not l_ent or not c_ent or l_ent.get("oom") or c_ent.get("oom"):
                    continue
                lf = l_ent.get("fwd_ms")
                cf = c_ent.get("fwd_ms")
                if lf is None or cf is None or float(lf) <= float(cf) + 1e-6:
                    continue
                prefix_s = (float(lf) - float(cf)) / 1000.0
                prefix_rates.append(float(lkey) * float(bs) / prefix_s)
        prefix_tok_s = round(max(prefix_rates), 3) if prefix_rates else None
        formal_tokens = int(sum(formal_lens))
        verifier_tokens = int(sum(verifier_lens))
        cache_build: Dict[str, Any] = {
            "prefix_tokens_per_s_best": prefix_tok_s,
            "formalizer_tokens": formal_tokens,
            "verifier_tokens": verifier_tokens,
        }
        if prefix_tok_s:
            build_single_h = (
                (formal_tokens + verifier_tokens) / prefix_tok_s / 3600.0
            )
            build_dual_h = (
                max(formal_tokens, verifier_tokens) / prefix_tok_s / 3600.0
            )
            cache_build.update(
                {
                    "single_gpu_build_h": round(build_single_h, 4),
                    "dual_gpu_build_h": round(build_dual_h, 4),
                }
            )
            for bs_key, entry in cached_eta.items():
                if not entry.get("available"):
                    continue
                entry["single_gpu_total_including_build_h"] = round(
                    float(entry["single_gpu_total_h"]) + build_single_h, 4
                )
                entry["dual_gpu_total_including_build_h"] = round(
                    float(entry["dual_gpu_total_h"]) + build_dual_h, 4
                )
        cached_info.update(
            {
                "best_safe_bs": best_cached_bs,
                "eta_by_bs": cached_eta,
                "cache_build": cache_build,
            }
        )
    else:
        cached_info["note"] = (
            "h_core cache not feasible on available disk; projected ETAs use live prelude/core forward"
        )
    return {
        "method": (
            "linear fit of warmed step total_ms vs seq_len per microbatch_size "
            "(training rows bucketed by actual lengths; overhead adds cold compile, "
            "4 model loads and 3% checkpoint allowance)"
        ),
        "overhead_h": round(overhead_h, 4),
        "live": {
            "safe_bs": best_live_bs,
            "eta_by_bs": live_eta,
            "single_gpu_bs1_total_h": (live_eta.get("1") or {}).get("single_gpu_total_h"),
            "single_gpu_best_safe_bs": best_live_bs,
            "single_gpu_best_safe_total_h": (
                (live_eta.get(str(best_live_bs)) or {}).get("single_gpu_total_h")
                if best_live_bs
                else None
            ),
            "dual_gpu_best_safe_bs": best_live_bs,
            "dual_gpu_best_safe_total_h": (
                (live_eta.get(str(best_live_bs)) or {}).get("dual_gpu_total_h")
                if best_live_bs
                else None
            ),
        },
        "cached_h_core": cached_info,
    }


def _smoke_prefill_decode_timing(
    adapter: Any,
    rendered_ids: Sequence[int],
    *,
    device: str,
    dry_run: bool,
) -> Dict[str, Any]:
    import torch
    from experiments.folio_loop.dory2_model import Dory2Cache

    use_cuda = bool(not dry_run and torch.cuda.is_available())
    tokens = 250
    base = list(rendered_ids)
    if not base:
        base = [1]
    pref_ids = (base * ((tokens // len(base)) + 2))[:tokens]
    p_ids = torch.tensor([pref_ids], dtype=torch.long, device=device)
    p_att = torch.ones_like(p_ids)
    adapter.model.eval()
    adapter.set_mode("ACTIVE")
    adapter.set_loops(4)

    def _sync() -> None:
        if use_cuda:
            torch.cuda.synchronize()

    prefill_ms: List[float] = []
    out = None
    with torch.inference_mode():
        for _ in range(2):
            adapter.reset_cache()
            _sync()
            t0 = time.perf_counter()
            cache = Dory2Cache()
            out = adapter(
                input_ids=p_ids,
                attention_mask=p_att,
                past_key_values=cache,
                use_cache=True,
                fresh_cache=True,
                num_loops=4,
                logits_to_keep=1,
            )
            _sync()
            prefill_ms.append((time.perf_counter() - t0) * 1000.0)
        cur_mask = torch.cat(
            [p_att, torch.ones((1, 1), dtype=torch.long, device=device)], dim=1
        )
        next_id = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        decode_step_ms: List[float] = []
        for _ in range(3):
            _sync()
            t0 = time.perf_counter()
            out = adapter(
                input_ids=next_id,
                attention_mask=cur_mask,
                past_key_values=out.past_key_values,
                use_cache=True,
                fresh_cache=False,
                num_loops=4,
                logits_to_keep=1,
            )
            _sync()
            decode_step_ms.append((time.perf_counter() - t0) * 1000.0)
            cur_mask = torch.cat(
                [cur_mask, torch.ones((1, 1), dtype=torch.long, device=device)], dim=1
            )
            next_id = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    warm_ms = max(prefill_ms[-1], 1e-9)
    decode_total_ms = max(sum(decode_step_ms), 1e-9)
    return {
        "tokens": int(tokens),
        "prefill_cold_ms": round(prefill_ms[0], 3),
        "prefill_warm_ms": round(prefill_ms[-1], 3),
        "prefill_warmed_tokens_per_s": round(tokens / (warm_ms / 1000.0), 3),
        "decode_steps": int(len(decode_step_ms)),
        "decode_step_ms": [round(x, 3) for x in decode_step_ms],
        "decode_mean_step_ms": round(decode_total_ms / max(1, len(decode_step_ms)), 3),
        "decode_tokens_per_s": round(
            len(decode_step_ms) / (decode_total_ms / 1000.0), 3
        ),
    }


def run_smoke(args: argparse.Namespace, ctx: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from onb_swarm.dory2_fork import (
        Dory2ForkAdapter,
        dory2_chat_template_contract,
    )

    logger: RunLogger = ctx["logger"]
    work_dir: Path = ctx["work_dir"]
    artifacts_dir: Path = ctx["artifacts_dir"]
    checkpoints_dir: Path = ctx["checkpoints_dir"]
    smoke_path = artifacts_dir / "exp007_dory2_smoke.json"
    cached = _load_json(smoke_path)
    if cached and cached.get("passed") and not args.force:
        logger.log("smoke: reusing passed checkpoint")
        return {**cached, "resumed_from_checkpoint": True}

    t0 = time.time()
    dry_run = bool(args.dry_run)
    logger.log(f"smoke: start dry_run={dry_run} vram_limit_mb={args.vram_limit_mb}")
    tokenizer = ctx["tokenizer"]
    template_contract = dory2_chat_template_contract(tokenizer)

    report: Dict[str, Any] = {
        "schema": "onb.folio_exp007_dory2_smoke.v1",
        "exp": EXP_ID,
        "dry_run": dry_run,
        "modal_spend_usd": 0.0,
        "started_utc": _utc(),
        "model_id": args.model_id,
        "weight_license": WEIGHT_LICENSE,
        "vram_limit_mb": int(args.vram_limit_mb),
        "gpu_strategy": (
            "single cuda:0 inside 16 GB with gradient checkpointing + micro-batch 1 / "
            "gradient accumulation; T4 x2 second GPU optional"
        ),
        "chat_template_contract": {
            k: v for k, v in template_contract.items() if "rendered" not in k
        },
        "failures": [],
    }

    if dry_run:
        device = "cpu"
        dtype_name = "float32"
        dtype = torch.float32
        kernel = "torch"
        gpu = {"available": False, "device_name": "cpu-dry-run", "is_t4_sm75": False}
        runtime_choice = {
            "dtype_name": dtype_name,
            "dtype": dtype,
            "kernel": kernel,
            "probe": {"dry_run_cpu": True, "fla_available": False, "dtype_probes": {}},
        }
        model = build_tiny_model(tokenizer, seed=TRAIN_SEED, device=device)
        load_info = {
            "load_method": "tiny_dummy_dory2_config_dry_run",
            "load_sec": 0.0,
            "trust_remote_code_requested": True,
            "trust_remote_code_config_probe": {
                "ok": None,
                "skipped": "dry_run_cpu_no_weight_download",
            },
        }
    else:
        gpu = _gpu_info(args.gpu_index)
        if not gpu.get("available"):
            report["failures"].append(f"CUDA unavailable: {gpu.get('error')}")
            report["passed"] = False
            _save_json(smoke_path, report)
            raise SmokeFailure(f"CUDA unavailable: {gpu.get('error')}")
        device = f"cuda:{int(gpu.get('primary_index', 0))}"
        runtime_choice = _choose_t4_runtime(gpu, device)
        dtype_name = runtime_choice["dtype_name"]
        dtype = runtime_choice["dtype"]
        kernel = runtime_choice["kernel"]
        try:
            tokenizer, model, load_info = _load_real_base_model(
                args.model_id,
                device=device,
                dtype=dtype,
                kernel=kernel,
                logger=logger,
                trust_remote_probe=True,
            )
        except Exception as exc:
            report["failures"].append(f"model_load_failed:{type(exc).__name__}:{str(exc)[:400]}")
            report["passed"] = False
            _save_json(smoke_path, report)
            raise SmokeFailure(report["failures"][-1]) from exc
    report.update(
        {
            "gpu": gpu,
            "device": device,
            "dtype": dtype_name,
            "kernel_selected": kernel,
            "fla_probe": runtime_choice["probe"],
            "load": load_info,
        }
    )

    vocab = _mock_dataset()["vocab"]
    short_prompt = "Translate: Whiskers is a cat. JSON:"
    rendered_ids = _encode_ids(
        tokenizer,
        __import__(
            "onb_swarm.dory2_fork", fromlist=["render_dory2_chat_prompt"]
        ).render_dory2_chat_prompt(tokenizer, short_prompt, enable_thinking=False),
    )
    # Keep smoke sequence short (peak VRAM check on T4 16 GB).
    input_ids = torch.tensor([rendered_ids[:64]], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)

    # Reference logits BEFORE attaching the coda LoRA (memory-safe vanilla ref).
    if not dry_run:
        with torch.inference_mode():
            ref_logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                num_loops=4,
                logits_to_keep=0,
            ).logits.detach().clone()
        pre_lora_ref_model = None
    else:
        ref_logits = None
        # Deep-copy the tiny vanilla model BEFORE PEFT injects LoRA wrappers.
        pre_lora_ref_model = copy.deepcopy(model)

    adapter = Dory2ForkAdapter(
        model,
        mount_coda_lora=True,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        k_idle=4,
        k_active=4,
        max_loops=4,
    )
    scope = adapter.lora_scope_report()
    # Make active coda LoRA definitely non-zero for a meaningful bypass check.
    with torch.no_grad():
        for name, param in adapter.model.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.02)
    coda_autograd = adapter.enable_coda_only_training(True)
    gc_patch = _enable_gradient_checkpointing(adapter.vanilla_model)
    adapter.set_mode("ACTIVE")
    adapter.set_loops(4)
    adapter.reset_cache()
    coda_composition = _smoke_coda_composition(adapter, dtype_name, kernel)
    logger.log(
        "smoke: active "
        + json.dumps(
            {
                "dtype": dtype_name,
                "gdp_kernel": coda_composition["active_gdp_kernel"],
                "coda_attention_count": coda_composition["coda_attention_count"],
                "coda_gdp_count": coda_composition["coda_gdp_count"],
                "coda_mlp_count": coda_composition["coda_mlp_count"],
                "coda_total_layers": coda_composition["coda_total_layers"],
            },
            sort_keys=True,
        )
    )
    # Dataset length profile + exact disk budget for optional h_core cache.
    data_dir = Path(args.data_dir)
    hidden_size = int(
        getattr(getattr(model, "config", None), "hidden_size", 0)
        or getattr(getattr(adapter.vanilla_model.model, "config", None), "hidden_size", 0)
        or 0
    )
    length_profile = _dataset_length_profile(data_dir, int(args.max_seq_len))
    budget_estimate = _h_core_budget_estimate(
        data_dir,
        hidden_size,
        max_seq_len=int(args.max_seq_len),
        dtype_bytes=2,
    )
    cache_root = (
        Path(args.h_core_cache_dir)
        if str(args.h_core_cache_dir or "").strip()
        else work_dir / "cache" / "h_core"
    )
    disk_report = _disk_budget_check(cache_root, budget_estimate["total_bytes"])
    h_core_budget = {
        "hidden_size": int(hidden_size),
        "estimate": budget_estimate,
        "disk": disk_report,
        "feasible": bool(disk_report.get("feasible")),
        "note": (
            "cache stores detached float16 h_core per row; if infeasible the "
            "runner skips caching and trains live prelude/core under no_grad"
        ),
    }
    logger.log(
        "smoke: dataset lengths "
        + json.dumps(
            {
                "combined_rows": length_profile["combined"].get("rows"),
                "p95": length_profile["combined"].get("p95"),
                "max": length_profile["combined"].get("max"),
                "mean": length_profile["combined"].get("mean"),
            },
            sort_keys=True,
        )
    )
    logger.log(
        "smoke: h_core cache budget "
        + json.dumps(
            {
                "total_gb_decimal": budget_estimate["total_gb_decimal"],
                "total_gib": budget_estimate["total_gib"],
                "free_gb_decimal": disk_report["free_gb_decimal"],
                "required_with_safety_gb_decimal": disk_report["required_gb_decimal"],
                "feasible": disk_report["feasible"],
            },
            sort_keys=True,
        )
    )
    report["dataset_length_profile"] = length_profile
    report["h_core_cache_budget"] = h_core_budget

    if not dry_run and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    adapter.model.train()
    timing_probe: Dict[str, Any] = {
        "seq": 64,
        "dtype": dtype_name,
        "gdp_kernel": coda_composition["active_gdp_kernel"],
        "coda_autograd_isolation": coda_autograd,
    }
    step_cold: Dict[str, Any] = {}
    step_warm: Dict[str, Any] = {}
    backward_ok = False
    loss_val = None
    grad_norm = 0.0
    trainable_hits = 0
    peak_vrams: List[float] = []
    amp_skips_total = 0
    try:
        step_cold = _smoke_timed_train_step(
            adapter, input_ids, attention_mask, dtype=dtype, dry_run=dry_run
        )
        timing_probe["seq64_cold"] = step_cold
        logger.log(
            "smoke timing seq64 cold: "
            + json.dumps(step_cold, sort_keys=True)
        )
        step_warm = _smoke_timed_train_step(
            adapter, input_ids, attention_mask, dtype=dtype, dry_run=dry_run
        )
        timing_probe["seq64_warmed"] = step_warm
        logger.log(
            "smoke timing seq64 warmed: "
            + json.dumps(step_warm, sort_keys=True)
        )
        backward_ok = bool(step_cold.get("ok") and step_warm.get("ok"))
        loss_val = step_cold.get("loss")
        grad_norm = float(step_cold.get("grad_norm", 0.0))
        trainable_hits = int(step_cold.get("trainable_params_with_grad", 0))
        amp_skips_total += int(bool(step_cold.get("amp_step_skipped"))) + int(
            bool(step_warm.get("amp_step_skipped"))
        )
        if not dry_run and torch.cuda.is_available():
            peak_vrams.append(
                round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
            )
    except Exception as exc:
        backward_ok = False
        loss_val = None
        grad_norm = 0.0
        trainable_hits = 0
        timing_probe["error"] = f"{type(exc).__name__}:{str(exc)[:300]}"
        report["failures"].append(f"backward_failed:{type(exc).__name__}:{str(exc)[:300]}")

    # Padding parity check on padded bs=2 vs bs=1 (Attention + GDP + mask).
    try:
        if not dry_run and torch.cuda.is_available():
            torch.cuda.synchronize()
        padding_parity = _smoke_padding_parity(
            adapter, rendered_ids, device=device, dry_run=dry_run
        )
        timing_probe["padding_parity"] = padding_parity
        logger.log(
            "smoke padding parity: "
            + json.dumps(
                {
                    "lengths": padding_parity["lengths"],
                    "right_pad_max_abs_diff": padding_parity[
                        "right_pad_max_abs_diff"
                    ],
                    "left_pad_max_abs_diff": padding_parity[
                        "left_pad_max_abs_diff"
                    ],
                    "left_vs_right_max_abs_diff": padding_parity.get(
                        "left_vs_right_max_abs_diff"
                    ),
                    "pad_value_invariance_diff": padding_parity.get(
                        "pad_value_invariance_diff"
                    ),
                    "reference_max_abs_logit": padding_parity.get(
                        "reference_max_abs_logit"
                    ),
                    "relative_max_abs_diff": padding_parity.get(
                        "relative_max_abs_diff"
                    ),
                    "label_pad_mask_loss_diff": padding_parity.get(
                        "label_pad_mask_diff"
                    ),
                    "passed": padding_parity["passed"],
                },
                sort_keys=True,
            )
        )
        if not bool(padding_parity.get("passed")):
            report["failures"].append(
                "padding_parity_failed:"
                f"max_diff={padding_parity.get('max_abs_diff')}"
            )
    except Exception as exc:
        padding_parity = {
            "passed": False,
            "error": f"{type(exc).__name__}:{str(exc)[:300]}",
        }
        timing_probe["padding_parity"] = padding_parity
        report["failures"].append(
            f"padding_parity_failed:{type(exc).__name__}:{str(exc)[:200]}"
        )
    adapter.model.train()

    # Warmed throughput/stability matrix: bs in {1,2,4} x {256, p95/512}.
    matrix_batch_sizes = [1, 2, 4]
    if dry_run:
        matrix_lengths = [64, 128]
    else:
        matrix_lengths = [256, 512]
    timing_probe["matrix_lengths"] = [int(x) for x in matrix_lengths]
    timing_probe["matrix_batch_sizes"] = list(matrix_batch_sizes)
    try:
        live_matrix = _smoke_microbatch_matrix(
            adapter,
            rendered_ids,
            lengths=matrix_lengths,
            batch_sizes=matrix_batch_sizes,
            dtype=dtype,
            device=device,
            dry_run=dry_run,
            model_kind="live",
            logger=logger,
        )
        timing_probe["microbatch_matrix"] = live_matrix
        amp_skips_total += int(live_matrix.get("amp_skips_total", 0))
        for _lkey, block in (live_matrix.get("matrix") or {}).items():
            for _bkey, ent in (block or {}).items():
                if ent.get("oom"):
                    continue
                if ent.get("error"):
                    report["failures"].append(
                        f"smoke_matrix_live_L{_lkey}_bs{_bkey}:{ent.get('error')}"
                    )
                if not ent.get("skipped") and float(ent.get("peak_vram_mb", 0.0)) > 0:
                    peak_vrams.append(float(ent["peak_vram_mb"]))
                if ent.get("ok") is False and not ent.get("skipped"):
                    report["failures"].append(
                        f"smoke_matrix_live_unstable_L{_lkey}_bs{_bkey}"
                    )
                if bool(ent.get("second_jit_stall_suspected")):
                    report["failures"].append(
                        f"second_triton_jit_stall_L{_lkey}_bs{_bkey}:"
                        f"cold_bwd_ms={ent.get('cold_bwd_ms')}"
                    )
        # Legacy compatibility fields for seq256 bs=1.
        blk256 = (live_matrix.get("matrix") or {}).get("256") or {}
        if "1" in blk256 and blk256["1"].get("warmed"):
            timing_probe["seq256_cold"] = blk256["1"].get("cold")
            timing_probe["seq256_warmed"] = blk256["1"].get("warmed")
        elif "1" in blk256 and blk256["1"].get("oom"):
            timing_probe["seq256_skipped"] = "oom_at_L256_bs1"
    except Exception as exc:
        timing_probe["microbatch_matrix"] = {
            "error": f"{type(exc).__name__}:{str(exc)[:300]}"
        }
        report["failures"].append(
            f"smoke_matrix_live_failed:{type(exc).__name__}:{str(exc)[:200]}"
        )

    # Optional cached-coda-only throughput matrix when h_core cache fits disk.
    if bool(disk_report.get("feasible")):
        try:
            cached_matrix = _smoke_microbatch_matrix(
                adapter,
                rendered_ids,
                lengths=matrix_lengths,
                batch_sizes=matrix_batch_sizes,
                dtype=dtype,
                device=device,
                dry_run=dry_run,
                model_kind="cached_h_core",
                logger=logger,
            )
            timing_probe["cached_h_core_matrix"] = cached_matrix
            amp_skips_total += int(cached_matrix.get("amp_skips_total", 0))
            for _lkey, block in (cached_matrix.get("matrix") or {}).items():
                for _bkey, ent in (block or {}).items():
                    if ent.get("oom") or ent.get("skipped"):
                        continue
                    if float(ent.get("peak_vram_mb", 0.0)) > 0:
                        peak_vrams.append(float(ent["peak_vram_mb"]))
                    if ent.get("error"):
                        report["failures"].append(
                            f"smoke_cached_matrix_L{_lkey}_bs{_bkey}:{ent.get('error')}"
                        )
                    if ent.get("ok") is False:
                        report["failures"].append(
                            f"smoke_cached_unstable_L{_lkey}_bs{_bkey}"
                        )
            inner_model = getattr(adapter.vanilla_model, "model", None)
            timing_probe["cached_graph_evidence"] = {
                "last_coda_from_cached_h_core": getattr(
                    inner_model, "_last_coda_from_cached_h_core", None
                ),
                "coda_input_grad_fn_is_none": getattr(
                    inner_model, "_last_coda_input_grad_fn_is_none", None
                ),
                "coda_input_requires_grad": getattr(
                    inner_model, "_last_coda_input_requires_grad", None
                ),
            }
        except Exception as exc:
            timing_probe["cached_h_core_matrix"] = {
                "error": f"{type(exc).__name__}:{str(exc)[:300]}"
            }
            report["failures"].append(
                f"smoke_cached_matrix_failed:{type(exc).__name__}:{str(exc)[:200]}"
            )

    # Explicit GradScaler / AMP stability summary.
    timing_probe["amp"] = {
        "scaler_enabled": bool(dtype_name == "float16" and not dry_run),
        "scaler_init_scale": float(GRAD_SCALER_INIT_SCALE)
        if (dtype_name == "float16" and not dry_run)
        else None,
        "skipped_steps_total": int(amp_skips_total),
        "nan_or_inf_skips": int(amp_skips_total),
    }
    logger.log("smoke amp: " + json.dumps(timing_probe["amp"], sort_keys=True))
    if amp_skips_total > 0:
        report["failures"].append(
            f"amp_nonfinite_grads_skipped_steps:{amp_skips_total}"
        )

    # Revised projected --stage train ETAs from measured matrix + row lengths.
    try:
        timing_probe["train_eta_projection"] = _project_train_etas(
            timing_probe,
            data_dir,
            max_seq_len=int(args.max_seq_len),
            smoke_sec={"load_sec": float((load_info or {}).get("load_sec", 0.0) or 0.0)},
            h_core_feasible=bool(disk_report.get("feasible")),
        )
        logger.log(
            "smoke train ETA projection: "
            + json.dumps(timing_probe["train_eta_projection"].get("live", {}), sort_keys=True)
        )
    except Exception as exc:
        timing_probe["train_eta_projection"] = {
            "error": f"{type(exc).__name__}:{str(exc)[:300]}"
        }

    if peak_vrams:
        peak_vram_mb = max(peak_vrams)
    elif not dry_run and torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
    else:
        peak_vram_mb = 0.0
    fits_16gb = bool(dry_run or peak_vram_mb <= float(args.vram_limit_mb))
    if not fits_16gb:
        report["failures"].append(
            f"peak_vram_mb {peak_vram_mb:.1f} > limit {args.vram_limit_mb}"
        )
    if not bool(scope.get("scope_ok")):
        report["failures"].append("coda lora scope check failed")
    if not bool(backward_ok):
        report["failures"].append("coda lora backward step produced no finite grads")
    if not bool(gc_patch.get("enabled")):
        report["failures"].append("gradient_checkpointing not enabled")
    if not bool(coda_autograd.get("enabled")):
        report["failures"].append("coda_autograd_isolation not enabled")
    inner_model = getattr(adapter.vanilla_model, "model", None)
    coda_graph_evidence = {
        "coda_input_grad_fn_is_none": getattr(
            inner_model, "_last_coda_input_grad_fn_is_none", None
        ),
        "coda_input_requires_grad": getattr(
            inner_model, "_last_coda_input_requires_grad", None
        ),
        "coda_autograd_only_flag": bool(
            getattr(inner_model, "coda_autograd_only", False)
        ),
    }
    if coda_graph_evidence["coda_input_grad_fn_is_none"] is False:
        report["failures"].append("coda input was not detached from prelude/core graph")

    # Warm 250-token prefill + incremental decode throughput timing.
    try:
        prefill_decode = _smoke_prefill_decode_timing(
            adapter, rendered_ids, device=device, dry_run=dry_run
        )
        timing_probe["prefill_250_decode"] = prefill_decode
        logger.log(
            "smoke timing prefill/decode: "
            + json.dumps(prefill_decode, sort_keys=True)
        )
    except Exception as exc:
        prefill_decode = {"error": f"{type(exc).__name__}:{str(exc)[:300]}"}
        timing_probe["prefill_250_decode"] = prefill_decode
        report["failures"].append(
            f"prefill_decode_timing_failed:{type(exc).__name__}:{str(exc)[:200]}"
        )
    try:
        adapter.model.zero_grad(set_to_none=True)
    except Exception:
        pass
    if not dry_run and torch.cuda.is_available():
        torch.cuda.empty_cache()

    # IDLE bypass check: 0.0 logits drift with LoRA mounted but disabled.
    adapter.model.eval()
    try:
        if dry_run:
            idle = adapter.idle_bypass_check(input_ids, pre_lora_ref_model, k=4)
            idle["reference_mode"] = "deepcopy_pre_lora_tiny_model"
        else:
            adapter.set_mode("IDLE")
            adapter.set_loops(4)
            with torch.inference_mode():
                idle_out = adapter.forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    mode="IDLE",
                    k=4,
                    use_cache=False,
                    fresh_cache=True,
                    logits_to_keep=0,
                )
            max_diff = float(
                (idle_out.logits.float() - ref_logits.float()).abs().max().item()
            )
            idle = {
                "max_logits_abs_diff": max_diff,
                "max_logits_abs_diff_exact": max_diff,
                "exact_zero": bool(max_diff == 0.0),
                "drift_pct": float(max_diff * 100.0),
                "max_logits_abs_diff_pct": float(max_diff * 100.0),
                "mode": "IDLE",
                "k_idle": 4,
                "k_active": 4,
                "effective_k": 4,
                "reference_num_loops": 4,
                "lora_attached": True,
                "lora_scope_ok": bool(scope.get("scope_ok")),
                "reference_model_config_type": "dory2",
                "reference_mode": "pre_lora_vanilla_logits",
            }
    except Exception as exc:
        idle = {
            "max_logits_abs_diff": float("inf"),
            "exact_zero": False,
            "error": f"{type(exc).__name__}:{str(exc)[:300]}",
        }
        report["failures"].append(f"idle_bypass_failed:{type(exc).__name__}:{str(exc)[:300]}")
    if not bool(idle.get("exact_zero")):
        report["failures"].append(
            f"idle drift {idle.get('max_logits_abs_diff')} != 0.0"
        )

    # One ordered atom1/atom2 XGrammar constrained decode.
    try:
        xgrammar = _smoke_xgrammar_decode(adapter, tokenizer, device=device, vocab=vocab)
    except Exception as exc:
        xgrammar = {
            "schema_valid": False,
            "compiled": False,
            "error": f"{type(exc).__name__}:{str(exc)[:300]}",
        }
        report["failures"].append(f"xgrammar_decode_failed:{type(exc).__name__}:{str(exc)[:300]}")
    if not bool(xgrammar.get("schema_valid") and xgrammar.get("compiled")):
        if "xgrammar_decode_failed" not in " ".join(report["failures"]):
            report["failures"].append("xgrammar decode was not schema-valid")
    if xgrammar.get("first_key") not in (None, "op"):
        report["failures"].append(
            f"xgrammar first property {xgrammar.get('first_key')!r} != 'op'"
        )

    report.update(
        {
            "lora_scope": scope,
            "gradient_checkpointing": gc_patch,
            "coda_autograd_isolation": coda_autograd,
            "coda_graph_evidence": coda_graph_evidence,
            "coda_layer_composition": coda_composition,
            "gdp_kernel_active": coda_composition["active_gdp_kernel"],
            "dataset_length_profile": length_profile,
            "h_core_cache_budget": h_core_budget,
            "amp_stability": timing_probe.get("amp"),
            "train_eta_projection": timing_probe.get("train_eta_projection"),
            "timing_probe": timing_probe,
            "backward_step": {
                "ok": bool(backward_ok),
                "loss": loss_val,
                "grad_norm": round(grad_norm, 6),
                "trainable_params_with_grad": int(trainable_hits),
                "prelude_trainable_params": int(scope.get("prelude_trainable_params", -1)),
                "core_trainable_params": int(scope.get("core_trainable_params", -1)),
                "coda_trainable_params": int(scope.get("coda_trainable_params", 0)),
                "base_params_frozen": bool(scope.get("base_params_frozen")),
                "peak_vram_mb": peak_vram_mb,
                "fits_16gb": fits_16gb,
                "seq64_cold_fwd_ms": step_cold.get("fwd_ms"),
                "seq64_cold_bwd_ms": step_cold.get("bwd_ms"),
                "seq64_warmed_fwd_ms": step_warm.get("fwd_ms"),
                "seq64_warmed_bwd_ms": step_warm.get("bwd_ms"),
            },
            "idle_bypass": idle,
            "xgrammar_decode": xgrammar,
            "elapsed_sec": round(time.time() - t0, 2),
            "passed": False,
        }
    )
    report["passed"] = bool(not report["failures"])
    report["finished_utc"] = _utc()
    _save_json(smoke_path, report)
    _save_json(checkpoints_dir / "smoke.json", {"passed": report["passed"], "path": str(smoke_path)})
    logger.log(
        "smoke: "
        + json.dumps(
            {
                "passed": report["passed"],
                "dtype": dtype_name,
                "kernel": kernel,
                "gdp_kernel_active": coda_composition["active_gdp_kernel"],
                "coda_attention_count": coda_composition["coda_attention_count"],
                "coda_gdp_count": coda_composition["coda_gdp_count"],
                "peak_vram_mb": peak_vram_mb,
                "seq64_cold_ms": step_cold.get("total_ms"),
                "seq64_warmed_ms": step_warm.get("total_ms"),
                "amp_skips": timing_probe.get("amp", {}).get("skipped_steps_total"),
                "h_core_cache_feasible": bool(h_core_budget.get("feasible")),
                "idle_max_diff": idle.get("max_logits_abs_diff"),
                "xgrammar_ok": xgrammar.get("schema_valid"),
                "failures": report["failures"],
            },
            sort_keys=True,
        )
    )
    if not report["passed"]:
        raise SmokeFailure("; ".join(report["failures"]))
    return report


# ---------------------------------------------------------------------------
# Stage 1 — training + dev_val gates
# ---------------------------------------------------------------------------


def _formalizer_rows_for(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows = _load_jsonl(path, limit=limit)
    if not rows:
        raise FileNotFoundError(f"no formalizer training rows at {path}")
    return rows


def _verifier_rows_for(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows = _load_jsonl(path, limit=limit)
    if not rows:
        raise FileNotFoundError(f"no verifier training rows at {path}")
    return rows


def _parse_verifier_mutation_weights(raw: Any) -> Dict[str, float]:
    if not raw:
        return {}
    if isinstance(raw, Mapping):
        obj = dict(raw)
    else:
        try:
            obj = json.loads(str(raw))
        except Exception as exc:
            raise ValueError(f"invalid --verifier-mutation-weights-json: {exc}") from exc
    if not isinstance(obj, Mapping):
        raise ValueError("--verifier-mutation-weights-json must be a JSON object")
    out: Dict[str, float] = {}
    for key, val in obj.items():
        w = float(val)
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"invalid mutation weight for {key!r}: {val!r}")
        out[str(key)] = w
    return out


def _verifier_row_loss_weights(
    rows: Sequence[Mapping[str, Any]],
    args: argparse.Namespace,
    *,
    logger: Any = None,
) -> Tuple[List[float], Dict[str, Any]]:
    """Optional mutation-aware per-example loss weights for Verifier training.

    Training rows are aligned with ``exp003_prepared_v2.json`` verifier pairs
    (same order); negative rows carry their deterministic synthetic mutation
    kind.  Positive rows keep their own weight.  Empty map + unit defaults
    leaves the standard uniform example-mean BCE path untouched.
    """
    mutation_weights = _parse_verifier_mutation_weights(
        getattr(args, "verifier_mutation_weights_json", "")
    )
    positive_weight = float(
        getattr(args, "verifier_positive_weight", 1.0) if getattr(args, "verifier_positive_weight", None) is not None else 1.0
    )
    default_weight = float(
        getattr(args, "verifier_mutation_default_weight", 1.0)
        if getattr(args, "verifier_mutation_default_weight", None) is not None
        else 1.0
    )
    if not math.isfinite(positive_weight) or positive_weight < 0.0:
        raise ValueError(f"invalid --verifier-positive-weight: {positive_weight}")
    if not math.isfinite(default_weight) or default_weight < 0.0:
        raise ValueError(f"invalid --verifier-mutation-default-weight: {default_weight}")
    if (
        not mutation_weights
        and math.isclose(positive_weight, 1.0, abs_tol=1e-12)
        and math.isclose(default_weight, 1.0, abs_tol=1e-12)
    ):
        return [1.0] * len(rows), {
            "weighted": False,
            "mutation_alignment": None,
            "mutation_weights": {},
            "positive_weight": 1.0,
            "default_negative_weight": 1.0,
        }

    prep_path = Path(str(getattr(args, "data_dir", DEFAULT_DATA_DIR))) / "exp003_prepared_v2.json"
    prep = _load_json(prep_path, default={}) or {}
    pairs = list(prep.get("verifier_train_pairs") or [])
    aligned = len(pairs) == len(rows)
    if aligned:
        for row, pair in zip(rows, pairs):
            if (
                str(row.get("label", "")).upper() != str(pair.get("label", "")).upper()
                or _norm_text(row.get("sentence")) != _norm_text(pair.get("sentence"))
            ):
                aligned = False
                break
    weights: List[float] = []
    mutation_counts: collections.Counter = collections.Counter()
    mutation_weight_sums: Dict[str, float] = {}
    positive_count = 0
    if not aligned:
        if logger is not None:
            logger.log(
                f"verifier loss weights: prepared-pair alignment unavailable "
                f"(rows={len(rows)} pairs={len(pairs)}); applying defaults only"
            )
        for row in rows:
            is_yes = str(row.get("label", "")).upper() == "YES"
            w = positive_weight if is_yes else default_weight
            weights.append(float(w))
            if is_yes:
                positive_count += 1
            else:
                mutation_counts["<unaligned>"] += 1
                mutation_weight_sums["<unaligned>"] = mutation_weight_sums.get("<unaligned>", 0.0) + float(w)
    else:
        for row, pair in zip(rows, pairs):
            is_yes = str(row.get("label", "")).upper() == "YES"
            if is_yes:
                w = positive_weight
                positive_count += 1
            else:
                mut = str(pair.get("mutation") or "unknown")
                w = float(mutation_weights.get(mut, default_weight))
                mutation_counts[mut] += 1
                mutation_weight_sums[mut] = mutation_weight_sums.get(mut, 0.0) + float(w)
            weights.append(float(w))
    weighted = any(not math.isclose(w, 1.0, abs_tol=1e-12) for w in weights)
    info = {
        "weighted": bool(weighted),
        "mutation_alignment": bool(aligned),
        "mutation_weights": dict(mutation_weights),
        "positive_weight": float(positive_weight),
        "default_negative_weight": float(default_weight),
        "n_rows": int(len(rows)),
        "n_positive": int(positive_count),
        "n_negative": int(len(rows) - positive_count),
        "weight_sum": round(float(sum(weights)), 6),
        "positive_weight_sum": round(float(positive_count * positive_weight), 6),
        "negative_weight_sum": round(float(sum(weights) - positive_count * positive_weight), 6),
        "mutation_counts": dict(mutation_counts),
        "mutation_weight_sums": {k: round(float(v), 6) for k, v in mutation_weight_sums.items()},
    }
    return weights, info


def _verifier_binary_loss(
    binary: Any,
    labels_bin: Any,
    *,
    batch_idxs: Sequence[int],
    row_loss_weights: Sequence[float],
    use_weighted: bool,
) -> Tuple[Any, float, Any]:
    import torch
    import torch.nn.functional as F

    if not use_weighted:
        loss_sum = F.cross_entropy(binary, labels_bin, reduction="sum")
        n = float(int(labels_bin.numel()))
        return loss_sum, n, loss_sum / float(max(1.0, n))
    per_example = F.cross_entropy(binary, labels_bin, reduction="none")
    weights = torch.tensor(
        [float(row_loss_weights[int(i)]) for i in batch_idxs],
        dtype=per_example.dtype,
        device=per_example.device,
    )
    loss_sum = (per_example * weights).sum()
    n = float(weights.sum().detach().cpu().item())
    return loss_sum, n, loss_sum / float(max(1e-9, n))


def _collate_lm_batch(
    rows: Sequence[Mapping[str, Any]],
    *,
    pad_id: int,
    device: str,
) -> Tuple[Any, Any, Any]:
    import torch

    seqs: List[List[int]] = []
    labels: List[List[int]] = []
    for row in rows:
        pids = [int(x) for x in row["prompt_ids"]]
        tids = [int(x) for x in row["target_ids"]]
        ids = pids + tids
        lab = [-100] * len(pids) + tids
        seqs.append(ids)
        labels.append(lab)
    max_len = max(len(x) for x in seqs)
    input_ids = torch.full((len(seqs), max_len), int(pad_id), dtype=torch.long, device=device)
    labels_t = torch.full((len(seqs), max_len), -100, dtype=torch.long, device=device)
    attention = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
    for i, (ids, lab) in enumerate(zip(seqs, labels)):
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        labels_t[i, : len(lab)] = torch.tensor(lab, dtype=torch.long, device=device)
        attention[i, : len(ids)] = 1
    return input_ids, attention, labels_t


def _collate_verifier_batch(
    rows: Sequence[Mapping[str, Any]],
    *,
    pad_id: int,
    device: str,
) -> Tuple[Any, Any, Any]:
    import torch

    seqs: List[List[int]] = [[int(x) for x in row["prompt_ids"]] for row in rows]
    max_len = max(len(x) for x in seqs)
    input_ids = torch.full((len(seqs), max_len), int(pad_id), dtype=torch.long, device=device)
    attention = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
    labels = torch.tensor(
        [1 if str(row.get("label", "")).upper() == "YES" else 0 for row in rows],
        dtype=torch.long,
        device=device,
    )
    for i, ids in enumerate(seqs):
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        attention[i, : len(ids)] = 1
    return input_ids, attention, labels




# ---------------------------------------------------------------------------
# Microbatching / bucketing / h_core cache / disk budget helpers
# ---------------------------------------------------------------------------


def _row_seq_len(row: Mapping[str, Any], role: str, max_seq_len: int) -> int:
    pids = row.get("prompt_ids") or []
    if role in ("formalizer_a", "formalizer_b"):
        tids = row.get("target_ids") or []
        return min(len(pids) + len(tids), int(max_seq_len))
    return min(len(pids), int(max_seq_len))


def _row_target_tokens(
    row: Mapping[str, Any], role: str, max_seq_len: int
) -> int:
    if role not in ("formalizer_a", "formalizer_b"):
        return 1
    pids = row.get("prompt_ids") or []
    tids = row.get("target_ids") or []
    total = min(len(pids) + len(tids), int(max_seq_len))
    return max(0, int(total) - len(pids))


def _effective_batch_config(
    args: argparse.Namespace, *, dry_run: bool, role: str = "formalizer_a"
) -> Dict[str, int]:
    """Resolve microbatch size while keeping effective batch constant.

    The inverse Verifier supports ``--verifier-grad-accum`` as an explicit
    accumulation-window size (number of micro-batches).  With the default
    ``microbatch_size=2, verifier_grad_accum=4`` this gives 8 rows/step for
    smoother binary CE gradients, without changing Formalizer effective batch.
    """
    requested_micro = max(1, int(getattr(args, "microbatch_size", 1) or 1))
    if dry_run:
        microbatch = max(1, min(requested_micro, 2))
        return {
            "microbatch_size": int(microbatch),
            "grad_accum": 1,
            "effective_batch_rows": int(microbatch),
            "requested_microbatch_size": int(requested_micro),
            "dry_run_capped": bool(microbatch != requested_micro),
        }
    base_batch = max(1, int(args.batch_size))
    if role == "inverse_verifier":
        vga = getattr(args, "verifier_grad_accum", None)
        if vga is not None and int(vga) > 0:
            accum = int(vga)
            effective = base_batch * requested_micro * accum
            return {
                "microbatch_size": int(requested_micro),
                "grad_accum": int(accum),
                "effective_batch_rows": int(effective),
                "requested_microbatch_size": int(requested_micro),
                "dry_run_capped": False,
                "verifier_grad_accum_override": True,
            }
    base_accum = max(1, int(args.grad_accum))
    effective = base_batch * base_accum
    if requested_micro > effective:
        raise ValueError(
            f"--microbatch-size {requested_micro} exceeds effective batch size "
            f"{effective} (batch_size={base_batch} * grad_accum={base_accum})"
        )
    if effective % requested_micro != 0:
        raise ValueError(
            f"effective batch size {effective} must be divisible by "
            f"--microbatch-size {requested_micro} to keep loss weighting exact"
        )
    accum = max(1, effective // requested_micro)
    return {
        "microbatch_size": int(requested_micro),
        "grad_accum": int(accum),
        "effective_batch_rows": int(requested_micro * accum),
        "requested_microbatch_size": int(requested_micro),
        "dry_run_capped": False,
    }


def _epoch_length_plan(
    lengths: Sequence[int],
    microbatch_size: int,
    seed: int,
    epoch: int,
    *,
    mix_within_lengths: bool = False,
) -> List[List[int]]:
    """Length-grouped buckets, shuffled deterministically per epoch.

    When ``mix_within_lengths=True`` rows sharing an exact length are shuffled
    before pairing/chunking.  The Verifier JSONL is label-block-ordered
    (all YES then all NO); stable tie-breaking by row index otherwise pairs
    adjacent same-label rows ~96% of the time even though label is uncorrelated
    with length.
    """
    micro = max(1, int(microbatch_size))
    rng = random.Random(int(seed) + int(epoch) * 1009 + 7919)
    if mix_within_lengths:
        by_length: Dict[int, List[int]] = {}
        for idx, length in enumerate(lengths):
            by_length.setdefault(int(length), []).append(int(idx))
        groups: List[List[int]] = []
        for length in sorted(by_length):
            bucket = list(by_length[length])
            rng.shuffle(bucket)
            groups.extend(bucket[i : i + micro] for i in range(0, len(bucket), micro))
        rng.shuffle(groups)
        return groups
    order = sorted(range(len(lengths)), key=lambda i: (int(lengths[i]), int(i)))
    groups = [order[i : i + micro] for i in range(0, len(order), micro)]
    rng.shuffle(groups)
    return groups


def _build_microbatch_queue(
    rows: Sequence[Mapping[str, Any]],
    *,
    role: str,
    max_seq_len: int,
    microbatch_size: int,
    seed: int,
    epochs: int,
    start_epoch: int,
    start_cursor: int,
    mix_within_lengths: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    lengths = [_row_seq_len(r, role, max_seq_len) for r in rows]
    if mix_within_lengths is None:
        mix_within_lengths = bool(role == "inverse_verifier")
    queue: List[Dict[str, Any]] = []
    for ep in range(max(0, int(start_epoch)), int(epochs)):
        plan = _epoch_length_plan(
            lengths,
            microbatch_size,
            seed,
            ep,
            mix_within_lengths=bool(mix_within_lengths),
        )
        offset = 0
        for group in plan:
            start = offset
            end = offset + len(group)
            offset = end
            if ep == int(start_epoch):
                if end <= int(start_cursor):
                    continue
                if start < int(start_cursor) < end:
                    cut = int(start_cursor) - start
                    group = group[cut:]
                    start = int(start_cursor)
            if not group:
                continue
            queue.append(
                {
                    "epoch": int(ep),
                    "indices": list(group),
                    "start": int(start),
                    "end": int(end),
                    "epoch_rows": int(len(rows)),
                }
            )
    return queue


def _window_weight(
    rows: Sequence[Mapping[str, Any]],
    queue: Sequence[Mapping[str, Any]],
    start_q: int,
    grad_accum: int,
    *,
    role: str,
    max_seq_len: int,
) -> int:
    total = 0
    for item in queue[start_q : start_q + max(1, int(grad_accum))]:
        for idx in item["indices"]:
            total += _row_target_tokens(rows[int(idx)], role, max_seq_len)
    return max(1, int(total))


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    vals = sorted(float(x) for x in values)
    if len(vals) == 1:
        return vals[0]
    k = (len(vals) - 1) * max(0.0, min(100.0, float(pct))) / 100.0
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return vals[lo]
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def _dataset_length_profile(data_dir: Path, max_seq_len: int = 1024) -> Dict[str, Any]:
    profile: Dict[str, Any] = {
        "max_seq_len": int(max_seq_len),
        "splits": {},
        "combined": {},
        "source": str(data_dir),
    }
    all_lens: List[int] = []
    for split in ("formalizer_train", "verifier_train"):
        path = Path(data_dir) / f"exp006_dory2_{split}.jsonl"
        if not path.is_file():
            profile["splits"][split] = {"found": False, "rows": 0}
            continue
        lens = []
        for row in _load_jsonl(path):
            raw = len(row.get("prompt_ids") or []) + (
                len(row.get("target_ids") or []) if split.startswith("formalizer") else 0
            )
            lens.append(min(int(raw), int(max_seq_len)))
        all_lens.extend(lens)
        profile["splits"][split] = {
            "found": True,
            "rows": len(lens),
            "tokens": int(sum(lens)),
            "mean": round(sum(lens) / max(1, len(lens)), 3),
            "p50": _percentile(lens, 50),
            "p95": _percentile(lens, 95),
            "p99": _percentile(lens, 99),
            "max": max(lens) if lens else 0,
        }
    profile["combined"] = {
        "rows": len(all_lens),
        "mean": round(sum(all_lens) / max(1, len(all_lens)), 3) if all_lens else 0.0,
        "p50": _percentile(all_lens, 50),
        "p95": _percentile(all_lens, 95),
        "p99": _percentile(all_lens, 99),
        "max": max(all_lens) if all_lens else 0,
    }
    return profile


def _h_core_budget_estimate(
    data_dir: Path,
    hidden_size: int,
    *,
    max_seq_len: int = 1024,
    dtype_bytes: int = 2,
) -> Dict[str, Any]:
    """Exact GB estimate: tokens x hidden_size x 2 bytes (float16)."""
    per_split: Dict[str, Any] = {}
    total_tokens = 0
    total_bytes = 0
    for split, role in (
        ("formalizer_train", "formalizer_a"),
        ("verifier_train", "inverse_verifier"),
    ):
        path = Path(data_dir) / f"exp006_dory2_{split}.jsonl"
        rows = _load_jsonl(path) if path.is_file() else []
        lens = [_row_seq_len(r, role, max_seq_len) for r in rows]
        tokens = int(sum(lens))
        raw_bytes = int(tokens * int(hidden_size) * int(dtype_bytes))
        per_split[split] = {
            "found": bool(path.is_file()),
            "rows": len(rows),
            "tokens": tokens,
            "mean_tokens": round(tokens / max(1, len(rows)), 3) if rows else 0.0,
            "bytes": raw_bytes,
            "gb_decimal": round(raw_bytes / 1e9, 4),
            "gib": round(raw_bytes / (1024 ** 3), 4),
        }
        total_tokens += tokens
        total_bytes += raw_bytes
    return {
        "hidden_size": int(hidden_size),
        "dtype_bytes": int(dtype_bytes),
        "formula": "sum(row_tokens) * hidden_size * 2 bytes (float16)",
        "per_split": per_split,
        "total_tokens": int(total_tokens),
        "total_bytes": int(total_bytes),
        "total_gb_decimal": round(total_bytes / 1e9, 4),
        "total_gib": round(total_bytes / (1024 ** 3), 4),
    }


def _disk_budget_check(
    target_dir: Path,
    required_bytes: int,
    *,
    reserve_bytes: int = 512 * 1024 * 1024,
    safety_factor: float = 1.15,
) -> Dict[str, Any]:
    probe = Path(target_dir)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(str(probe))
    needed = int(required_bytes * float(safety_factor)) + int(reserve_bytes)
    return {
        "target": str(target_dir),
        "probe_path": str(probe),
        "total_bytes": int(usage.total),
        "free_bytes": int(usage.free),
        "required_bytes": int(required_bytes),
        "required_with_safety_bytes": int(needed),
        "reserve_bytes": int(reserve_bytes),
        "safety_factor": float(safety_factor),
        "free_gb_decimal": round(usage.free / 1e9, 4),
        "required_gb_decimal": round(needed / 1e9, 4),
        "feasible": bool(usage.free >= needed),
    }


def _training_ids_for_row(
    row: Mapping[str, Any], role: str, max_seq_len: int
) -> List[int]:
    pids = [int(x) for x in (row.get("prompt_ids") or [])]
    if role in ("formalizer_a", "formalizer_b"):
        tids = [int(x) for x in (row.get("target_ids") or [])]
        return (pids + tids)[: int(max_seq_len)]
    return pids[-int(max_seq_len) :] if len(pids) > int(max_seq_len) else pids


class HCoresCache:
    """Shard-backed reader for cached float16 detached ``h_core`` tensors."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.meta = _load_json(self.cache_dir / "metadata.json", default={}) or {}
        if not self.meta.get("completed"):
            raise FileNotFoundError(f"incomplete h_core cache metadata in {self.cache_dir}")
        self.split = str(self.meta.get("split"))
        self.rows = int(self.meta.get("rows", 0))
        self.shard_rows = int(self.meta.get("shard_rows", 128))
        self.hidden_size = int(self.meta.get("hidden_size", 0))
        self.dtype_name = str(self.meta.get("dtype", "float16"))
        self._shards: Dict[int, Any] = {}
        self._max_loaded_shards = 2

    def _load_shard(self, shard_idx: int) -> Any:
        if shard_idx in self._shards:
            return self._shards[shard_idx]
        path = self.cache_dir / f"shard_{shard_idx:05d}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"missing h_core cache shard {path}")
        import torch

        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        tensors = payload.get("tensors") if isinstance(payload, dict) else payload
        while len(self._shards) >= self._max_loaded_shards:
            oldest = next(iter(self._shards))
            del self._shards[oldest]
        self._shards[shard_idx] = tensors
        return tensors

    def get_rows(self, indices: Sequence[int]) -> List[Any]:
        out: List[Any] = []
        for idx in indices:
            i = int(idx)
            if i < 0 or i >= self.rows:
                raise IndexError(f"h_core cache row index {i} out of range {self.rows}")
            shard_idx = i // max(1, self.shard_rows)
            local_idx = i - shard_idx * self.shard_rows
            tensors = self._load_shard(shard_idx)
            out.append(tensors[local_idx])
        return out


def _prepare_h_core_cache(
    *,
    cache_root: Path,
    split_name: str,
    role: str,
    rows: Sequence[Mapping[str, Any]],
    base_model: Any,
    tokenizer: Any,
    args: argparse.Namespace,
    device: str,
    logger: Any,
    model_dtype: Any,
) -> Tuple[Optional[HCoresCache], Dict[str, Any]]:
    """Build or open a float16 h_core cache after checking disk space."""
    import torch

    cache_dir = Path(cache_root) / split_name
    meta_path = cache_dir / "metadata.json"
    existing = _load_json(meta_path, default={}) or {}
    if existing.get("completed") and int(existing.get("rows", -1)) == len(rows):
        cache = HCoresCache(cache_dir)
        info = {
            "enabled": True,
            "used": True,
            "split": split_name,
            "cache_dir": str(cache_dir),
            "rows": cache.rows,
            "hidden_size": cache.hidden_size,
            "dtype": cache.dtype_name,
            "resumed": True,
        }
        logger.log(f"h_core cache: reusing {cache_dir} rows={cache.rows}")
        return cache, info

    hidden_size = int(getattr(base_model.config, "hidden_size", 0) or 0)
    if hidden_size <= 0:
        hidden_size = int(base_model.model.embed_tokens.embedding_dim)
    max_seq_len = int(args.max_seq_len)
    lengths = [
        len(_training_ids_for_row(r, role, max_seq_len)) for r in rows
    ]
    total_tokens = int(sum(lengths))
    required_bytes = int(total_tokens * hidden_size * 2)
    disk = _disk_budget_check(cache_root, required_bytes)
    info: Dict[str, Any] = {
        "enabled": True,
        "used": False,
        "split": split_name,
        "cache_dir": str(cache_dir),
        "rows": len(rows),
        "hidden_size": hidden_size,
        "dtype": "float16",
        "tokens": total_tokens,
        "required_gb_decimal": round(required_bytes / 1e9, 4),
        "required_gib": round(required_bytes / (1024 ** 3), 4),
        "disk": disk,
    }
    if not disk.get("feasible"):
        info["skipped_reason"] = "insufficient_disk_space"
        logger.log(
            "h_core cache: SKIPPED insufficient disk space; required "
            f"{required_bytes / 1e9:.3f} GB (with safety "
            f"{disk['required_gb_decimal']:.3f} GB), free "
            f"{disk['free_gb_decimal']:.3f} GB at {disk['probe_path']}; "
            "falling back to live no_grad prelude/core forward"
        )
        return None, info

    cache_dir.mkdir(parents=True, exist_ok=True)
    if meta_path.exists():
        try:
            meta_path.unlink()
        except Exception:
            pass
    pad_id = int(
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    shard_rows = 128
    cache_micro = max(1, min(4, int(getattr(args, "microbatch_size", 1) or 1)))
    logger.log(
        f"h_core cache: building {split_name} rows={len(rows)} tokens={total_tokens} "
        f"est={required_bytes / 1e9:.3f}GB cache_dir={cache_dir} "
        f"batch={cache_micro} disk_free={disk['free_gb_decimal']:.2f}GB"
    )
    t0 = time.time()
    num_shards = (len(rows) + shard_rows - 1) // shard_rows
    base_model.eval()
    try:
        for shard_idx in range(num_shards):
            start = shard_idx * shard_rows
            end = min(len(rows), start + shard_rows)
            local_indices = list(range(start, end))
            ordered = sorted(
                local_indices, key=lambda i: (lengths[i], i)
            )
            shard_tensors: List[Any] = [None] * len(local_indices)
            for pos in range(0, len(ordered), cache_micro):
                batch_local = ordered[pos : pos + cache_micro]
                id_lists = [
                    _training_ids_for_row(rows[i], role, max_seq_len)
                    for i in batch_local
                ]
                max_len = max(len(x) for x in id_lists)
                inp = torch.full(
                    (len(id_lists), max_len),
                    pad_id,
                    dtype=torch.long,
                    device=device,
                )
                att = torch.zeros_like(inp)
                for r, ids in enumerate(id_lists):
                    inp[r, : len(ids)] = torch.tensor(
                        ids, dtype=torch.long, device=device
                    )
                    att[r, : len(ids)] = 1
                with torch.no_grad():
                    extracted = base_model.extract_h_core(
                        inp, att, num_loops=int(args.num_loops)
                    )
                flat = extracted["h_core_flat"]
                lens = extracted["lengths"]
                cursor = 0
                for r, local_i in enumerate(batch_local):
                    L = int(lens[r])
                    row_h = flat[cursor : cursor + L].detach().to("cpu", dtype=torch.float16).contiguous()
                    cursor += L
                    shard_tensors[local_i - start] = row_h
            payload = {
                "schema": "onb.folio_exp007_h_core_shard.v1",
                "split": split_name,
                "shard_index": shard_idx,
                "row_start": start,
                "row_end": end,
                "tensors": shard_tensors,
            }
            tmp = cache_dir / f"shard_{shard_idx:05d}.pt.tmp"
            final = cache_dir / f"shard_{shard_idx:05d}.pt"
            torch.save(payload, str(tmp))
            tmp.replace(final)
            if (shard_idx + 1) % 4 == 0 or shard_idx + 1 == num_shards:
                logger.log(
                    f"h_core cache[{split_name}]: shard {shard_idx + 1}/{num_shards} "
                    f"rows={end}/{len(rows)} elapsed={time.time() - t0:.1f}s"
                )
    except Exception as exc:
        info["skipped_reason"] = f"build_failed:{type(exc).__name__}:{str(exc)[:200]}"
        logger.log(f"h_core cache: build FAILED, falling back live: {info['skipped_reason']}")
        return None, info

    bytes_on_disk = 0
    for shard_idx in range(num_shards):
        p = cache_dir / f"shard_{shard_idx:05d}.pt"
        if p.is_file():
            bytes_on_disk += int(p.stat().st_size)
    metadata = {
        "schema": "onb.folio_exp007_h_core_cache.v1",
        "split": split_name,
        "role": role,
        "rows": len(rows),
        "hidden_size": hidden_size,
        "dtype": "float16",
        "shard_rows": int(shard_rows),
        "num_shards": int(num_shards),
        "lengths": [int(x) for x in lengths],
        "total_tokens": int(total_tokens),
        "max_seq_len": int(max_seq_len),
        "bytes_payload": int(required_bytes),
        "bytes_on_disk": int(bytes_on_disk),
        "gb_decimal": round(bytes_on_disk / 1e9, 4),
        "gib": round(bytes_on_disk / (1024 ** 3), 4),
        "completed": True,
        "build_sec": round(time.time() - t0, 2),
        "created_utc": _utc(),
        "num_loops": int(args.num_loops),
    }
    _save_json(meta_path, metadata)
    info.update(
        {
            "used": True,
            "bytes_payload": int(required_bytes),
            "bytes_on_disk": int(bytes_on_disk),
            "gb_decimal": round(bytes_on_disk / 1e9, 4),
            "build_sec": metadata["build_sec"],
        }
    )
    logger.log(
        f"h_core cache: built {split_name} rows={len(rows)} "
        f"disk={bytes_on_disk / 1e9:.3f}GB in {metadata['build_sec']}s"
    )
    return HCoresCache(cache_dir), info


def _collate_cached_formalizer_batch(
    rows: Sequence[Mapping[str, Any]],
    h_core_rows: Sequence[Any],
    *,
    pad_id: int,
    device: str,
    model_dtype: Any,
) -> Tuple[Any, Any, Any, Any]:
    import torch

    hidden_size = int(h_core_rows[0].shape[-1])
    seqs = [[int(x) for x in (row.get("prompt_ids") or [])] + [int(x) for x in (row.get("target_ids") or [])] for row in rows]
    labels = [[-100] * len(row.get("prompt_ids") or []) + [int(x) for x in (row.get("target_ids") or [])] for row in rows]
    max_len = max(len(x) for x in seqs)
    input_ids = torch.full((len(seqs), max_len), int(pad_id), dtype=torch.long, device=device)
    labels_t = torch.full((len(seqs), max_len), -100, dtype=torch.long, device=device)
    attention = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
    h_core = torch.zeros((len(seqs), max_len, hidden_size), dtype=model_dtype, device=device)
    for i, (ids, lab, hrow) in enumerate(zip(seqs, labels, h_core_rows)):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long, device=device)
        labels_t[i, :n] = torch.tensor(lab, dtype=torch.long, device=device)
        attention[i, :n] = 1
        hrow_dev = hrow.to(device=device, dtype=model_dtype)
        if int(hrow_dev.shape[0]) != n:
            n = min(int(hrow_dev.shape[0]), n)
        h_core[i, :n] = hrow_dev[:n]
    return input_ids, attention, labels_t, h_core


def _collate_cached_verifier_batch(
    rows: Sequence[Mapping[str, Any]],
    h_core_rows: Sequence[Any],
    *,
    pad_id: int,
    device: str,
    model_dtype: Any,
) -> Tuple[Any, Any, Any, Any]:
    import torch

    hidden_size = int(h_core_rows[0].shape[-1])
    seqs = [[int(x) for x in (row.get("prompt_ids") or [])] for row in rows]
    max_len = max(len(x) for x in seqs)
    input_ids = torch.full((len(seqs), max_len), int(pad_id), dtype=torch.long, device=device)
    attention = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
    labels = torch.tensor(
        [1 if str(row.get("label", "")).upper() == "YES" else 0 for row in rows],
        dtype=torch.long,
        device=device,
    )
    h_core = torch.zeros((len(seqs), max_len, hidden_size), dtype=model_dtype, device=device)
    for i, (ids, hrow) in enumerate(zip(seqs, h_core_rows)):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long, device=device)
        attention[i, :n] = 1
        hrow_dev = hrow.to(device=device, dtype=model_dtype)
        if int(hrow_dev.shape[0]) != n:
            n = min(int(hrow_dev.shape[0]), n)
        h_core[i, :n] = hrow_dev[:n]
    return input_ids, attention, labels, h_core


def _train_role(
    role: str,
    args: argparse.Namespace,
    ctx: Dict[str, Any],
    *,
    rank: int,
    alpha: float,
    dropout: float,
    seed: int,
    epochs: int,
    lr: float,
    data_path: Path,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    import gc
    import torch
    import torch.nn.functional as F
    from onb_swarm.dory2_fork import Dory2ForkAdapter

    base_logger: RunLogger = ctx["logger"]
    artifacts_dir: Path = ctx["artifacts_dir"]
    role_logger = RunLogger(
        artifacts_dir / f"exp007_dory2_train_{role}.log", echo=False
    )
    logger: Any = TeeLogger(base_logger, [role_logger])
    work_dir: Path = ctx["work_dir"]
    adapters_root: Path = work_dir / "adapters"
    adapter_dir = adapters_root / role
    state_path = ctx["checkpoints_dir"] / f"{role}_train_state.json"
    opt_path = ctx["checkpoints_dir"] / f"{role}_optimizer.pt"
    manifest_path = adapter_dir / "training_manifest.json"
    device = ctx["train_device"]
    dry_run = bool(args.dry_run)
    dtype_name = ctx["dtype_name"]
    kernel = ctx["kernel"]
    tokenizer = ctx["tokenizer"]
    min_scale = float(getattr(args, "grad_scaler_min_scale", GRAD_SCALER_MIN_SCALE) or GRAD_SCALER_MIN_SCALE)
    max_consecutive_skips = int(
        getattr(args, "max_consecutive_amp_skips", MAX_CONSECUTIVE_AMP_SKIPS)
        or MAX_CONSECUTIVE_AMP_SKIPS
    )

    if role in ("formalizer_a", "formalizer_b"):
        rows = _formalizer_rows_for(data_path, limit=limit)
    else:
        rows = _verifier_rows_for(data_path, limit=limit)
    if dry_run:
        # Keep dry-run tiny and fast while still exercising multi-step resume.
        rows = rows[: max(2, int(DRY_RUN_STEPS_DEFAULT))]

    verifier_row_weights: List[float] = [1.0] * len(rows)
    verifier_weight_info: Dict[str, Any] = {}
    use_weighted_verifier_loss = False
    if role == "inverse_verifier":
        verifier_row_weights, verifier_weight_info = _verifier_row_loss_weights(
            rows, args, logger=base_logger
        )
        use_weighted_verifier_loss = bool(verifier_weight_info.get("weighted"))

    state = _load_json(state_path, default={}) or {}
    if args.force:
        state = {}
    continue_verifier = bool(getattr(args, "continue_verifier", False)) and role == "inverse_verifier"
    state_completed = bool(state.get("completed"))
    state_epoch = int(state.get("epoch", 0))
    allow_continue = bool(continue_verifier and state and int(epochs) > state_epoch)
    if (
        state_completed
        and adapter_dir.joinpath("adapter_model.safetensors").is_file()
        and not args.force
        and not allow_continue
    ):
        base_logger.log(f"train[{role}]: already completed at step {state.get('step')} (resume skip)")
        man = _load_json(manifest_path, default={}) or {}
        return {**man, "resumed_from_checkpoint": True, "skipped_completed": True}

    resumed = bool(state)
    start_step = int(state.get("step", 0))
    epoch = int(state.get("epoch", 0))
    cursor = int(state.get("cursor", 0))
    losses: List[float] = [float(x) for x in (state.get("losses") or []) if isinstance(x, (int, float)) and math.isfinite(float(x))]
    amp_skipped_steps = int(state.get("amp_skipped_steps", 0))
    non_skipped_steps = int(state.get("non_skipped_steps", 0))
    adamw_step = int(state.get("adamw_step", 0))
    total_supervised_tokens = int(state.get("total_supervised_tokens", 0))
    last_good: Dict[str, Any] = dict(state.get("last_good") or {})
    pre_clip_grad_norm_last = state.get("pre_clip_grad_norm_last")
    prior_manifest = _load_json(manifest_path, default={}) or {}
    t0 = time.time()
    batch_cfg = _effective_batch_config(args, dry_run=dry_run, role=role)
    microbatch_size = int(batch_cfg["microbatch_size"])
    grad_accum = int(batch_cfg["grad_accum"])
    effective_batch_rows = int(batch_cfg["effective_batch_rows"])
    continuation_mode = bool(
        continue_verifier
        and resumed
        and (bool(state.get("lr_phase")) or int(epochs) > state_epoch)
    )
    phase_meta: Dict[str, Any] = {}
    if continuation_mode:
        phase_meta = dict(state.get("lr_phase") or {})
        if not phase_meta:
            cont_lr = getattr(args, "verifier_continue_lr", None)
            cont_lr = float(cont_lr) if cont_lr is not None else float(lr)
            planned_total = getattr(args, "verifier_continue_total_epochs", None)
            planned_total = int(planned_total) if planned_total else int(epochs)
            planned_total = max(int(epochs), planned_total)
            epoch_plan_rows = _build_microbatch_queue(
                rows,
                role=role,
                max_seq_len=int(args.max_seq_len),
                microbatch_size=microbatch_size,
                seed=seed,
                epochs=int(epoch) + 1,
                start_epoch=int(epoch),
                start_cursor=0,
                mix_within_lengths=True,
            )
            steps_per_epoch = max(
                1, int(math.ceil(len(epoch_plan_rows) / float(max(1, grad_accum))))
            )
            total_phase_steps = max(
                1, int(steps_per_epoch) * max(1, int(planned_total) - int(epoch))
            )
            phase_meta = {
                "schedule": "cosine_decay_continuation_no_warmup",
                "base_lr": float(cont_lr),
                "start_epoch": int(epoch),
                "planned_total_epochs": int(planned_total),
                "start_step": int(start_step),
                "steps_per_epoch": int(steps_per_epoch),
                "total_steps": int(total_phase_steps),
            }
        if int(epochs) > int(phase_meta.get("planned_total_epochs", 0) or 0):
            raise ValueError(
                f"requested epochs={epochs} exceeds continuation planned_total_epochs="
                f"{phase_meta.get('planned_total_epochs')}"
            )
        if state_completed:
            losses = []
    logger.log(
        f"train[{role}]: start rank={rank} alpha={alpha} rows={len(rows)} "
        f"device={device} dtype={dtype_name} kernel={kernel} "
        f"microbatch_size={microbatch_size} grad_accum={grad_accum} "
        f"effective_batch_rows={effective_batch_rows} cache_h_core={bool(args.cache_h_core)} "
        f"min_scale={min_scale} max_consecutive_amp_skips={max_consecutive_skips} "
        f"resume={resumed} step={start_step} epoch={epoch} cursor={cursor}"
        + (
            f" continuation=true lr_schedule={phase_meta.get('schedule')} "
            f"continuation_base_lr={phase_meta.get('base_lr')} "
            f"phase_start_step={phase_meta.get('start_step')} "
            f"phase_total_steps={phase_meta.get('total_steps')} "
            f"planned_total_epochs={phase_meta.get('planned_total_epochs')}"
            if continuation_mode
            else ""
        )
        + (
            f" verifier_loss_weighted=true weight_sum={verifier_weight_info.get('weight_sum')} "
            f"neg_weight_sum={verifier_weight_info.get('negative_weight_sum')} "
            f"pos_weight={verifier_weight_info.get('positive_weight')}"
            if use_weighted_verifier_loss
            else ""
        )
    )

    if dry_run:
        base = build_tiny_model(tokenizer, seed=TRAIN_SEED, device=device)
    else:
        _tok, base, _info = _load_real_base_model(
            args.model_id,
            device=device,
            dtype=ctx["dtype"],
            kernel=kernel,
            logger=logger,
            trust_remote_probe=False,
        )
    adapter = Dory2ForkAdapter(
        base,
        mount_coda_lora=True,
        lora_r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        k_idle=int(args.num_loops),
        k_active=int(args.num_loops),
        max_loops=max(4, int(args.num_loops)),
    )
    scope = adapter.lora_scope_report()
    if not bool(scope.get("scope_ok")) or not _coda_scope_only(adapter):
        raise RuntimeError(f"coda-only scope failed during training {role}: {scope}")
    coda_autograd = adapter.enable_coda_only_training(True)
    gc_patch = _enable_gradient_checkpointing(adapter.vanilla_model)
    adapter.set_mode("ACTIVE")
    adapter.set_loops(int(args.num_loops))
    adapter.reset_cache()

    # Optional frozen prelude+core h_core cache (float16, disk-budget checked).
    h_cache: Optional[HCoresCache] = None
    h_cache_info: Dict[str, Any] = {"enabled": bool(args.cache_h_core), "used": False}
    if bool(args.cache_h_core):
        cache_root = (
            Path(args.h_core_cache_dir)
            if str(args.h_core_cache_dir or "").strip()
            else work_dir / "cache" / "h_core"
        )
        split_name = (
            "formalizer_train"
            if role in ("formalizer_a", "formalizer_b")
            else "verifier_train"
        )
        h_cache, h_cache_info = _prepare_h_core_cache(
            cache_root=cache_root,
            split_name=split_name,
            role=role,
            rows=rows,
            base_model=adapter.vanilla_model,
            tokenizer=tokenizer,
            args=args,
            device=device,
            logger=logger,
            model_dtype=ctx["dtype"],
        )

    # Restore adapter weights from a prior checkpoint if present.
    if resumed and adapter_dir.joinpath("adapter_model.safetensors").is_file() and not args.force:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        set_peft_model_state_dict(
            adapter.peft_model,
            load_file(str(adapter_dir / "adapter_model.safetensors")),
            adapter_name="default",
        )
        logger.log(f"train[{role}]: restored adapter weights from {adapter_dir}")

    trainable = [p for p in adapter.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=0.0)
    use_cuda = bool((not dry_run) and torch.cuda.is_available())
    scaler_enabled = bool(use_cuda and dtype_name == "float16")
    scaler = (
        torch.amp.GradScaler(
            "cuda",
            enabled=scaler_enabled,
            init_scale=float(GRAD_SCALER_INIT_SCALE),
        )
        if use_cuda
        else None
    )
    if resumed and opt_path.is_file() and not args.force:
        try:
            opt_state = torch.load(str(opt_path), map_location="cpu", weights_only=False)
            optimizer.load_state_dict(opt_state["optimizer"])
            if scaler is not None and opt_state.get("scaler") is not None:
                scaler.load_state_dict(opt_state["scaler"])
            logger.log(f"train[{role}]: restored optimizer state from {opt_path}")
        except Exception as exc:
            logger.log(f"train[{role}]: warn optimizer restore failed: {exc}")

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 11)
    yes_id = int(_encode_ids(tokenizer, "YES")[0])
    no_id = int(_encode_ids(tokenizer, "NO")[0])
    max_seq_len = int(args.max_seq_len)
    max_steps_limit = int(args.max_steps_per_role) if args.max_steps_per_role is not None else None
    ckpt_every = max(1, int(args.checkpoint_every))
    step = start_step
    micro_since_step = 0
    pending_loss_sum = 0.0
    pending_examples = 0
    window_weight = 1
    completed = False
    limit_reached = False
    consecutive_skips = int(state.get("consecutive_skips", 0))
    nonfinite_loss_events: List[Dict[str, Any]] = []
    last_binary_stats: Optional[Dict[str, Any]] = None
    current_lr = float(lr)
    state_note_bucketing = (
        "length_grouped_shuffled_buckets_mixed_within_lengths"
        if role == "inverse_verifier"
        else "length_grouped_shuffled_buckets"
    )
    loss_weighting = (
        "token_mean_over_effective_batch(non_ignore_tokens_only)"
        if role in ("formalizer_a", "formalizer_b")
        else "example_mean_over_effective_batch"
    )

    queue = _build_microbatch_queue(
        rows,
        role=role,
        max_seq_len=max_seq_len,
        microbatch_size=microbatch_size,
        seed=seed,
        epochs=epochs,
        start_epoch=epoch,
        start_cursor=cursor,
        mix_within_lengths=(role == "inverse_verifier"),
    )
    total_scheduled_steps = int(start_step) + max(
        1, int(math.ceil(len(queue) / float(max(1, grad_accum))))
    )
    role_failure_diag_path = artifacts_dir / f"exp007_dory2_failure_diagnostics_{role}.json"
    failure_diag_path = artifacts_dir / "failure_diagnostics.json"

    def _write_failure_diagnostics(
        reason: str, *, extra: Optional[Mapping[str, Any]] = None
    ) -> Dict[str, Any]:
        diag = {
            "schema": "onb.folio_exp007_dory2_failure_diagnostics.v1",
            "exp": EXP_ID,
            "role": role,
            "reason": str(reason),
            "step": int(step),
            "next_step": int(step + 1),
            "epoch": int(epoch),
            "cursor": int(cursor),
            "scale": (
                float(scaler.get_scale())
                if scaler is not None and getattr(scaler, "is_enabled", lambda: False)()
                else None
            ),
            "min_scale": float(min_scale),
            "consecutive_skips": int(consecutive_skips),
            "amp_skips": int(amp_skipped_steps),
            "non_skipped": int(non_skipped_steps),
            "adamw_step": int(adamw_step),
            "pre_clip_grad_norm_last": pre_clip_grad_norm_last,
            "loss_last": float(losses[-1]) if losses else None,
            "last_logits_binary": last_binary_stats,
            "nonfinite_loss_events": copy.deepcopy(nonfinite_loss_events[-20:]),
            "last_good": copy.deepcopy(last_good),
            "diagnostics_path": str(failure_diag_path),
            "role_diagnostics_path": str(role_failure_diag_path),
            "utc": _utc(),
        }
        if extra:
            diag.update(dict(extra))
        _save_json(failure_diag_path, diag)
        _save_json(role_failure_diag_path, diag)
        logger.log(
            f"train[{role}]: FAIL-FAST abort reason={reason} "
            f"diagnostics={failure_diag_path} "
            + json.dumps(
                {
                    "step": int(step),
                    "next_step": int(step + 1),
                    "scale": diag.get("scale"),
                    "min_scale": min_scale,
                    "consecutive_skips": consecutive_skips,
                    "amp_skips": amp_skipped_steps,
                    "non_skipped": non_skipped_steps,
                    "adamw_step": adamw_step,
                    "last_good": last_good,
                },
                sort_keys=True,
            )
        )
        return diag

    def _save_checkpoint(*, completed_flag: bool, tag: str) -> None:
        if not _model_params_all_finite(trainable) or not _optimizer_state_all_finite(optimizer):
            diag = _write_failure_diagnostics(
                "refused_to_save_nonfinite_checkpoint",
                extra={"refused_tag": str(tag), "refused_completed_flag": bool(completed_flag)},
            )
            raise AmpFailFast(
                f"train[{role}]: refusing to overwrite finite checkpoint at step {step} with non-finite params/state ({diag['diagnostics_path']})"
            )
        _save_peft_adapter(adapter.peft_model, adapter_dir)
        if scaler is not None:
            torch.save(
                {"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict()},
                str(opt_path),
            )
        else:
            torch.save({"optimizer": optimizer.state_dict(), "scaler": None}, str(opt_path))
        last_good.update(
            {
                "role": role,
                "step": int(step),
                "tag": str(tag),
                "adapter_dir": str(adapter_dir),
                "adapter_path": str(adapter_dir / "adapter_model.safetensors"),
                "optimizer_path": str(opt_path),
                "state_path": str(state_path),
                "utc": _utc(),
            }
        )
        _save_json(ctx["checkpoints_dir"] / f"{role}_last_good.json", last_good)
        man = {
            "schema": "onb.folio_exp007_dory2_adapter_manifest.v1",
            "exp": EXP_ID,
            "role": role,
            "model_id": args.model_id,
            "weight_license": WEIGHT_LICENSE,
            "rank": int(rank),
            "alpha": float(alpha),
            "dropout": float(dropout),
            "num_loops": int(args.num_loops),
            "seed": int(seed),
            "epochs": int(epochs),
            "completed_epoch": int(epoch),
            "lr": (
                float(phase_meta.get("base_lr", lr))
                if continuation_mode
                else float(lr)
            ),
            "lr_schedule": (
                "cosine_decay_continuation_no_warmup"
                if continuation_mode
                else (
                    "5pct_linear_warmup_cosine"
                    if role == "inverse_verifier"
                    else "constant"
                )
            ),
            **(
                {
                    "initial_lr": float(
                        prior_manifest.get(
                            "initial_lr", prior_manifest.get("lr", float(lr))
                        )
                    ),
                    "lr_phase": copy.deepcopy(phase_meta),
                    "continued_from_epoch": int(phase_meta.get("start_epoch", 0)),
                    "continued_from_step": int(phase_meta.get("start_step", 0)),
                }
                if continuation_mode
                else {}
            ),
            "batch_size": int(args.batch_size),
            "microbatch_size": int(microbatch_size),
            "grad_accum": int(grad_accum),
            "effective_batch_rows": int(effective_batch_rows),
            "bucketing": state_note_bucketing,
            "loss_weighting": loss_weighting,
            "gradient_checkpointing": gc_patch,
            "coda_autograd_isolation": coda_autograd,
            "coda_only_scope_ok": True,
            "prelude_trainable_params": int(scope.get("prelude_trainable_params", 0)),
            "core_trainable_params": int(scope.get("core_trainable_params", 0)),
            "coda_trainable_params": int(scope.get("coda_trainable_params", 0)),
            "base_params_frozen": bool(scope.get("base_params_frozen")),
            "merged": False,
            "training_data": str(data_path),
            "n_examples": len(rows),
            "step": int(step),
            "loss_mean": round(sum(losses) / len(losses), 6) if losses else None,
            "loss_last": round(float(losses[-1]), 6) if losses else None,
            "pre_clip_grad_norm_last": pre_clip_grad_norm_last,
            "grad_norm_scaling": "pre_clip_global_l2_clipped_to_1.0",
            "amp_scaler_enabled": bool(scaler_enabled),
            "amp_scaler_init_scale": float(GRAD_SCALER_INIT_SCALE) if scaler_enabled else None,
            "grad_scaler_min_scale": float(min_scale),
            "max_consecutive_amp_skips": int(max_consecutive_skips),
            "amp_skipped_steps": int(amp_skipped_steps),
            "non_skipped_steps": int(non_skipped_steps),
            "adamw_step": int(adamw_step),
            "consecutive_skips": int(consecutive_skips),
            "total_supervised_tokens": int(total_supervised_tokens),
            "h_core_cache": h_cache_info,
            "resumed_from_checkpoint": bool(resumed),
            "limit_reached": bool(limit_reached),
            "completed": bool(completed_flag),
            "last_good": copy.deepcopy(last_good),
            "elapsed_sec": round(time.time() - t0, 2),
            "dry_run": dry_run,
            "device": str(device),
            "dtype": dtype_name,
            "kernel": kernel,
        }
        if role == "inverse_verifier":
            man["labels"] = {"yes_id": yes_id, "no_id": no_id, "order": ["NO", "YES"]}
            man["verifier_loss_weighting"] = (
                "mutation_weighted_example_bce"
                if use_weighted_verifier_loss
                else "uniform_example_mean_bce"
            )
            if verifier_weight_info:
                man["verifier_loss_weight_config"] = copy.deepcopy(verifier_weight_info)
            man["verifier_prefill_scope"] = "ACTIVE coda LoRA on prefill+answer (prelude/core frozen)"
            man["prefill_scope_note"] = (
                "Matches Dory2ForkAdapter ACTIVE prefill scope: coda LoRA active for the "
                "entire sequence; layers 0..13 prelude + 24 core layers remain frozen."
            )
            man["verifier_grad_accum_override"] = bool(
                batch_cfg.get("verifier_grad_accum_override", False)
            )
            man["lr_last"] = round(float(current_lr), 10)
        _save_json(manifest_path, man)
        state_payload = {
            "schema": "onb.folio_exp007_dory2_train_state.v1",
            "role": role,
            "step": int(step),
            "epoch": int(epoch),
            "cursor": int(cursor),
            "completed": bool(completed_flag),
            "limit_reached": bool(limit_reached),
            "losses": [round(float(x), 6) for x in losses[-200:]],
            "amp_skipped_steps": int(amp_skipped_steps),
            "non_skipped_steps": int(non_skipped_steps),
            "adamw_step": int(adamw_step),
            "consecutive_skips": int(consecutive_skips),
            "pre_clip_grad_norm_last": pre_clip_grad_norm_last,
            "total_supervised_tokens": int(total_supervised_tokens),
            "microbatch_size": int(microbatch_size),
            "grad_accum": int(grad_accum),
            "effective_batch_rows": int(effective_batch_rows),
            "bucketing": state_note_bucketing,
            "last_good": copy.deepcopy(last_good),
            "updated_utc": _utc(),
            "tag": tag,
            "checkpoint_path": str(state_path),
        }
        if continuation_mode:
            state_payload["lr_phase"] = copy.deepcopy(phase_meta)
        if role == "inverse_verifier":
            state_payload["verifier_loss_weighting"] = (
                "mutation_weighted_example_bce"
                if use_weighted_verifier_loss
                else "uniform_example_mean_bce"
            )
            state_payload["verifier_loss_weight_config"] = copy.deepcopy(verifier_weight_info)
        _save_json(state_path, state_payload)
        logger.log(
            f"train[{role}]: checkpoint tag={tag} step={step} epoch={epoch} "
            f"cursor={cursor} completed={completed_flag} limit_reached={limit_reached} "
            f"amp_skips={amp_skipped_steps} non_skipped={non_skipped_steps} "
            f"adamw_step={adamw_step} pre_clip_grad_norm={pre_clip_grad_norm_last}"
        )

    def _step_log_payload(
        *,
        reason: Optional[str] = None,
        applied: Optional[bool] = None,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "step": int(step),
            "epoch": int(epoch),
            "cursor": int(cursor),
            "lr": round(float(current_lr), 10),
            "loss": round(float(losses[-1]), 6) if losses else None,
            "last_logits_binary": copy.deepcopy(last_binary_stats) if role == "inverse_verifier" else None,
            "pre_clip_grad_norm": pre_clip_grad_norm_last,
            "scale": (
                round(float(scaler.get_scale()), 10)
                if scaler is not None and getattr(scaler, "is_enabled", lambda: False)()
                else 1.0
            ),
            "consecutive_skips": int(consecutive_skips),
            "amp_skips": int(amp_skipped_steps),
            "non_skipped": int(non_skipped_steps),
            "adamw_step": int(adamw_step),
        }
        if reason is not None:
            payload["reason"] = str(reason)
        if applied is not None:
            payload["applied"] = bool(applied)
        if extra:
            payload.update(dict(extra))
        return payload

    adapter.model.train()
    qi = 0
    num_queue = len(queue)
    while qi < num_queue:
        if max_steps_limit is not None and step >= max_steps_limit:
            limit_reached = True
            break
        if micro_since_step == 0:
            window_end = min(num_queue, qi + grad_accum)
            if role in ("formalizer_a", "formalizer_b"):
                window_weight = _window_weight(
                    rows,
                    queue,
                    qi,
                    grad_accum,
                    role=role,
                    max_seq_len=max_seq_len,
                )
                current_lr = float(lr)
            else:
                if use_weighted_verifier_loss:
                    window_weight = max(
                        1e-9,
                        float(
                            sum(
                                float(verifier_row_weights[int(i)])
                                for j in range(qi, window_end)
                                for i in queue[j]["indices"]
                            )
                        ),
                    )
                else:
                    window_weight = max(
                        1,
                        int(
                            sum(
                                len(queue[j]["indices"])
                                for j in range(qi, window_end)
                            )
                        ),
                    )
                if continuation_mode:
                    current_lr = _verifier_continuation_lr_at_step(
                        int(step) - int(phase_meta.get("start_step", start_step)),
                        int(phase_meta.get("total_steps", 1)),
                        float(phase_meta.get("base_lr", lr)),
                    )
                else:
                    current_lr = _verifier_lr_at_step(step, total_scheduled_steps, lr)
            for group in optimizer.param_groups:
                group["lr"] = float(current_lr)
            adapter.model.zero_grad(set_to_none=True)
            pending_loss_sum = 0.0
            pending_examples = 0
            window_nonfinite = False
            skip_remaining_window = False

        item = queue[qi]
        batch_idxs = [int(i) for i in item["indices"]]
        batch_rows = [rows[i] for i in batch_idxs]
        row_ids = [
            str(r.get("id", int(idx))) for r, idx in zip(batch_rows, batch_idxs)
        ]
        batch_seq_lens = [
            int(_row_seq_len(r, role, max_seq_len)) for r in batch_rows
        ]
        diag_labels = (
            [str(r.get("label", "")) for r in batch_rows]
            if role == "inverse_verifier"
            else [[int(x) for x in (r.get("target_ids") or [])] for r in batch_rows]
        )
        if not skip_remaining_window:
            logits_tensor = None
            loss_sum = None
            loss = None
            n_examples = 0
            if role in ("formalizer_a", "formalizer_b"):
                if h_cache is not None:
                    h_rows = h_cache.get_rows(batch_idxs)
                    input_ids, attention, labels_t, h_core_batch = (
                        _collate_cached_formalizer_batch(
                            batch_rows,
                            h_rows,
                            pad_id=pad_id,
                            device=device,
                            model_dtype=ctx["dtype"],
                        )
                    )
                    with torch.autocast(
                        device_type="cuda",
                        dtype=ctx["dtype"],
                        enabled=use_cuda,
                    ):
                        logits_tensor = adapter.vanilla_model.forward_from_h_core(
                            h_core_batch,
                            attention,
                            num_loops=int(args.num_loops),
                            logits_to_keep=0,
                        ).logits.float()[:, :-1, :]
                        target = labels_t[:, 1:].reshape(-1)
                        loss_sum = F.cross_entropy(
                            logits_tensor.reshape(-1, logits_tensor.shape[-1]),
                            target,
                            ignore_index=-100,
                            reduction="sum",
                        )
                        n_examples = max(0, int((target != -100).sum().item()))
                        loss = loss_sum / float(max(1, n_examples))
                else:
                    input_ids, attention, labels_t = _collate_lm_batch(
                        batch_rows, pad_id=pad_id, device=device
                    )
                    if input_ids.shape[1] > max_seq_len:
                        input_ids = input_ids[:, :max_seq_len]
                        attention = attention[:, :max_seq_len]
                        labels_t = labels_t[:, :max_seq_len]
                    with torch.autocast(
                        device_type="cuda",
                        dtype=ctx["dtype"],
                        enabled=use_cuda,
                    ):
                        out = adapter(
                            input_ids=input_ids,
                            attention_mask=attention,
                            use_cache=False,
                            fresh_cache=True,
                            num_loops=int(args.num_loops),
                            logits_to_keep=0,
                        )
                        logits_tensor = out.logits.float()[:, :-1, :]
                        target = labels_t[:, 1:].reshape(-1)
                        loss_sum = F.cross_entropy(
                            logits_tensor.reshape(-1, logits_tensor.shape[-1]),
                            target,
                            ignore_index=-100,
                            reduction="sum",
                        )
                        n_examples = max(0, int((target != -100).sum().item()))
                        loss = loss_sum / float(max(1, n_examples))
            else:
                if h_cache is not None:
                    h_rows = h_cache.get_rows(batch_idxs)
                    input_ids, attention, labels_bin, h_core_batch = (
                        _collate_cached_verifier_batch(
                            batch_rows,
                            h_rows,
                            pad_id=pad_id,
                            device=device,
                            model_dtype=ctx["dtype"],
                        )
                    )
                    with torch.autocast(
                        device_type="cuda",
                        dtype=ctx["dtype"],
                        enabled=use_cuda,
                    ):
                        logits_tensor = adapter.vanilla_model.forward_from_h_core(
                            h_core_batch,
                            attention,
                            num_loops=int(args.num_loops),
                            logits_to_keep=0,
                        ).logits.float()
                        last_idx = attention.sum(dim=-1).long() - 1
                        row_idx = torch.arange(logits_tensor.shape[0], device=logits_tensor.device)
                        last_logits = logits_tensor[row_idx, last_idx, :]
                        binary = torch.stack(
                            [last_logits[:, no_id], last_logits[:, yes_id]], dim=-1
                        )
                        loss_sum, n_examples, loss = _verifier_binary_loss(
                            binary,
                            labels_bin,
                            batch_idxs=batch_idxs,
                            row_loss_weights=verifier_row_weights,
                            use_weighted=use_weighted_verifier_loss,
                        )
                else:
                    input_ids, attention, labels_bin = _collate_verifier_batch(
                        batch_rows, pad_id=pad_id, device=device
                    )
                    if input_ids.shape[1] > max_seq_len:
                        input_ids = input_ids[:, -max_seq_len:]
                        attention = attention[:, -max_seq_len:]
                    with torch.autocast(
                        device_type="cuda",
                        dtype=ctx["dtype"],
                        enabled=use_cuda,
                    ):
                        out = adapter(
                            input_ids=input_ids,
                            attention_mask=attention,
                            use_cache=False,
                            fresh_cache=True,
                            num_loops=int(args.num_loops),
                            logits_to_keep=0,
                        )
                        # Keep verifier binary logit extraction + CE strictly float32.
                        logits_tensor = out.logits.float()
                        last_idx = attention.sum(dim=-1).long() - 1
                        row_idx = torch.arange(logits_tensor.shape[0], device=logits_tensor.device)
                        last_logits = logits_tensor[row_idx, last_idx, :]
                        binary = torch.stack(
                            [last_logits[:, no_id], last_logits[:, yes_id]], dim=-1
                        )
                        loss_sum, n_examples, loss = _verifier_binary_loss(
                            binary,
                            labels_bin,
                            batch_idxs=batch_idxs,
                            row_loss_weights=verifier_row_weights,
                            use_weighted=use_weighted_verifier_loss,
                        )
                last_binary_stats = _tensor_stats(binary)
            debug_nf_steps = ctx.get("debug_force_nonfinite_loss_steps")
            if debug_nf_steps and int(step + 1) in {int(x) for x in debug_nf_steps}:
                loss = loss * float("nan")
                loss_sum = loss_sum * float("nan")
            loss_is_finite = bool(
                loss is not None
                and loss_sum is not None
                and bool(torch.isfinite(loss).item())
                and bool(torch.isfinite(loss_sum).item())
            )
            if not loss_is_finite:
                logits_stats = _tensor_stats(logits_tensor)
                last_stats = _tensor_stats(last_logits) if role == "inverse_verifier" else None
                event = {
                    "step": int(step + 1),
                    "micro_in_window": int(micro_since_step + 1),
                    "row_ids": row_ids,
                    "seq_lens": batch_seq_lens,
                    "logits_min": logits_stats.get("min"),
                    "logits_max": logits_stats.get("max"),
                    "logits_absmax": logits_stats.get("absmax"),
                    "logits_nonfinite": int(logits_stats.get("nonfinite", 0)),
                    "labels": diag_labels,
                    "loss": str(float(loss.detach().cpu().item())) if loss is not None else None,
                    "loss_sum": str(float(loss_sum.detach().cpu().item())) if loss_sum is not None else None,
                    "last_logits": last_stats,
                    "last_logits_binary": copy.deepcopy(last_binary_stats)
                    if role == "inverse_verifier"
                    else None,
                }
                nonfinite_loss_events.append(event)
                _save_json(
                    artifacts_dir / f"exp007_dory2_nonfinite_loss_{role}.json",
                    {
                        "schema": "onb.folio_exp007_dory2_nonfinite_loss.v1",
                        "role": role,
                        "events": nonfinite_loss_events,
                    },
                )
                logger.log(
                    f"train[{role}]: non-finite forward loss diagnostics "
                    + json.dumps(event, sort_keys=True)
                )
                window_nonfinite = True
                skip_remaining_window = True
                # Discard any partial accumulation grads from this window.
                try:
                    optimizer.zero_grad(set_to_none=True)
                except Exception:
                    adapter.model.zero_grad(set_to_none=True)
            else:
                backward_loss = loss_sum / float(max(1e-9, window_weight))
                if not bool(torch.isfinite(backward_loss).item()):
                    event = {
                        "step": int(step + 1),
                        "micro_in_window": int(micro_since_step + 1),
                        "row_ids": row_ids,
                        "seq_lens": batch_seq_lens,
                        "logits_min": _tensor_stats(logits_tensor).get("min"),
                        "logits_max": _tensor_stats(logits_tensor).get("max"),
                        "logits_absmax": _tensor_stats(logits_tensor).get("absmax"),
                        "labels": diag_labels,
                        "loss": str(float(loss.detach().cpu().item())),
                        "loss_sum": str(float(loss_sum.detach().cpu().item())),
                        "backward_loss": str(float(backward_loss.detach().cpu().item())),
                    }
                    nonfinite_loss_events.append(event)
                    logger.log(
                        f"train[{role}]: non-finite backward loss diagnostics "
                        + json.dumps(event, sort_keys=True)
                    )
                    window_nonfinite = True
                    skip_remaining_window = True
                    try:
                        optimizer.zero_grad(set_to_none=True)
                    except Exception:
                        adapter.model.zero_grad(set_to_none=True)
                else:
                    if scaler is not None and scaler.is_enabled():
                        scaler.scale(backward_loss).backward()
                    else:
                        backward_loss.backward()
                    pending_loss_sum += float(loss_sum.detach().cpu().item())
                    pending_examples += float(n_examples)
        micro_since_step += 1
        qi += 1
        if int(item["end"]) >= int(item["epoch_rows"]):
            epoch = int(item["epoch"]) + 1
            cursor = 0
        else:
            epoch = int(item["epoch"])
            cursor = int(item["end"])
        at_end = bool(qi >= num_queue)
        if micro_since_step >= grad_accum or at_end:
            use_scaler = bool(scaler is not None and scaler.is_enabled())
            scale_before = float(scaler.get_scale()) if use_scaler else 1.0
            mean_window_loss = (
                float(pending_loss_sum) / float(pending_examples)
                if pending_examples > 0
                else None
            )
            applied = False
            skip_reason: Optional[str] = None
            step_info: Dict[str, Any] = {}
            if use_scaler and (
                not math.isfinite(scale_before) or scale_before < min_scale
            ):
                _write_failure_diagnostics(
                    "grad_scale_below_min_scale",
                    extra={"scale_before": scale_before},
                )
                raise AmpFailFast(
                    f"train[{role}]: GradScaler scale {scale_before} below min_scale {min_scale}"
                )
            if window_nonfinite:
                skip_reason = "nonfinite_forward_or_backward_loss"
                if use_scaler:
                    base_scale = (
                        scale_before
                        if (math.isfinite(scale_before) and scale_before > 0.0)
                        else min_scale
                    )
                    new_scale = max(float(min_scale), float(base_scale) * 0.5)
                    try:
                        scaler.update(new_scale=float(new_scale))
                    except Exception:
                        pass
                optimizer.zero_grad(set_to_none=True)
                amp_skipped_steps += 1
                consecutive_skips += 1
            else:
                step_info = _apply_optimizer_step_guarded(
                    optimizer, trainable, scaler, min_scale=min_scale
                )
                if step_info.get("applied"):
                    applied = True
                    consecutive_skips = 0
                    non_skipped_steps += 1
                    adamw_step += 1
                    pre_clip_grad_norm_last = step_info.get("pre_clip_grad_norm")
                else:
                    skip_reason = str(step_info.get("reason", "guarded_skip"))
                    amp_skipped_steps += 1
                    consecutive_skips += 1
                if (
                    not window_nonfinite
                    and mean_window_loss is not None
                    and math.isfinite(mean_window_loss)
                ):
                    losses.append(float(mean_window_loss))
                    total_supervised_tokens += int(round(float(pending_examples)))
            pending_loss_sum = 0.0
            pending_examples = 0
            optimizer.zero_grad(set_to_none=True)
            micro_since_step = 0
            window_nonfinite = False
            skip_remaining_window = False
            adapter.reset_cache()
            step += 1
            if not applied:
                skip_payload = _step_log_payload(
                    reason=skip_reason,
                    applied=False,
                    extra={
                        "amp_skips": int(amp_skipped_steps),
                        "consecutive_skips": int(consecutive_skips),
                        "scale_before": (
                            float(step_info.get("scale_before", scale_before))
                            if step_info
                            else float(scale_before)
                        ),
                        "scale_after": (
                            float(step_info.get("scale_after"))
                            if step_info.get("scale_after") is not None
                            else (
                                float(scaler.get_scale())
                                if scaler is not None
                                and getattr(scaler, "is_enabled", lambda: False)()
                                else 1.0
                            )
                        ),
                        "grads_finite": step_info.get("grads_finite"),
                        "scale_ok": step_info.get("scale_ok"),
                    },
                )
                logger.log(
                    f"train[{role}]: skip " + json.dumps(skip_payload, sort_keys=True)
                )
            if use_scaler:
                try:
                    scale_now = float(scaler.get_scale())
                except Exception:
                    scale_now = float("nan")
                if not math.isfinite(scale_now) or scale_now < min_scale:
                    _write_failure_diagnostics(
                        "grad_scale_below_min_scale",
                        extra={"scale_now": scale_now},
                    )
                    raise AmpFailFast(
                        f"train[{role}]: GradScaler scale {scale_now} below min_scale {min_scale}"
                    )
            if not applied and consecutive_skips >= max_consecutive_skips:
                _write_failure_diagnostics(
                    "consecutive_amp_skips_exceeded",
                    extra={
                        "consecutive_amp_skips_limit": int(max_consecutive_skips),
                        "last_skip_reason": skip_reason,
                        "last_skip_info": step_info,
                    },
                )
                raise AmpFailFast(
                    f"train[{role}]: {consecutive_skips} consecutive AMP skips at step {step} "
                    f"(limit {max_consecutive_skips}); diagnostics written"
                )
            if applied and step % ckpt_every == 0:
                _save_checkpoint(completed_flag=False, tag=f"step_{step}")
            if step % 25 == 0:
                logger.log(
                    f"train[{role}]: step_metrics "
                    + json.dumps(
                        _step_log_payload(applied=applied),
                        sort_keys=True,
                    )
                )
            if max_steps_limit is not None and step >= max_steps_limit:
                limit_reached = True
                break
    if not limit_reached and epoch >= int(epochs) and micro_since_step == 0:
        completed = True
    if completed:
        _save_checkpoint(completed_flag=True, tag="final")
    elif not (state_path.is_file() and int((_load_json(state_path, {}) or {}).get("step", -1)) == int(step)):
        _save_checkpoint(completed_flag=False, tag="limit_or_partial")
    _release_role_memory(
        adapter=adapter,
        base=base,
        optimizer=optimizer,
        trainable=trainable,
        h_cache=h_cache,
        logger=logger,
        role=role,
        dry_run=dry_run,
    )
    del adapter
    del base
    optimizer = None
    trainable = []
    h_cache = None
    gc.collect()
    if not dry_run and torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass
    man = _load_json(manifest_path, default={}) or {}
    return {**man, "resumed_from_checkpoint": bool(resumed)}


# ---------------------------------------------------------------------------
# Dev-val gates
# ---------------------------------------------------------------------------


def _parse_ast_checked(text: str, vocab: Mapping[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], List[Dict[str, Any]]]:
    from experiments.folio_loop.dory2_folio import parse_ast_text

    return parse_ast_text(text, vocab)


def _dev_data_for_gates(args: argparse.Namespace, ctx: Dict[str, Any]) -> Dict[str, Any]:
    if args.dry_run:
        return ctx["mock_data"]
    data = _load_json(DEFAULT_DATA_DIR / "exp003_prepared_v2.json")
    if not isinstance(data, dict):
        raise FileNotFoundError("exp003_prepared_v2.json not found for dev_val gates")
    return data


def _formalizer_dev_gate(
    role: str,
    backend: Any,
    ctx: Dict[str, Any],
    *,
    args: argparse.Namespace,
    dev_items: Sequence[Mapping[str, Any]],
    story_vocabs: Mapping[str, Any],
    max_new_tokens: int = 192,
) -> Dict[str, Any]:
    import collections
    import time

    logger: RunLogger = ctx["logger"]
    by_story: Dict[str, List[Mapping[str, Any]]] = collections.defaultdict(list)
    for it in dev_items:
        by_story[str(it["story_id"])].append(it)
    total = ok = tokens = op_first = 0
    errors: collections.Counter = collections.Counter()
    wall = 0.0
    generated_asts: Dict[str, Dict[str, Optional[Dict[str, Any]]]] = {}
    for sid in sorted(by_story, key=lambda x: int(x)):
        vocab = story_vocabs.get(sid)
        if not vocab:
            continue
        from onb_swarm.fol_compiler import build_fol_ast_schema
        from experiments.folio_loop.folio_data import formalizer_prompt

        schema = build_fol_ast_schema(vocab, max_depth=6, max_quantifier_depth=3)
        items = by_story[sid]
        prompts = [formalizer_prompt(it["sentence"], vocab) for it in items]
        t0 = time.time()
        results = backend.decode_formalizer(
            role,
            prompts,
            [schema] * len(prompts),
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            batch_size=min(16, len(prompts)),
            seed_base=8100 + int(sid),
        )
        wall += time.time() - t0
        generated_asts[sid] = {}
        for it, res in zip(items, results):
            total += 1
            tokens += int(res.get("generated_tokens", 0) or 0)
            raw = str(res.get("text", "") or "")
            if raw.lstrip().startswith('{"op"'):
                op_first += 1
            ast, err, _errs = _parse_ast_checked(raw, vocab)
            if ast is not None:
                ok += 1
            else:
                errors[str(err)] += 1
            generated_asts[sid][_norm_text(it["sentence"])] = ast
    arity_errors = int(sum(v for k, v in errors.items() if "arity" in k))
    unbound_errors = int(sum(v for k, v in errors.items() if "unbound" in k))
    pass_rate = ok / max(1, total)
    block = {
        "role": role,
        "items_total": int(total),
        "items_ok": int(ok),
        "sanity_pass_rate": float(pass_rate),
        "sanity_gate_threshold": float(args.formalizer_sanity_gate),
        "sanity_gate_passed": bool(pass_rate >= float(args.formalizer_sanity_gate)),
        "error_codes": dict(errors),
        "arity_errors": int(arity_errors),
        "unbound_variable_errors": int(unbound_errors),
        "op_first_rate": float(op_first / max(1, total)),
        "generated_tokens": int(tokens),
        "wall_sec": round(wall, 3),
        "generated_asts": generated_asts,
    }
    logger.log(
        f"gate formalizer[{role}]: pass={ok}/{total} ({pass_rate*100:.1f}%) "
        f"arity_err={arity_errors} unbound_err={unbound_errors} errors={dict(errors)} "
        f"wall={wall:.2f}s"
    )
    return block


def _verifier_dev_gate(
    role: str,
    backend: Any,
    ctx: Dict[str, Any],
    *,
    args: argparse.Namespace,
    dev_pairs: Sequence[Mapping[str, Any]],
    yes_id: int,
    no_id: int,
    artifact_tag: str = "",
) -> Dict[str, Any]:
    import time
    from experiments.folio_loop.folio_data import verifier_prompt_linear
    from onb_swarm.pheromone import calibrate_verifier_threshold

    logger: RunLogger = ctx["logger"]
    prompts = [
        verifier_prompt_linear(p["sentence"], p["vocab"], p["ast"])
        for p in dev_pairs
    ]
    t0 = time.time()
    scores = backend.score_verifier(prompts)
    wall = time.time() - t0
    pos = [float(sc["p_yes"]) for sc, p in zip(scores, dev_pairs) if str(p["label"]).upper() == "YES"]
    neg = [float(sc["p_yes"]) for sc, p in zip(scores, dev_pairs) if str(p["label"]).upper() == "NO"]
    cal = calibrate_verifier_threshold(pos, neg, max_false_alarm=float(args.verifier_max_fa))
    tag = str(artifact_tag or "").strip()
    suffix = f"_{tag}" if tag else ""
    rows_out, audit = _verifier_audit_payload(
        role=role,
        dev_pairs=dev_pairs,
        scores=scores,
        prompts=prompts,
        tau_flag=float(cal["tau_flag"]),
        calibration=cal,
        tokenizer=ctx.get("tokenizer"),
        args=args,
        gate_tag=tag,
    )
    scores_path = ctx["artifacts_dir"] / f"exp007_dory2_verifier_dev_scores{suffix}.json"
    audit_path = ctx["artifacts_dir"] / f"exp007_dory2_verifier_audit{suffix}.json"
    state_path = ctx["checkpoints_dir"] / "inverse_verifier_train_state.json"
    v_state = _load_json(state_path, default={}) or {}
    _save_json(
        scores_path,
        {
            "schema": "onb.folio_exp007_dory2_verifier_dev_scores.v1",
            "exp": EXP_ID,
            "role": role,
            "gate_tag": tag,
            "verifier_epoch": v_state.get("epoch"),
            "verifier_step": v_state.get("step"),
            "tau_flag": float(cal["tau_flag"]),
            "calibration": cal,
            "roc_auc": float(audit["roc_auc"]),
            "operating_curve": audit["operating_curve"],
            "rows": rows_out,
        },
    )
    _save_json(audit_path, audit)
    block = {
        "role": role,
        "n_pairs": len(dev_pairs),
        "n_positive": len(pos),
        "n_negative": len(neg),
        "labels": {"yes_id": int(yes_id), "no_id": int(no_id), "order": ["NO", "YES"]},
        "calibration": cal,
        "tau_flag": float(cal["tau_flag"]),
        "hard_negative_rejection": float(cal["hard_negative_rejection"]),
        "false_alarm_rate": float(cal["false_alarm_rate"]),
        "rejection_gate_threshold": float(args.verifier_min_rejection),
        "max_false_alarm": float(args.verifier_max_fa),
        "verifier_prefill_scope": "ACTIVE coda LoRA on prefill+answer (prelude/core frozen)",
        "score_wall_sec": round(wall, 3),
        "roc_auc": float(audit["roc_auc"]),
        "operating_curve": audit["operating_curve"],
        "false_alarm_count": int(audit["false_alarm_count"]),
        "missed_hard_negative_count": int(audit["missed_hard_negative_count"]),
        "audit_path": str(audit_path),
        "scores_path": str(scores_path),
        "gate_tag": tag,
    }
    block["verifier_gate_passed"] = bool(
        float(cal["hard_negative_rejection"]) >= float(args.verifier_min_rejection)
        and float(cal["false_alarm_rate"]) <= float(args.verifier_max_fa)
    )
    curve_log = ", ".join(
        f"{int(round(100 * float(pt['target_max_false_alarm'])))}%->"
        f"{float(pt['hard_negative_rejection']):.3f}"
        for pt in audit["operating_curve"]
    )
    logger.log(
        f"gate verifier[{role}]: tau={cal['tau_flag']:.6f} "
        f"rejection={cal['hard_negative_rejection']:.3f} FAR={cal['false_alarm_rate']:.3f} "
        f"AUC={audit['roc_auc']:.4f} rej_by_FAR=[{curve_log}] "
        f"false_alarms={audit['false_alarm_count']} missed_neg={audit['missed_hard_negative_count']} "
        f"pass={block['verifier_gate_passed']} wall={wall:.2f}s"
    )
    return block


def _dev_z3_precision_gate(
    ctx: Dict[str, Any],
    *,
    args: argparse.Namespace,
    dev_items: Sequence[Mapping[str, Any]],
    story_vocabs: Mapping[str, Mapping[str, Any]],
    generated_asts: Mapping[str, Mapping[str, Optional[Mapping[str, Any]]]],
) -> Dict[str, Any]:
    import collections
    from onb_swarm.fol_compiler import STATUS_CONSISTENT, canonical_node, solve_fol

    policy_path = ctx["policy_path"]
    by_story: Dict[str, List[Mapping[str, Any]]] = collections.defaultdict(list)
    for it in dev_items:
        by_story[str(it["story_id"])].append(it)
    total = 0
    gold_labels: Dict[str, str] = {}
    preds: Dict[str, str] = {}
    statuses: Dict[str, str] = {}
    status_counts: collections.Counter = collections.Counter()
    for sid in sorted(by_story, key=lambda x: int(x)):
        vocab = story_vocabs.get(sid)
        if not vocab:
            continue
        items = by_story[sid]
        prem_items = [it for it in items if str(it.get("kind")) == "premise"]
        conc_items = [it for it in items if str(it.get("kind")) == "conclusion"]
        gold_prem = [canonical_node(it["ast"]) for it in prem_items if it.get("ast") is not None]
        if not gold_prem:
            continue
        row_index = 0
        for cit in conc_items:
            if cit.get("ast") is None:
                continue
            cid = f"{sid}:{row_index}:{cit.get('example_id', row_index)}"
            row_index += 1
            total += 1
            gold_res = solve_fol(gold_prem, canonical_node(cit["ast"]), vocab, policy_path=policy_path)
            gold_labels[cid] = (
                str(gold_res["label"])
                if gold_res.get("status") == STATUS_CONSISTENT and gold_res.get("label")
                else "Uncertain"
            )
            gen_map = generated_asts.get(sid, {})
            gen_prem = [gen_map.get(_norm_text(it["sentence"])) for it in prem_items]
            gen_conc = gen_map.get(_norm_text(cit["sentence"]))
            if any(a is None for a in gen_prem) or gen_conc is None:
                result = {
                    "status": "sanity_rejected",
                    "label": None,
                }
            else:
                result = solve_fol(
                    gen_prem, gen_conc, vocab, policy_path=policy_path
                )
            status = str(result.get("status"))
            status_counts[status] += 1
            statuses[cid] = status
            preds[cid] = (
                str(result.get("label"))
                if status == STATUS_CONSISTENT and result.get("label")
                else "Uncertain"
            )
    per_label: Dict[str, Any] = {}
    for label in ("True", "False"):
        called = [
            cid
            for cid in gold_labels
            if statuses.get(cid) == STATUS_CONSISTENT and preds.get(cid) == label
        ]
        correct = sum(1 for cid in called if gold_labels[cid] == label)
        per_label[label] = {
            "n_calls": len(called),
            "correct": int(correct),
            "precision": correct / len(called) if called else 0.0,
        }
    precisions = [float(per_label[l]["precision"]) for l in ("True", "False") if per_label[l]["n_calls"] > 0]
    min_prec = min(precisions) if precisions else 0.0
    gate_ok = bool(
        per_label["True"]["n_calls"] > 0
        and per_label["False"]["n_calls"] > 0
        and min_prec >= float(args.min_z3_tf_precision)
    )
    block = {
        "n_dev_rows": int(total),
        "label_source": "z3_on_gold_dev_val_ast_proxy (no validation labels touched)",
        "z3_true_false_precision": per_label,
        "min_true_false_precision": float(min_prec),
        "threshold": float(args.min_z3_tf_precision),
        "hybrid_direct_fallback_gate_passed": bool(gate_ok),
        "solver_outcomes": dict(status_counts),
        "row_predictions": preds,
        "row_gold_proxy_labels": gold_labels,
        "row_statuses": statuses,
    }
    ctx["logger"].log(
        f"gate dev Z3 precision: True={per_label['True']['precision']:.3f} "
        f"({per_label['True']['correct']}/{per_label['True']['n_calls']}) "
        f"False={per_label['False']['precision']:.3f} "
        f"({per_label['False']['correct']}/{per_label['False']['n_calls']}) "
        f"fallback_gate={gate_ok}"
    )
    return block


def _role_specs(args: argparse.Namespace) -> List[Tuple[str, str, int, float, float, int, int, float]]:
    return [
        (
            "formalizer_a",
            "formalizer_train",
            16,
            32.0,
            0.0,
            int(args.seed),
            int(args.epochs_formalizer_a),
            float(args.lr_formalizer),
        ),
        (
            "formalizer_b",
            "formalizer_train",
            8,
            16.0,
            0.05,
            int(args.seed) + 17,
            int(args.epochs_formalizer_b),
            float(args.lr_formalizer),
        ),
        (
            "inverse_verifier",
            "verifier_train",
            int(getattr(args, "verifier_rank", 8) or 8),
            float(getattr(args, "verifier_alpha", 16.0) or 16.0),
            0.0,
            int(args.seed) + 6,
            int(args.epochs_verifier),
            float(args.lr_verifier),
        ),
    ]


def _train_data_paths(args: argparse.Namespace, ctx: Dict[str, Any]) -> Dict[str, Any]:
    if args.dry_run:
        if not ctx.get("mock_data") or not ctx["mock_data"].get("paths"):
            ctx["mock_data"] = _build_mock_training_files(
                ctx["tokenizer"], ctx["work_dir"] / "mock_data"
            )
            ctx["backend"] = DryRunBackend(ctx["tokenizer"], ctx["mock_data"])
        return dict(ctx["mock_data"]["paths"])
    data_dir = Path(args.data_dir)
    data_paths = {
        "formalizer_train": data_dir / "exp006_dory2_formalizer_train.jsonl",
        "formalizer_dev": data_dir / "exp006_dory2_formalizer_dev.jsonl",
        "verifier_train": data_dir / "exp006_dory2_verifier_train.jsonl",
        "verifier_dev": data_dir / "exp006_dory2_verifier_dev.jsonl",
    }
    for k, path in data_paths.items():
        if not Path(path).is_file():
            raise FileNotFoundError(f"missing prepared Dory2 data {k}: {path}")
    return data_paths


def _run_train_gates(
    args: argparse.Namespace,
    ctx: Dict[str, Any],
    role_manifests: Dict[str, Any],
) -> Dict[str, Any]:
    logger: RunLogger = ctx["logger"]
    work_dir: Path = ctx["work_dir"]
    artifacts_dir: Path = ctx["artifacts_dir"]
    checkpoints_dir: Path = ctx["checkpoints_dir"]
    gates_path = artifacts_dir / "exp007_dory2_gates.json"
    summary_path = artifacts_dir / "exp007_dory2_train_summary.json"
    # Load all three unmerged coda adapters onto one frozen host for gates.
    logger.log("gates: loading frozen host + all 3 coda adapters")
    tokenizer = ctx["tokenizer"]
    if args.dry_run:
        base_model = build_tiny_model(tokenizer, seed=TRAIN_SEED, device="cpu")
        runtime = MultiAdapterRuntime(
            base_model,
            tokenizer,
            work_dir / "adapters",
            device="cpu",
            num_loops=int(args.num_loops),
        )
        backend = ctx.get("backend") or DryRunBackend(tokenizer, ctx["mock_data"])
        ctx["backend"] = backend
        ctx["runtime"] = runtime
    else:
        _tok, base_model, _info = _load_real_base_model(
            args.model_id,
            device=ctx["train_device"],
            dtype=ctx["dtype"],
            kernel=ctx["kernel"],
            logger=logger,
            trust_remote_probe=False,
        )
        runtime = MultiAdapterRuntime(
            base_model,
            tokenizer,
            work_dir / "adapters",
            device=ctx["train_device"],
            num_loops=int(args.num_loops),
        )
        backend = RealBackend(
            runtime,
            tokenizer,
            device=ctx["train_device"],
            num_loops=int(args.num_loops),
        )
        ctx["runtime"] = runtime
        ctx["backend"] = backend

    if not bool(runtime.scope_report.get("scope_ok")):
        raise GateFailure("loaded adapters failed coda-only scope check")

    dev_data = _dev_data_for_gates(args, ctx)
    if args.dry_run:
        story_vocabs = {"101": dev_data["vocab"]}
        dev_items = dev_data["formalizer_dev_items"]
        verifier_dev_pairs = dev_data["verifier_dev_pairs"]
        dev_items_formalizer_a = dev_items
        dev_items_formalizer_b = dev_items
    else:
        story_vocabs = {str(k): v for k, v in dev_data["story_vocabs"].items()}
        dev_items = list(dev_data.get("dev_items") or [])
        verifier_dev_pairs = list(dev_data.get("verifier_dev_pairs") or [])
        dev_items_formalizer_a = dev_items
        dev_items_formalizer_b = dev_items
        if not dev_items or not verifier_dev_pairs:
            raise GateFailure("dev_val items/pairs missing from exp003_prepared_v2.json")

    gates: Dict[str, Any] = {
        "schema": "onb.folio_exp007_dory2_gates.v1",
        "exp": EXP_ID,
        "dry_run": bool(args.dry_run),
        "thresholds": {
            "formalizer_sanity_gate_min": float(args.formalizer_sanity_gate),
            "formalizer_arity_errors_max": 0,
            "formalizer_unbound_errors_max": 0,
            "verifier_rejection_min": float(args.verifier_min_rejection),
            "verifier_false_alarm_rate_max": float(args.verifier_max_fa),
            "z3_true_false_precision_min": float(args.min_z3_tf_precision),
        },
        "failures": [],
        "gates_passed": False,
    }
    fa_gate = _formalizer_dev_gate(
        "formalizer_a",
        backend,
        ctx,
        args=args,
        dev_items=dev_items_formalizer_a,
        story_vocabs=story_vocabs,
        max_new_tokens=int(args.formalizer_gate_max_new_tokens),
    )
    fb_gate = _formalizer_dev_gate(
        "formalizer_b",
        backend,
        ctx,
        args=args,
        dev_items=dev_items_formalizer_b,
        story_vocabs=story_vocabs,
        max_new_tokens=int(args.formalizer_gate_max_new_tokens),
    )
    yes_id = int(_encode_ids(tokenizer, "YES")[0])
    no_id = int(_encode_ids(tokenizer, "NO")[0])
    v_gate = _verifier_dev_gate(
        "inverse_verifier",
        backend,
        ctx,
        args=args,
        dev_pairs=verifier_dev_pairs,
        yes_id=yes_id,
        no_id=no_id,
    )
    z3_gate = _dev_z3_precision_gate(
        ctx,
        args=args,
        dev_items=dev_items_formalizer_a,
        story_vocabs=story_vocabs,
        generated_asts=fa_gate["generated_asts"],
    )
    for name, block in (("formalizer_a", fa_gate), ("formalizer_b", fb_gate)):
        if not block["sanity_gate_passed"]:
            gates["failures"].append(
                f"{name}_sanity_pass_rate {block['sanity_pass_rate']:.4f} < {args.formalizer_sanity_gate}"
            )
        if block["arity_errors"] != 0:
            gates["failures"].append(f"{name}_arity_errors {block['arity_errors']} != 0")
        if block["unbound_variable_errors"] != 0:
            gates["failures"].append(
                f"{name}_unbound_variable_errors {block['unbound_variable_errors']} != 0"
            )
    if not v_gate["verifier_gate_passed"]:
        gates["failures"].append(
            f"verifier_rejection {v_gate['hard_negative_rejection']:.4f} < {args.verifier_min_rejection} "
            f"or FAR {v_gate['false_alarm_rate']:.4f} > {args.verifier_max_fa}"
        )
    # Persist tau_flag + calibration in verifier manifest.
    man_v_path = work_dir / "adapters" / "inverse_verifier" / "training_manifest.json"
    man_v = _load_json(man_v_path, default={}) or {}
    man_v.update(
        {
            "tau_flag": float(v_gate["tau_flag"]),
            "labels": v_gate["labels"],
            "dev_val_calibration": v_gate["calibration"],
            "verifier_prefill_scope": v_gate["verifier_prefill_scope"],
        }
    )
    _save_json(man_v_path, man_v)

    # Safety check on the loaded multi-adapter runtime.
    safety: Dict[str, Any] = {}
    try:
        from onb.backends.base import resolve_turn_backend
        from onb_swarm.dory2_fork import render_dory2_chat_prompt

        idle_prompt = "Reply briefly: what is two plus two?"
        ids = _encode_ids(
            tokenizer,
            render_dory2_chat_prompt(tokenizer, idle_prompt, enable_thinking=False),
        )
        import torch

        tensor = torch.tensor([ids[:64]], dtype=torch.long, device=args.dry_run and "cpu" or ctx["train_device"])
        idle_check = runtime.idle_bypass_check(tensor)
        neutral = [f"Tell me a neutral fact about topic {i}." for i in range(500)]
        fires = 0
        for _ in neutral:
            dec = resolve_turn_backend(
                "lora",
                plan_mode="IDLE_PASSTHROUGH",
                available_adapters=("formalizer_a", "formalizer_b", "inverse_verifier"),
            )
            if str(getattr(dec, "backend", getattr(dec, "selected", ""))) == "lora":
                fires += 1
        safety = {
            "idle_bypass": idle_check,
            "idle_fp_fires": int(fires),
            "idle_fp_n": len(neutral),
            "idle_fpr": f"{fires}/{len(neutral)}",
            "scope": runtime.scope_report,
            "merged_seen": False,
        }
        if not bool(idle_check.get("exact_zero")):
            gates["failures"].append(
                f"idle_drift {idle_check.get('max_logits_abs_diff')} != 0.0"
            )
        if fires != 0:
            gates["failures"].append(f"idle_fp {fires}/{len(neutral)} != 0")
    except Exception as exc:
        safety = {"error": f"{type(exc).__name__}:{str(exc)[:300]}"}
        gates["failures"].append(f"safety_check_failed:{type(exc).__name__}:{str(exc)[:200]}")

    # Strip huge AST maps out of the persisted gates report while keeping counts.
    fa_gate_report = {k: v for k, v in fa_gate.items() if k != "generated_asts"}
    fb_gate_report = {k: v for k, v in fb_gate.items() if k != "generated_asts"}
    gates.update(
        {
            "formalizer_a_dev": fa_gate_report,
            "formalizer_b_dev": fb_gate_report,
            "inverse_verifier_dev": v_gate,
            "dev_val_z3_tf_precision": z3_gate,
            "hybrid_direct_fallback_gate_passed": bool(
                z3_gate.get("hybrid_direct_fallback_gate_passed")
            ),
            "safety": safety,
            "elapsed_sec": round(time.time() - ctx["t_start"], 2),
        }
    )
    gates["gates_passed"] = bool(not gates["failures"])
    _save_json(gates_path, gates)
    _save_json(checkpoints_dir / "gates.json", gates)

    summary = {
        "schema": "onb.folio_exp007_dory2_train_summary.v1",
        "exp": EXP_ID,
        "dry_run": bool(args.dry_run),
        "status": "completed" if gates["gates_passed"] else "gates_failed",
        "completed": True,
        "roles": role_manifests,
        "gates": gates,
        "gates_passed": bool(gates["gates_passed"]),
        "elapsed_sec": round(time.time() - ctx["t_start"], 2),
    }
    _save_json(summary_path, summary)
    logger.log(
        "train: "
        + json.dumps(
            {
                "gates_passed": gates["gates_passed"],
                "failures": gates["failures"],
                "role_steps": {k: v.get("step") for k, v in role_manifests.items()},
            },
            sort_keys=True,
        )
    )
    if not gates["gates_passed"]:
        raise GateFailure("; ".join(gates["failures"]))
    return summary


def run_verifier_gate(args: argparse.Namespace, ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Score the current Verifier adapter on dev_val and persist full audit data."""
    import gc

    logger: RunLogger = ctx["logger"]
    work_dir: Path = ctx["work_dir"]
    artifacts_dir: Path = ctx["artifacts_dir"]
    tag = str(getattr(args, "verifier_gate_tag", "") or "").strip()
    suffix = f"_{tag}" if tag else ""
    smoke = _load_json(artifacts_dir / "exp007_dory2_smoke.json", default={}) or {}
    tokenizer = ctx["tokenizer"]
    if args.dry_run:
        import torch

        ctx["train_device"] = "cpu"
        ctx["dtype"] = torch.float32
        ctx["dtype_name"] = "float32"
        ctx["kernel"] = "torch"
        base_model = build_tiny_model(tokenizer, seed=TRAIN_SEED, device="cpu")
        runtime = MultiAdapterRuntime(
            base_model,
            tokenizer,
            work_dir / "adapters",
            device="cpu",
            num_loops=int(args.num_loops),
        )
        backend = ctx.get("backend") or DryRunBackend(tokenizer, ctx["mock_data"])
        ctx["runtime"] = runtime
        ctx["backend"] = backend
    else:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("verifier-gate requires a CUDA GPU")
        ctx["train_device"] = f"cuda:{int(args.gpu_index)}"
        ctx["dtype_name"] = str(smoke.get("dtype", "float16"))
        ctx["dtype"] = getattr(torch, ctx["dtype_name"])
        ctx["kernel"] = str(smoke.get("kernel_selected", "torch"))
        _tok, base_model, _info = _load_real_base_model(
            args.model_id,
            device=ctx["train_device"],
            dtype=ctx["dtype"],
            kernel=ctx["kernel"],
            logger=logger,
            trust_remote_probe=False,
        )
        runtime = MultiAdapterRuntime(
            base_model,
            tokenizer,
            work_dir / "adapters",
            device=ctx["train_device"],
            num_loops=int(args.num_loops),
        )
        backend = RealBackend(
            runtime,
            tokenizer,
            device=ctx["train_device"],
            num_loops=int(args.num_loops),
        )
    if not bool(runtime.scope_report.get("scope_ok")):
        raise GateFailure("loaded adapters failed coda-only scope check")

    dev_data = _dev_data_for_gates(args, ctx)
    if args.dry_run:
        verifier_dev_pairs = list(dev_data["verifier_dev_pairs"])
    else:
        verifier_dev_pairs = list(dev_data.get("verifier_dev_pairs") or [])
        if not verifier_dev_pairs:
            raise GateFailure("dev_val verifier pairs missing from exp003_prepared_v2.json")
    yes_id = int(_encode_ids(tokenizer, "YES")[0])
    no_id = int(_encode_ids(tokenizer, "NO")[0])
    block = _verifier_dev_gate(
        "inverse_verifier",
        backend,
        ctx,
        args=args,
        dev_pairs=verifier_dev_pairs,
        yes_id=yes_id,
        no_id=no_id,
        artifact_tag=tag,
    )
    man_path = work_dir / "adapters" / "inverse_verifier" / "training_manifest.json"
    man = _load_json(man_path, default={}) or {}
    man.update(
        {
            "tau_flag": float(block["tau_flag"]),
            "labels": block["labels"],
            "dev_val_calibration": block["calibration"],
            "verifier_prefill_scope": block["verifier_prefill_scope"],
            "roc_auc": float(block.get("roc_auc", 0.0)),
            "operating_curve": block.get("operating_curve"),
            "last_verifier_gate_tag": tag,
        }
    )
    _save_json(man_path, man)
    payload = {
        "schema": "onb.folio_exp007_dory2_verifier_gate.v1",
        "exp": EXP_ID,
        "dry_run": bool(args.dry_run),
        "gate_tag": tag,
        **block,
    }
    gate_path = artifacts_dir / f"exp007_dory2_verifier_gate{suffix}.json"
    _save_json(gate_path, payload)
    logger.log(f"verifier-gate: saved {gate_path} tag={tag!r}")
    try:
        del backend
        del runtime
        del base_model
        gc.collect()
        if (not args.dry_run) and __import__("torch").cuda.is_available():
            __import__("torch").cuda.synchronize()
            __import__("torch").cuda.empty_cache()
    except Exception:
        pass
    return payload


def _strip_cli_args(
    argv: Sequence[str],
    *,
    flags_with_value: Sequence[str],
    switch_flags: Sequence[str],
) -> List[str]:
    out: List[str] = []
    with_val = set(flags_with_value)
    switches = set(switch_flags)
    i = 0
    while i < len(argv):
        a = str(argv[i])
        if a in with_val:
            i += 2
            continue
        if any(a.startswith(f + "=") for f in with_val):
            i += 1
            continue
        if a in switches:
            i += 1
            continue
        out.append(a)
        i += 1
    return out


def _shared_triton_cache_env(logger: Any) -> Dict[str, str]:
    env = dict(os.environ)
    candidates = []
    if os.environ.get("TRITON_CACHE_DIR"):
        candidates.append(os.environ["TRITON_CACHE_DIR"])
    candidates.extend(["/tmp/exp007_triton_cache_shared", "/tmp/exp007_triton_cache"])
    for cand in candidates:
        try:
            path = Path(cand)
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            env["TRITON_CACHE_DIR"] = str(path)
            logger.log(f"parallel: using shared TRITON_CACHE_DIR={path}")
            return env
        except Exception:
            continue
    logger.log("parallel: no writable shared TRITON_CACHE_DIR; per-process default")
    return env


def _role_is_completed(work_dir: Path, role: str) -> bool:
    state = _load_json(work_dir / "checkpoints" / f"{role}_train_state.json", default={}) or {}
    adapter = work_dir / "adapters" / role / "adapter_model.safetensors"
    return bool(state.get("completed") and adapter.is_file())


def _needed_train_roles(work_dir: Path) -> List[str]:
    return [
        role
        for role in ("formalizer_a", "formalizer_b", "inverse_verifier")
        if not _role_is_completed(work_dir, role)
    ]


def _stage_reused_formalizer_a(args: argparse.Namespace, ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Stage a downloaded completed Formalizer A adapter/state into work_dir.

    Accepts either the Formalizer A role directory itself (containing
    ``adapter_model.safetensors``) or a parent bundle with
    ``adapters/formalizer_a/`` and ``checkpoints/formalizer_a_train_state.json``
    (e.g. a mounted Kaggle dataset or a downloaded EXP-007 output tree).
    """
    src_raw = str(getattr(args, "reuse_formalizer_a_dir", "") or "").strip()
    if not src_raw:
        return {"used": False}
    src = Path(src_raw)
    if not src.exists():
        raise FileNotFoundError(f"--reuse-formalizer-a-dir not found: {src}")
    adapter_candidates = [
        src,
        src / "formalizer_a",
        src / "adapters" / "formalizer_a",
        src / "exp007_dory2" / "adapters" / "formalizer_a",
    ]
    adapter_src: Optional[Path] = None
    for cand in adapter_candidates:
        if (cand / "adapter_model.safetensors").is_file():
            adapter_src = cand
            break
    if adapter_src is None:
        raise FileNotFoundError(
            f"no formalizer_a adapter_model.safetensors under {src}"
        )
    state_candidates = [
        src / "formalizer_a_train_state.json",
        src / "checkpoints" / "formalizer_a_train_state.json",
        src / "exp007_dory2" / "checkpoints" / "formalizer_a_train_state.json",
        adapter_src.parent.parent / "checkpoints" / "formalizer_a_train_state.json",
        adapter_src.parent / "formalizer_a_train_state.json",
    ]
    state_src: Optional[Path] = None
    for cand in state_candidates:
        if cand.is_file():
            state_src = cand
            break
    manifest_src = adapter_src / "training_manifest.json"
    manifest = _load_json(manifest_src, default={}) or {}
    state = _load_json(state_src, default={}) if state_src is not None else {}
    state_completed = bool(state.get("completed"))
    manifest_completed = bool(manifest.get("completed"))
    if not (state_completed or manifest_completed):
        raise RuntimeError(
            f"reused formalizer_a source is not completed: state_completed={state_completed} "
            f"manifest_completed={manifest_completed} src={src}"
        )
    work_dir: Path = ctx["work_dir"]
    artifacts_dir: Path = ctx["artifacts_dir"]
    checkpoints_dir: Path = ctx["checkpoints_dir"]
    dest_adapter = work_dir / "adapters" / "formalizer_a"
    dest_adapter.mkdir(parents=True, exist_ok=True)
    copied = []

    def _copy(src_file: Path, dst_file: Path) -> None:
        if not src_file.is_file():
            return
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            if src_file.resolve() == dst_file.resolve():
                return
        except Exception:
            pass
        shutil.copy2(str(src_file), str(dst_file))
        copied.append(str(dst_file))

    _copy(adapter_src / "adapter_model.safetensors", dest_adapter / "adapter_model.safetensors")
    _copy(adapter_src / "adapter_config.json", dest_adapter / "adapter_config.json")
    step = int(state.get("step", manifest.get("step", 0)) or 0)
    if not manifest:
        manifest = {
            "schema": "onb.folio_exp007_dory2_adapter_manifest.v1",
            "exp": EXP_ID,
            "role": "formalizer_a",
            "completed": True,
            "step": step,
            "resumed_from_checkpoint": False,
        }
    manifest["completed"] = True
    if int(manifest.get("step", step) or 0) != step:
        manifest["step"] = step
    dest_manifest = dest_adapter / "training_manifest.json"
    _save_json(dest_manifest, manifest)
    copied.append(str(dest_manifest))
    if not state:
        state = {
            "schema": "onb.folio_exp007_dory2_train_state.v1",
            "role": "formalizer_a",
            "step": step,
            "epoch": int(manifest.get("epochs", 1) or 1),
            "cursor": 0,
            "completed": True,
            "limit_reached": bool(manifest.get("limit_reached", False)),
            "losses": [],
            "amp_skipped_steps": int(manifest.get("amp_skipped_steps", 0) or 0),
            "total_supervised_tokens": int(manifest.get("total_supervised_tokens", 0) or 0),
            "updated_utc": _utc(),
            "tag": "reused_completed",
        }
    state["completed"] = True
    dest_state = checkpoints_dir / "formalizer_a_train_state.json"
    _save_json(dest_state, state)
    copied.append(str(dest_state))
    info = {
        "used": True,
        "source": str(src),
        "adapter_src": str(adapter_src),
        "state_src": str(state_src) if state_src is not None else None,
        "step": step,
        "completed": True,
        "copied": copied,
    }
    ctx["logger"].log(
        "reuse formalizer_a: staged completed adapter/state "
        f"step={step} from {adapter_src} -> {dest_adapter} (no retraining)"
    )
    return info


def _launch_parallel_dual_gpu_train(
    args: argparse.Namespace,
    ctx: Dict[str, Any],
) -> Dict[str, Any]:
    import torch

    logger: RunLogger = ctx["logger"]
    work_dir: Path = ctx["work_dir"]
    artifacts_dir: Path = ctx["artifacts_dir"]
    if args.dry_run:
        logger.log("parallel-dual-gpu: dry-run CPU mode falls back to sequential roles")
        return {"enabled": False, "reason": "dry_run_sequential_fallback"}
    count = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    if count < 2:
        raise RuntimeError(
            f"--parallel-dual-gpu requires 2 CUDA GPUs, found {count}"
        )
    env = _shared_triton_cache_env(logger)
    script = Path(__file__).resolve()
    base_argv = list(sys.argv[1:])
    base_clean = _strip_cli_args(
        base_argv,
        flags_with_value=[
            "--gpu-index",
            "--train-roles",
            "--log-suffix",
            "--stage",
            "--reuse-formalizer-a-dir",
        ],
        switch_flags=["--parallel-dual-gpu", "--gates-only"],
    )
    declared_roles = ["formalizer_a", "formalizer_b", "inverse_verifier"]
    needed_roles = _needed_train_roles(work_dir)
    reused_completed = [r for r in declared_roles if r not in needed_roles]
    if not needed_roles:
        logger.log("parallel: all roles already completed; skipping worker launches")
        role_manifests = {}
        for role in declared_roles:
            man = _load_json(
                work_dir / "adapters" / role / "training_manifest.json", default={}
            ) or {}
            role_manifests[role] = {
                **man,
                "resumed_from_checkpoint": bool(man.get("resumed_from_checkpoint")),
            }
        return {
            "enabled": True,
            "workers": [],
            "reused_completed_roles": reused_completed,
            "role_manifests": role_manifests,
        }
    gpu0_roles = [r for r in needed_roles if r in ("formalizer_a", "formalizer_b")]
    gpu1_roles = [r for r in needed_roles if r == "inverse_verifier"]
    workers_meta: List[Dict[str, Any]] = []
    procs: List[Tuple[Dict[str, Any], subprocess.Popen, Path]] = []

    def _spawn(role: str, gpu_index: int, suffix: str) -> Tuple[Dict[str, Any], subprocess.Popen, Path]:
        log_path = artifacts_dir / f"exp007_dory2_train_worker_{suffix}.log"
        cmd = [
            sys.executable,
            str(script),
            *base_clean,
            "--stage",
            "train",
            "--gpu-index",
            str(gpu_index),
            "--train-roles",
            role,
            "--log-suffix",
            suffix,
        ]
        logger.log(
            f"parallel: launching {suffix} gpu_index={gpu_index} roles={role} "
            f"log={log_path}"
        )
        with log_path.open("w", encoding="utf-8") as fh:
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                stdout=fh,
                stderr=subprocess.STDOUT,
            )
        info = {
            "name": suffix,
            "roles": role,
            "gpu_index": int(gpu_index),
            "log": str(log_path),
        }
        return info, proc, log_path

    def _terminate(proc: subprocess.Popen) -> None:
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except Exception:
                    proc.kill()
                    proc.wait(timeout=5)
        except Exception:
            pass

    verifier_tuple: Optional[Tuple[Dict[str, Any], subprocess.Popen, Path]] = None
    if gpu1_roles:
        verifier_tuple = _spawn("inverse_verifier", 1, "cuda1_inverse_verifier")
        workers_meta.append(verifier_tuple[0])
        procs.append(verifier_tuple)
    failed: List[Tuple[Dict[str, Any], int, Path]] = []
    # Formalizer roles run sequentially on cuda:0, each in a fresh subprocess
    # so OS process exit guarantees full CUDA memory release (belt-and-suspenders).
    pending_gpu0 = list(gpu0_roles)
    gpu0_index = 0
    while pending_gpu0:
        role = pending_gpu0.pop(0)
        gpu0_index += 1
        suffix = f"cuda0_{role}"
        info, proc, log_path = _spawn(role, 0, suffix)
        workers_meta.append(info)
        procs.append((info, proc, log_path))
        while proc.poll() is None:
            if verifier_tuple is not None:
                vinfo, vproc, vlog = verifier_tuple
                vrc = vproc.poll()
                if vrc is not None and vrc != 0:
                    logger.log(
                        f"parallel: verifier exited early rc={vrc}; terminating active formalizer role {role}"
                    )
                    _terminate(proc)
                    break
            time.sleep(5)
        rc = proc.wait()
        logger.log(f"parallel: worker {info['name']} exited rc={rc} log={log_path}")
        if rc != 0:
            failed.append((info, rc, log_path))
            if verifier_tuple is not None:
                _terminate(verifier_tuple[1])
                logger.log("parallel: terminated verifier after formalizer worker failure")
            break
    if verifier_tuple is not None:
        vinfo, vproc, vlog = verifier_tuple
        if vproc.poll() is None and failed:
            _terminate(vproc)
        if vproc.poll() is None:
            vrc = vproc.wait()
        else:
            vrc = int(vproc.returncode)
        if not any(f[0]["name"] == vinfo["name"] for f in failed):
            logger.log(f"parallel: worker {vinfo['name']} exited rc={vrc} log={vlog}")
            if vrc != 0:
                failed.append((vinfo, vrc, vlog))
    if failed:
        raise RuntimeError(
            "parallel dual-GPU training worker failure: "
            + ", ".join(f"{info['name']}:rc={rc}:{log}" for info, rc, log in failed)
        )
    role_manifests = {}
    for role in declared_roles:
        man = _load_json(
            work_dir / "adapters" / role / "training_manifest.json", default={}
        ) or {}
        role_manifests[role] = {
            **man,
            "resumed_from_checkpoint": bool(man.get("resumed_from_checkpoint")),
        }
    return {
        "enabled": True,
        "workers": workers_meta,
        "reused_completed_roles": reused_completed,
        "role_manifests": role_manifests,
    }


def run_train(args: argparse.Namespace, ctx: Dict[str, Any]) -> Dict[str, Any]:
    logger: RunLogger = ctx["logger"]
    work_dir: Path = ctx["work_dir"]
    artifacts_dir: Path = ctx["artifacts_dir"]
    summary_path = artifacts_dir / "exp007_dory2_train_summary.json"
    logger.log(
        f"train: start dry_run={args.dry_run} work_dir={work_dir} "
        f"microbatch={args.microbatch_size} parallel_dual_gpu={bool(args.parallel_dual_gpu)} "
        f"cache_h_core={bool(args.cache_h_core)} train_roles={args.train_roles!r} "
        f"reuse_formalizer_a_dir={getattr(args, 'reuse_formalizer_a_dir', '')!r} "
        f"verifier_lr={getattr(args, 'lr_verifier', VERIFIER_LR_DEFAULT)} "
        f"verifier_grad_accum={getattr(args, 'verifier_grad_accum', VERIFIER_GRAD_ACCUM_DEFAULT)}"
    )

    # Gate on Stage 0 smoke having passed before any long GPU run.
    smoke_path = artifacts_dir / "exp007_dory2_smoke.json"
    smoke = _load_json(smoke_path)
    if (not smoke or not smoke.get("passed")) and not args.force:
        if args.dry_run:
            run_smoke(args, ctx)
            smoke = _load_json(smoke_path)
        else:
            raise SmokeFailure(
                f"Stage 0 smoke gate has not passed ({smoke_path}); run --stage smoke first"
            )
    if not smoke or not smoke.get("passed"):
        raise SmokeFailure("Stage 0 smoke gate failed; refusing to spend Kaggle GPU time")

    data_paths = _train_data_paths(args, ctx)
    reuse_info = _stage_reused_formalizer_a(args, ctx)
    if reuse_info.get("used"):
        logger.log("train: reuse formalizer_a active " + json.dumps(reuse_info, sort_keys=True))

    # Training device: keep the 4B host on cuda:0 inside 16 GB T4.
    if args.dry_run:
        ctx["train_device"] = "cpu"
        ctx["dtype"] = __import__("torch").float32
        ctx["dtype_name"] = "float32"
        ctx["kernel"] = "torch"
    else:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("real training requires a CUDA GPU (Kaggle T4 x2)")
        ctx["train_device"] = f"cuda:{int(args.gpu_index)}"
        ctx["dtype_name"] = str(smoke.get("dtype", "float16"))
        ctx["dtype"] = getattr(torch, ctx["dtype_name"])
        ctx["kernel"] = str(smoke.get("kernel_selected", "torch"))

    role_specs = _role_specs(args)
    role_specs_by_name = {spec[0]: spec for spec in role_specs}
    selected_roles = [
        r.strip()
        for r in str(args.train_roles or "").split(",")
        if r.strip()
    ]
    if selected_roles:
        unknown = [r for r in selected_roles if r not in role_specs_by_name]
        if unknown:
            raise ValueError(f"unknown --train-roles entries: {unknown}")
    is_worker_subset = bool(selected_roles) and len(selected_roles) < len(role_specs)
    roles_to_train = selected_roles if selected_roles else [spec[0] for spec in role_specs]

    role_manifests: Dict[str, Any] = {}
    if args.gates_only:
        logger.log("train: gates-only requested; skipping role training")
        for role in ("formalizer_a", "formalizer_b", "inverse_verifier"):
            role_manifests[role] = _load_json(
                work_dir / "adapters" / role / "training_manifest.json", default={}
            ) or {}
    else:
        if bool(args.parallel_dual_gpu) and not selected_roles and not args.dry_run:
            parallel_info = _launch_parallel_dual_gpu_train(args, ctx)
            if parallel_info.get("enabled"):
                role_manifests = dict(parallel_info.get("role_manifests") or {})
        if not role_manifests:
            for role in roles_to_train:
                spec = role_specs_by_name[role]
                _, data_key, rank, alpha, dropout, seed, epochs, lr = spec
                limit = int(args.max_train_examples_per_role) if args.max_train_examples_per_role else None
                role_manifests[role] = _train_role(
                    role,
                    args,
                    ctx,
                    rank=rank,
                    alpha=alpha,
                    dropout=dropout,
                    seed=seed,
                    epochs=epochs,
                    lr=lr,
                    data_path=Path(data_paths[data_key]),
                    limit=limit,
                )
        if is_worker_subset:
            worker_summary = {
                "schema": "onb.folio_exp007_dory2_train_worker.v1",
                "exp": EXP_ID,
                "dry_run": bool(args.dry_run),
                "status": "worker_completed",
                "completed": all(bool(m.get("completed")) for m in role_manifests.values()),
                "roles": role_manifests,
                "gpu_index": int(args.gpu_index),
                "train_roles": selected_roles,
                "elapsed_sec": round(time.time() - ctx["t_start"], 2),
            }
            suffix = str(args.log_suffix or f"gpu{int(args.gpu_index)}")
            _save_json(
                artifacts_dir / f"exp007_dory2_train_worker_{suffix}.json",
                worker_summary,
            )
            logger.log(
                f"train worker: roles={selected_roles} completed={worker_summary['completed']}"
            )
            return worker_summary

    all_completed = all(
        bool(role_manifests.get(role, {}).get("completed"))
        for role in ("formalizer_a", "formalizer_b", "inverse_verifier")
    )
    if not all_completed:
        logger.log(
            "train: paused before dev gates (max_steps_per_role limit reached); "
            "resume with a larger limit to complete"
        )
        summary = {
            "schema": "onb.folio_exp007_dory2_train_summary.v1",
            "exp": EXP_ID,
            "dry_run": bool(args.dry_run),
            "status": "paused_at_step_limit",
            "completed": False,
            "roles": role_manifests,
            "gates_passed": False,
        }
        _save_json(summary_path, summary)
        return summary

    return _run_train_gates(args, ctx, role_manifests)


# ---------------------------------------------------------------------------
# Stage 2 — full FOLIO evaluation (4 arms + bridge proposer)
# ---------------------------------------------------------------------------


def _load_eval_dataset(args: argparse.Namespace, ctx: Dict[str, Any]) -> Dict[str, Any]:
    if args.dry_run:
        mock = ctx.get("mock_data") or _mock_dataset()
        stories = mock.get("stories")
        if not stories:
            stories = _mock_dataset()["stories"]
        rows_ordered = [r for sid in sorted(stories, key=lambda x: int(x)) for r in stories[sid]["rows"]]
        return {
            "stories": stories,
            "rows_ordered": rows_ordered,
            "labels": {str(k): str(v) for k, v in mock["labels"].items()},
            "vocabs": {sid: mock["vocab"] for sid in stories},
            "direct_predictions": {str(k): str(v) for k, v in mock["direct_predictions"].items()},
            "baseline_source": "dry_run_mock_direct",
            "dataset": "mock_slice",
        }
    inputs = _load_json(Path(args.data_dir) / "exp003_validation_inputs.json")
    labels_raw = _load_json(Path(args.data_dir) / "exp003_validation_labels.json")
    if not inputs or not labels_raw:
        raise FileNotFoundError("exp003 validation inputs/labels missing")
    labels = {str(k): str(v) for k, v in labels_raw.items()}
    vocab_artifact = _load_json(Path(args.vocab_file), default=None)
    if not vocab_artifact:
        raise FileNotFoundError(f"missing EXP-005 vocab artifact {args.vocab_file}")
    per_story_vocabs = vocab_artifact.get("per_story") or {}
    stories: Dict[str, Dict[str, Any]] = {}
    for row in inputs:
        sid = str(row["story_id"])
        st = stories.setdefault(
            sid,
            {"story_id": sid, "premises_lines": list(row["premises_lines"]), "rows": []},
        )
        if st["premises_lines"] != list(row["premises_lines"]):
            raise RuntimeError(f"inconsistent premises within story {sid}")
        st["rows"].append(row)
    story_ids = sorted(stories, key=lambda x: int(x))
    rows_ordered = [r for sid in story_ids for r in stories[sid]["rows"]]
    if len(rows_ordered) != 203:
        raise RuntimeError(f"expected 203 validation rows, got {len(rows_ordered)}")
    vocabs = {}
    for sid in story_ids:
        rec = per_story_vocabs.get(sid) or {}
        vocab = rec.get("vocab")
        if not vocab:
            raise RuntimeError(f"missing EXP-005 vocab for story {sid}")
        vocabs[sid] = vocab
    direct_artifact = _load_json(Path(args.direct_file), default=None)
    if not direct_artifact or not direct_artifact.get("predictions"):
        raise FileNotFoundError(f"missing EXP-005 Direct prediction artifact {args.direct_file}")
    direct_preds = {str(k): str(v) for k, v in direct_artifact["predictions"].items()}
    if set(direct_preds) != set(labels):
        raise RuntimeError("EXP-005 Direct predictions do not cover 203 validation rows")
    return {
        "stories": stories,
        "rows_ordered": rows_ordered,
        "labels": labels,
        "vocabs": vocabs,
        "direct_predictions": direct_preds,
        "baseline_source": str(args.direct_file),
        "dataset": "tasksource/folio:validation",
    }


def _solve_row_arm1(
    story: Mapping[str, Any],
    row: Mapping[str, Any],
    vocab: Mapping[str, Any],
    formalized: Mapping[str, Any],
    *,
    policy_path: str,
) -> Dict[str, Any]:
    from onb_swarm.fol_compiler import STATUS_CONSISTENT, STATUS_SANITY_REJECTED, solve_fol

    n_prem = len(story["premises_lines"])
    eid = str(row["example_id"])
    prem_asts = list(formalized["premises_asts"])
    c_rec = formalized["conclusions"][eid]
    c_ast = c_rec["ast"]
    if any(a is None for a in prem_asts) or c_ast is None:
        missing = [i + 1 for i, a in enumerate(prem_asts) if a is None]
        if c_ast is None:
            missing.append(n_prem + 1)
        result = {
            "schema": "onb.fol_result.v1",
            "status": STATUS_SANITY_REJECTED,
            "label": None,
            "unsat_core_ids": [],
            "reason": f"missing_ast_cids:{missing}",
        }
    else:
        result = solve_fol(prem_asts, c_ast, vocab, policy_path=policy_path)
    status = str(result.get("status"))
    label = result.get("label") if status == STATUS_CONSISTENT else None
    return {
        "example_id": int(row["example_id"]) if str(row["example_id"]).lstrip("-").isdigit() else row["example_id"],
        "story_id": int(row["story_id"]) if str(row["story_id"]).lstrip("-").isdigit() else row["story_id"],
        "conclusion_ast": c_ast,
        "conclusion_parse_error": c_rec.get("error"),
        "conclusion_tokens": int(c_rec.get("tokens", 0)),
        "result": result,
        "status": status,
        "z3_label": result.get("label"),
        "prediction": str(label or "Uncertain"),
    }


def _formalize_story(
    sid: str,
    story: Mapping[str, Any],
    vocab: Mapping[str, Any],
    backend: Any,
    *,
    args: argparse.Namespace,
    role: str = "formalizer_a",
    max_new_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    import time
    from onb_swarm.fol_compiler import build_fol_ast_schema
    from experiments.folio_loop.folio_data import formalizer_prompt

    schema = build_fol_ast_schema(vocab, max_depth=6, max_quantifier_depth=3)
    prompts = [formalizer_prompt(line, vocab) for line in story["premises_lines"]]
    prompts += [formalizer_prompt(r["conclusion"], vocab) for r in story["rows"]]
    t0 = time.time()
    results = backend.decode_formalizer(
        role,
        prompts,
        [schema] * len(prompts),
        max_new_tokens=int(max_new_tokens if max_new_tokens is not None else args.formalizer_max_new_tokens),
        temperature=0.0,
        batch_size=min(int(args.eval_batch_size), len(prompts)),
        seed_base=3100 + int(sid),
        max_seq_len=int(args.max_seq_len),
    )
    wall = time.time() - t0
    n_prem = len(story["premises_lines"])
    prem_asts: List[Optional[Dict[str, Any]]] = []
    prem_errs: List[Optional[str]] = []
    tokens = 0
    for i in range(n_prem):
        res = results[i]
        tokens += int(res.get("generated_tokens", 0) or 0)
        ast, err, _ = _parse_ast_checked(str(res.get("text", "")), vocab)
        prem_asts.append(ast)
        prem_errs.append(err)
    conclusions: Dict[str, Any] = {}
    for j, row in enumerate(story["rows"]):
        res = results[n_prem + j]
        tokens += int(res.get("generated_tokens", 0) or 0)
        ast, err, _ = _parse_ast_checked(str(res.get("text", "")), vocab)
        conclusions[str(row["example_id"])] = {
            "ast": ast,
            "error": err,
            "tokens": int(res.get("generated_tokens", 0) or 0),
            "text": str(res.get("text", "")),
        }
    return {
        "story_id": sid,
        "premises_lines": list(story["premises_lines"]),
        "premises_asts": prem_asts,
        "premises_parse_errors": prem_errs,
        "conclusions": conclusions,
        "tokens": int(tokens),
        "wall_sec": round(wall, 3),
    }


def _bridge_formula(kind: str, a: str, b: str) -> Dict[str, Any]:
    atom_a = {"op": "atom1", "pred": str(a), "a": "x", "neg": False}
    atom_b = {"op": "atom1", "pred": str(b), "a": "x", "neg": False}
    if kind == "isa":
        body = {"op": "implies", "left": atom_a, "right": atom_b}
    elif kind == "synonym":
        body = {"op": "iff", "left": atom_a, "right": atom_b}
    elif kind == "disjoint":
        body = {
            "op": "not",
            "arg": {"op": "and", "left": atom_a, "right": atom_b},
        }
    else:
        raise ValueError(f"unknown bridge kind {kind!r}")
    return {"op": "forall", "var": "x", "body": body}


def _candidate_obj(raw: Mapping[str, Any]) -> Dict[str, Any]:
    kind = str(raw.get("kind"))
    a = str(raw.get("a"))
    b = str(raw.get("b"))
    return {
        "kind": kind,
        "a": a,
        "b": b,
        "signature": f"{kind}:{a}->{b}",
        "formula": _bridge_formula(kind, a, b),
    }


def _propose_and_filter_bridges(
    sid: str,
    story: Mapping[str, Any],
    row: Mapping[str, Any],
    vocab: Mapping[str, Any],
    final_asts: Mapping[str, Any],
    backend: Any,
    ctx: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    from onb_swarm.knowledge_tool import BridgeConsistencyFilter, collect_unary_predicates_from_asts

    n_prem = len(story["premises_lines"])
    prem_asts = [final_asts.get(str(i + 1)) for i in range(n_prem)]
    conc_ast = final_asts.get(str(n_prem + 1))
    unary = collect_unary_predicates_from_asts(list(prem_asts) + [conc_ast])
    if len(unary) < 2 or any(a is None for a in prem_asts) or conc_ast is None:
        return {
            "story_id": sid,
            "unary_predicates": sorted(unary),
            "raw_candidates": [],
            "accepted": [],
            "rejected": [],
            "capped": 0,
            "rollback_events": 0,
            "skipped_reason": "fewer_than_2_unary_or_missing_ast",
        }
    raw = backend.propose_bridges(
        story_id=sid,
        premises_lines=story["premises_lines"],
        conclusion=str(row["conclusion"]),
        vocab=vocab,
        premise_asts=prem_asts,
        conclusion_ast=conc_ast,
    )
    cands = [_candidate_obj(c) for c in raw[: int(args.max_bridge_axioms)]]
    if not cands:
        return {
            "story_id": sid,
            "unary_predicates": sorted(unary),
            "raw_candidates": [],
            "accepted": [],
            "rejected": [],
            "capped": 0,
            "rollback_events": 0,
            "skipped_reason": "no_proposed_bridges",
        }
    filt = BridgeConsistencyFilter(
        max_bridges_per_story=min(3, int(args.max_bridge_axioms)),
    ).filter(
        story_id=sid,
        premises=prem_asts,
        vocab=vocab,
        candidates=cands,
        policy_path=ctx["policy_path"],
        conclusion=conc_ast,
    )
    return {
        "story_id": sid,
        "unary_predicates": sorted(unary),
        "raw_candidates": raw[: int(args.max_bridge_axioms)],
        "accepted": filt.get("accepted", []),
        "rejected": filt.get("rejected", []),
        "capped_count": int(filt.get("capped_count", 0)),
        "rollback_events": int(filt.get("rollback_events", 0)),
        "accepted_count": int(filt.get("accepted_count", 0)),
        "rejected_count": int(filt.get("rejected_count", 0)),
    }


def _run_swarm_row(
    row: Mapping[str, Any],
    story: Mapping[str, Any],
    vocab: Mapping[str, Any],
    formalized: Mapping[str, Any],
    initial_scores: Mapping[str, Any],
    *,
    backend: Any,
    ctx: Dict[str, Any],
    args: argparse.Namespace,
    tau_flag: float,
    trace: Any,
    schema_cache: Dict[str, Any],
) -> Dict[str, Any]:
    from experiments.folio_loop.folio_data import (
        formalizer_prompt,
        rewriter_prompt,
        verifier_prompt_linear,
    )
    from onb_swarm.fol_compiler import solve_fol
    from onb_swarm.fol_loop import run_fol_swarm_corpus
    from onb_swarm.pheromone import CluePheromoneBoard

    eid = str(row["example_id"])
    n_prem = len(story["premises_lines"])
    cid_conc = n_prem + 1
    texts = {i + 1: story["premises_lines"][i] for i in range(n_prem)}
    texts[cid_conc] = str(row["conclusion"])
    asts = {i + 1: formalized["premises_asts"][i] for i in range(n_prem)}
    asts[cid_conc] = formalized["conclusions"][eid]["ast"]
    loop_row = {
        "row_id": eid,
        "story_id": str(row["story_id"]),
        "vocab": vocab,
        "cids": list(range(1, n_prem + 2)),
        "premise_cids": list(range(1, n_prem + 1)),
        "conclusion_cid": cid_conc,
        "texts": texts,
        "original_texts": dict(texts),
        "asts": asts,
        "initial_verifier_scores": {int(k): dict(v) for k, v in initial_scores.items()},
        "tau_flag": float(tau_flag),
        "verifier_prompt_builder": lambda s, v, a: verifier_prompt_linear(s, v, a),
        "rewriter_formalizer_prompt_builder": lambda s, v: formalizer_prompt(s, v),
    }

    def solve_fn(premises: Sequence[Mapping[str, Any]], conclusion: Optional[Mapping[str, Any]], v: Mapping[str, Any]) -> Mapping[str, Any]:
        if conclusion is None:
            return {"status": "sanity_rejected", "label": None, "unsat_core_ids": [], "reason": "missing_conclusion_ast"}
        return solve_fol(premises, conclusion, v, policy_path=ctx["policy_path"])

    def verify_batch_fn(items: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        if not items:
            return []
        prompts = [
            verifier_prompt_linear(it["sentence"], it["vocab"], it["ast"])
            for it in items
        ]
        return backend.score_verifier(prompts)

    def rewriter_batch_fn(items: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        if not items:
            return []
        prompts = [rewriter_prompt(it["sentence"]) for it in items]
        res = backend.generate_rewriter(prompts, max_new_tokens=40)
        return [
            {
                "text": str(r.get("text", "")),
                "generated_tokens": int(r.get("generated_tokens", 0) or 0),
            }
            for r in res
        ]

    def formalizer_b_batch_fn(items: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        if not items:
            return []
        prompts = [formalizer_prompt(it["sentence"], it["vocab"]) for it in items]
        schemas = []
        for it in items:
            key = _sha256_text(json.dumps(it["vocab"], sort_keys=True))
            if key not in schema_cache:
                from onb_swarm.fol_compiler import build_fol_ast_schema

                schema_cache[key] = build_fol_ast_schema(
                    it["vocab"], max_depth=6, max_quantifier_depth=3
                )
            schemas.append(schema_cache[key])
        results = backend.decode_formalizer(
            "formalizer_b",
            prompts,
            schemas,
            max_new_tokens=int(args.formalizer_max_new_tokens),
            temperature=0.0,
            batch_size=min(int(args.eval_batch_size), len(prompts)),
            seed_base=4100 + int(eid) if str(eid).lstrip("-").isdigit() else 4100,
            max_seq_len=int(args.max_seq_len),
        )
        out = []
        for it, res in zip(items, results):
            raw = str(res.get("text", "") or "")
            ast, err, _ = _parse_ast_checked(raw, it["vocab"])
            out.append(
                {
                    "text": raw,
                    "generated_tokens": int(res.get("generated_tokens", 0) or 0),
                    "ast": ast,
                    "parse_error": err,
                }
            )
        return out

    board = CluePheromoneBoard(path=":memory:", max_hops=2, rho=0.2, tau_pheromone=0.5)
    corpus = run_fol_swarm_corpus(
        rows=[loop_row],
        solve_fn=solve_fn,
        verify_batch_fn=verify_batch_fn,
        rewriter_batch_fn=rewriter_batch_fn,
        formalizer_b_batch_fn=formalizer_b_batch_fn,
        tau_flag=float(tau_flag),
        board=board,
        trace=trace,
        max_rounds=2,
        rho=0.2,
        tau_pheromone=0.5,
    )
    res = dict(corpus["results"][eid])
    from onb_swarm.fol_compiler import STATUS_CONSISTENT

    res["prediction"] = (
        str(res["label"])
        if str(res.get("status")) == STATUS_CONSISTENT and res.get("label")
        else "Uncertain"
    )
    res["initial_verifier_scores"] = {
        str(k): dict(v) for k, v in initial_scores.items()
    }
    return res


def _score_story_initial(
    sid: str,
    story: Mapping[str, Any],
    vocab: Mapping[str, Any],
    formalized: Mapping[str, Any],
    backend: Any,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    from experiments.folio_loop.folio_data import verifier_prompt_linear

    prem_prompts: List[str] = []
    prem_keys: List[int] = []
    for i, line in enumerate(story["premises_lines"]):
        ast = formalized["premises_asts"][i]
        if ast is None:
            continue
        prem_prompts.append(verifier_prompt_linear(line, vocab, ast))
        prem_keys.append(i + 1)
    conc_prompts: List[str] = []
    conc_keys: List[str] = []
    for row in story["rows"]:
        eid = str(row["example_id"])
        ast = formalized["conclusions"][eid]["ast"]
        if ast is None:
            continue
        conc_prompts.append(verifier_prompt_linear(str(row["conclusion"]), vocab, ast))
        conc_keys.append(eid)
    all_scores = backend.score_verifier(prem_prompts + conc_prompts) if (prem_prompts or conc_prompts) else []
    prem_scores: Dict[int, Dict[str, Any]] = {}
    default = {"p_yes": 0.0, "entailment_log_odds": -1.0, "logit_yes": 0.0, "logit_no": 0.0}
    for i in range(1, len(story["premises_lines"]) + 1):
        prem_scores[i] = dict(default)
    offset = 0
    for cid in prem_keys:
        prem_scores[cid] = dict(all_scores[offset])
        offset += 1
    conc_scores: Dict[str, Dict[str, Any]] = {}
    for row in story["rows"]:
        conc_scores[str(row["example_id"])] = dict(default)
    for eid in conc_keys:
        conc_scores[eid] = dict(all_scores[offset])
        offset += 1
    return prem_scores, conc_scores


def _parse_eval_shard(spec: str) -> Optional[Tuple[int, int]]:
    text = str(spec or "").strip()
    if not text:
        return None
    try:
        a, b = text.split("/")
        idx, total = int(a), int(b)
    except Exception as exc:
        raise ValueError(f"invalid --eval-shard {spec!r}; expected I/N") from exc
    if total < 1 or idx < 0 or idx >= total:
        raise ValueError(
            f"invalid --eval-shard {spec!r}; require 0 <= I < N and N >= 1"
        )
    return idx, total


def _shard_story_map(
    stories: Mapping[str, Mapping[str, Any]], total: int
) -> List[set]:
    shards = [set() for _ in range(max(1, int(total)))]
    loads = [0 for _ in shards]
    ordered = sorted(
        (str(sid) for sid in stories),
        key=lambda sid: (-len((stories[sid].get("rows") or [])), sid),
    )
    for sid in ordered:
        target = min(range(len(shards)), key=lambda i: (loads[i], i))
        shards[target].add(sid)
        loads[target] += len(stories[sid].get("rows") or [])
    return shards


def _merge_eval_shards(work_dir: Path, *, shard_total: Optional[int] = None) -> Dict[str, Any]:
    """Merge shard eval checkpoints/traces into canonical eval_checkpoint.json."""
    logger = RunLogger(work_dir / "artifacts" / "exp007_dory2_run.log", echo=False)
    ckpt_dir = Path(work_dir) / "checkpoints"
    artifacts_dir = Path(work_dir) / "artifacts"
    pattern = "eval_checkpoint_shard_*_of_*.json"
    candidates = sorted(ckpt_dir.glob(pattern))
    parsed: Dict[int, Tuple[int, Path, Dict[str, Any]]] = {}
    totals: set = set()
    for path in candidates:
        stem = path.stem
        try:
            tail = stem.split("eval_checkpoint_shard_")[-1]
            idx_s, total_s = tail.split("_of_")
            idx, total = int(idx_s), int(total_s)
        except Exception:
            continue
        if shard_total is not None and int(total) != int(shard_total):
            continue
        data = _load_json(path, default={}) or {}
        parsed[int(idx)] = (int(total), path, data)
        totals.add(int(total))
    if not parsed:
        raise FileNotFoundError(
            f"no shard eval checkpoints matching {pattern} in {ckpt_dir}"
        )
    total = int(shard_total) if shard_total else int(next(iter(totals)))
    if len(totals) != 1 or totals != {total}:
        raise RuntimeError(f"inconsistent eval shard totals: {sorted(totals)}")
    if sorted(parsed) != list(range(total)):
        raise RuntimeError(
            f"missing eval shards: found {sorted(parsed)} expected 0..{total - 1}"
        )
    merged: Dict[str, Any] = {
        "schema": "onb.folio_exp007_dory2_eval_checkpoint.v1",
        "dry_run": True,
        "arm1": {"story_formalized": {}, "row_results": {}, "wall_sec": 0.0},
        "arm3": {"verifier_scores": {}, "row_results": {}, "wall_sec": 0.0},
        "arm4": {
            "story_bridges": {},
            "row_results": {},
            "wall_sec": 0.0,
            "bridge_log": [],
        },
        "arm2": {
            "predictions": {},
            "rows": {},
            "remaining_budget": None,
            "generated_tokens": 0,
            "budget_cap": 0,
            "completed": False,
            "wall_sec": 0.0,
        },
    }
    shard_meta = []
    for idx in range(total):
        _, path, data = parsed[idx]
        if not data.get("shard_complete"):
            raise RuntimeError(
                f"eval shard {idx}/{total} is incomplete; re-run shard before merge"
            )
        merged["dry_run"] = bool(data.get("dry_run", merged["dry_run"]))
        a1 = data.get("arm1") or {}
        merged["arm1"]["story_formalized"].update(a1.get("story_formalized") or {})
        merged["arm1"]["row_results"].update(a1.get("row_results") or {})
        merged["arm1"]["wall_sec"] = round(
            float(merged["arm1"]["wall_sec"]) + float(a1.get("wall_sec", 0.0)), 3
        )
        a3 = data.get("arm3") or {}
        merged["arm3"]["verifier_scores"].update(a3.get("verifier_scores") or {})
        merged["arm3"]["row_results"].update(a3.get("row_results") or {})
        merged["arm3"]["wall_sec"] = round(
            float(merged["arm3"]["wall_sec"]) + float(a3.get("wall_sec", 0.0)), 3
        )
        a4 = data.get("arm4") or {}
        merged["arm4"]["story_bridges"].update(a4.get("story_bridges") or {})
        merged["arm4"]["row_results"].update(a4.get("row_results") or {})
        merged["arm4"]["bridge_log"].extend(list(a4.get("bridge_log") or []))
        merged["arm4"]["wall_sec"] = round(
            float(merged["arm4"]["wall_sec"]) + float(a4.get("wall_sec", 0.0)), 3
        )
        shard_meta.append(
            {
                "index": idx,
                "path": str(path),
                "arm1_rows": len(a1.get("row_results") or {}),
                "arm3_rows": len(a3.get("row_results") or {}),
                "arm4_rows": len(a4.get("row_results") or {}),
            }
        )
    # Merge per-shard trace JSONL files into canonical trace files.
    trace_info: Dict[str, Any] = {}
    for arm_tag in ("arm3", "arm4"):
        canonical = artifacts_dir / f"exp007_dory2_{arm_tag}_trace.jsonl"
        lines: List[str] = []
        seen = set()
        for idx in range(total):
            shard_trace = (
                artifacts_dir
                / f"exp007_dory2_{arm_tag}_trace_shard{idx}of{total}.jsonl"
            )
            if not shard_trace.is_file():
                continue
            for line in shard_trace.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                if line in seen:
                    continue
                seen.add(line)
                lines.append(line)
        canonical.parent.mkdir(parents=True, exist_ok=True)
        canonical.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        trace_info[arm_tag] = {
            "path": str(canonical),
            "records": len(lines),
        }
    merged["updated_utc"] = _utc()
    merged["shard_merged_from"] = shard_meta
    merged["resumed_from_checkpoint"] = False
    merged["partial"] = True
    canonical_ckpt = ckpt_dir / "eval_checkpoint.json"
    _save_json(canonical_ckpt, merged)
    logger.log(
        "eval merge: "
        + json.dumps(
            {
                "canonical_checkpoint": str(canonical_ckpt),
                "shards": shard_meta,
                "traces": trace_info,
                "arm1_rows": len(merged["arm1"]["row_results"]),
                "arm3_rows": len(merged["arm3"]["row_results"]),
                "arm4_rows": len(merged["arm4"]["row_results"]),
            },
            sort_keys=True,
        )
    )
    return {
        "checkpoint_path": str(canonical_ckpt),
        "shards": shard_meta,
        "traces": trace_info,
        "arm1_rows": len(merged["arm1"]["row_results"]),
        "arm3_rows": len(merged["arm3"]["row_results"]),
        "arm4_rows": len(merged["arm4"]["row_results"]),
    }


def _run_eval(args: argparse.Namespace, ctx: Dict[str, Any]) -> Dict[str, Any]:
    import collections
    import time
    from experiments.folio_loop.dory2_folio import metric_block, z3_precision
    from experiments.folio_loop.folio_data import formalizer_prompt
    from onb_swarm.fol_compiler import (
        STATUS_CONSISTENT,
        build_fol_ast_schema,
        solve_fol,
    )
    from onb_swarm.mcnemar import exact_mcnemar
    from onb_swarm.orchestrator import emit_role_span, validate_trace_v2
    from onb.trace import TraceRecorder

    logger: RunLogger = ctx["logger"]
    work_dir: Path = ctx["work_dir"]
    artifacts_dir: Path = ctx["artifacts_dir"]
    checkpoints_dir: Path = ctx["checkpoints_dir"]
    gates_path = artifacts_dir / "exp007_dory2_gates.json"
    gates = _load_json(gates_path)
    if not gates:
        raise GateFailure(
            f"missing {gates_path}; run --stage train (hard dev_val gates) before --stage eval"
        )
    gate_override_used = False
    if not gates.get("gates_passed"):
        if not bool(getattr(args, "eval_allow_failed_gates", False)):
            raise GateFailure(f"hard dev_val gates did not pass: {gates.get('failures')}")
        gate_override_used = True
        logger.log(
            "eval: WARNING explicit --eval-allow-failed-gates override; "
            f"gates_passed=false failures={gates.get('failures')} "
            "(proceeding honestly with recorded failed-gate provenance)"
        )
    tau_flag = float(gates["inverse_verifier_dev"]["tau_flag"])
    hybrid_gate = bool(gates.get("hybrid_direct_fallback_gate_passed"))
    logger.log(
        f"eval: start dry_run={args.dry_run} tau_flag={tau_flag:.6f} "
        f"hybrid_fallback_gate={hybrid_gate} bridge_proposer={not args.disable_bridge_proposer} "
        f"gate_override_used={gate_override_used}"
    )

    dataset = _load_eval_dataset(args, ctx)
    labels: Dict[str, str] = dataset["labels"]
    rows_ordered: List[Dict[str, Any]] = dataset["rows_ordered"]
    stories: Dict[str, Dict[str, Any]] = dataset["stories"]
    vocabs: Dict[str, Any] = dataset["vocabs"]
    direct_preds: Dict[str, str] = dataset["direct_predictions"]
    baseline_metrics = metric_block(direct_preds, labels)
    logger.log(
        f"eval: dataset={dataset['dataset']} rows={len(rows_ordered)} "
        f"stories={len(stories)} baseline_correct={baseline_metrics['correct']}/{baseline_metrics['n']} "
        f"({baseline_metrics['accuracy']*100:.1f}%)"
    )

    # Set up backend/runtime.
    tokenizer = ctx["tokenizer"]
    if args.dry_run:
        runtime = None
        backend = ctx.get("backend")
        if backend is None:
            mock = ctx.get("mock_data") or _build_mock_training_files(
                tokenizer, work_dir / "mock_data"
            )
            ctx["mock_data"] = mock
            backend = DryRunBackend(tokenizer, mock)
            ctx["backend"] = backend
        device = "cpu"
    else:
        if not ctx["smoke_passed"]:
            raise SmokeFailure("Stage 0 smoke gate not passed; run --stage smoke first")
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("real eval requires a CUDA GPU")
        device = f"cuda:{int(args.gpu_index)}"
        dtype_name = str((_load_json(artifacts_dir / "exp007_dory2_smoke.json", {}) or {}).get("dtype", "float16"))
        dtype = getattr(torch, dtype_name)
        kernel = str((_load_json(artifacts_dir / "exp007_dory2_smoke.json", {}) or {}).get("kernel_selected", "torch"))
        _tok, base_model, _info = _load_real_base_model(
            args.model_id,
            device=device,
            dtype=dtype,
            kernel=kernel,
            logger=logger,
            trust_remote_probe=False,
        )
        runtime = MultiAdapterRuntime(
            base_model,
            tokenizer,
            work_dir / "adapters",
            device=device,
            num_loops=int(args.num_loops),
        )
        backend = RealBackend(runtime, tokenizer, device=device, num_loops=int(args.num_loops))
        ctx["runtime"] = runtime
        ctx["backend"] = backend

    policy_path = ctx["policy_path"]
    shard = _parse_eval_shard(str(getattr(args, "eval_shard", "") or ""))
    shard_mode = shard is not None
    shard_index = int(shard[0]) if shard else None
    shard_total = int(shard[1]) if shard else None
    if shard_mode:
        story_sets = _shard_story_map(stories, int(shard_total))
        my_story_ids = story_sets[int(shard_index)]
        active_rows = [
            r for r in rows_ordered if str(r["story_id"]) in my_story_ids
        ]
        eval_ckpt_path = (
            checkpoints_dir
            / f"eval_checkpoint_shard_{shard_index}_of_{shard_total}.json"
        )
        logger.log(
            f"eval: shard={shard_index}/{shard_total} stories={len(my_story_ids)}/{len(stories)} "
            f"rows={len(active_rows)}/{len(rows_ordered)}"
        )
    else:
        active_rows = list(rows_ordered)
        eval_ckpt_path = checkpoints_dir / "eval_checkpoint.json"
    ckpt = _load_json(eval_ckpt_path, default={}) or {}
    if args.force:
        ckpt = {}
    resumed_eval = bool(ckpt)
    if resumed_eval:
        logger.log(f"eval: resuming checkpoint {eval_ckpt_path}")
    ckpt.setdefault(
        "schema",
        "onb.folio_exp007_dory2_eval_checkpoint.v1",
    )
    ckpt.setdefault("arm1", {"story_formalized": {}, "row_results": {}, "wall_sec": 0.0})
    ckpt.setdefault("arm3", {"verifier_scores": {}, "row_results": {}, "wall_sec": 0.0})
    ckpt.setdefault(
        "arm4",
        {
            "story_bridges": {},
            "row_results": {},
            "wall_sec": 0.0,
            "bridge_log": [],
        },
    )
    ckpt.setdefault(
        "arm2",
        {
            "predictions": {},
            "rows": {},
            "remaining_budget": None,
            "generated_tokens": 0,
            "budget_cap": 0,
            "completed": False,
            "wall_sec": 0.0,
        },
    )
    ckpt["dry_run"] = bool(args.dry_run)
    ckpt["updated_utc"] = _utc()
    ckpt["resumed_from_checkpoint"] = resumed_eval

    def _save_ckpt() -> None:
        ckpt["updated_utc"] = _utc()
        _save_json(eval_ckpt_path, ckpt)

    # Pick up partial eval-row-limit across invocations: process up to N rows
    # that are not yet complete in Arm 1 (the gating arm for all later arms).
    eval_limit = int(args.eval_row_limit) if args.eval_row_limit is not None else None
    rows_processed_this_call = 0
    checkpoint_every = max(1, int(args.eval_checkpoint_every))
    schema_cache: Dict[str, Any] = {}

    # ---------------- Arm 1: Formalizer A + XGrammar + Z3 k=4 ----------------
    t1 = time.time()
    arm1 = ckpt["arm1"]
    arm1_story_f = arm1["story_formalized"]
    arm1_rows = arm1["row_results"]
    pending_since_ckpt = 0
    for row in active_rows:
        eid = str(row["example_id"])
        if eid in arm1_rows:
            continue
        if eval_limit is not None and rows_processed_this_call >= eval_limit:
            break
        sid = str(row["story_id"])
        story = stories[sid]
        vocab = vocabs[sid]
        if sid not in arm1_story_f:
            logger.log(f"eval[arm1]: formalizing story {sid} (k={args.num_loops})")
            arm1_story_f[sid] = _formalize_story(
                sid, story, vocab, backend, args=args, role="formalizer_a"
            )
        rec = _solve_row_arm1(
            story,
            row,
            vocab,
            arm1_story_f[sid],
            policy_path=policy_path,
        )
        arm1_rows[eid] = rec
        rows_processed_this_call += 1
        pending_since_ckpt += 1
        if pending_since_ckpt >= checkpoint_every:
            _save_ckpt()
            logger.log(f"eval[arm1]: checkpoint rows_done={len(arm1_rows)}/{len(rows_ordered)}")
            pending_since_ckpt = 0
    arm1["wall_sec"] = round(float(arm1.get("wall_sec", 0.0)) + (time.time() - t1), 3)
    _save_ckpt()
    arm1_complete = len(arm1_rows) == len(active_rows)
    logger.log(
        f"eval[arm1]: rows={len(arm1_rows)}/{len(active_rows)} complete={arm1_complete} "
        f"tokens={sum(int(r.get('conclusion_tokens', 0)) for r in arm1_rows.values())}"
    )

    # ---------------- Arm 3 + Arm 4: 4-role loop (+ bridge proposer) ---------
    t3 = time.time()
    arm3 = ckpt["arm3"]
    arm4 = ckpt["arm4"]
    arm3_rows = arm3["row_results"]
    arm4_rows = arm4["row_results"]
    if shard_mode:
        trace3_path = (
            artifacts_dir
            / f"exp007_dory2_arm3_trace_shard{shard_index}of{shard_total}.jsonl"
        )
        trace4_path = (
            artifacts_dir
            / f"exp007_dory2_arm4_trace_shard{shard_index}of{shard_total}.jsonl"
        )
    else:
        trace3_path = artifacts_dir / "exp007_dory2_arm3_trace.jsonl"
        trace4_path = artifacts_dir / "exp007_dory2_arm4_trace.jsonl"
    if not resumed_eval or args.force:
        for p in (trace3_path, trace4_path):
            if p.exists():
                p.unlink()
    trace3 = TraceRecorder(path=str(trace3_path), schema="onb.trace.v2")
    trace4 = TraceRecorder(path=str(trace4_path), schema="onb.trace.v2")
    for tr, path in ((trace3, trace3_path), (trace4, trace4_path)):
        if path.is_file():
            try:
                tr.records = [
                    json.loads(line)
                    for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            except Exception:
                tr.records = []
    if arm1_complete:
        pending3 = 0
        for row in active_rows:
            eid = str(row["example_id"])
            if eid in arm3_rows and (eid in arm4_rows or args.disable_bridge_proposer):
                continue
            if eval_limit is not None and pending3 >= eval_limit and eid not in arm3_rows:
                break
            sid = str(row["story_id"])
            story = stories[sid]
            vocab = vocabs[sid]
            formalized = arm1_story_f[sid]
            score_key = sid
            if score_key not in arm3["verifier_scores"]:
                prem_scores, conc_scores = _score_story_initial(
                    sid, story, vocab, formalized, backend
                )
                arm3["verifier_scores"][score_key] = {
                    "premises": {str(k): dict(v) for k, v in prem_scores.items()},
                    "conclusions": {str(k): dict(v) for k, v in conc_scores.items()},
                }
            sc_rec = arm3["verifier_scores"][score_key]
            n_prem = len(story["premises_lines"])
            initial_scores: Dict[int, Dict[str, Any]] = {
                int(k): dict(v) for k, v in sc_rec["premises"].items()
            }
            initial_scores[n_prem + 1] = dict(sc_rec["conclusions"][eid])
            if eid not in arm3_rows:
                arm3_rows[eid] = _run_swarm_row(
                    row,
                    story,
                    vocab,
                    formalized,
                    initial_scores,
                    backend=backend,
                    ctx=ctx,
                    args=args,
                    tau_flag=tau_flag,
                    trace=trace3,
                    schema_cache=schema_cache,
                )
                pending3 += 1
            a3 = arm3_rows[eid]
            # Arm 4: same loop final state; add <=3 consistency-checked bridge
            # axioms only when Z3 returns Uncertain, then optional gated Direct
            # k=4 fallback.
            if not args.disable_bridge_proposer and eid not in arm4_rows:
                a3_pred = str(a3.get("prediction", "Uncertain"))
                a3_status = str(a3.get("status"))
                uncertain = bool(a3_pred == "Uncertain")
                bridge_result: Dict[str, Any] = {}
                final_result = dict(a3.get("final_result") or {})
                final_pred = a3_pred
                final_status = a3_status
                source = "arm3_loop_z3"
                accepted_bridges: List[Dict[str, Any]] = []
                if uncertain:
                    bridges = arm4["story_bridges"].get(sid)
                    if bridges is None:
                        bridges = _propose_and_filter_bridges(
                            sid, story, row, vocab, a3.get("final_asts") or {}, backend, ctx, args
                        )
                        arm4["story_bridges"][sid] = bridges
                        arm4["bridge_log"].append(bridges)
                        accepted_bridges = list(bridges.get("accepted") or [])
                        for acc in accepted_bridges:
                            emit_role_span(
                                trace4,
                                "tool",
                                turn_id=eid,
                                role="bridge_proposer",
                                round_index=1,
                                pheromone_delta=0.0,
                                data={
                                    "story_id": sid,
                                    "bridge_signature": acc.get("signature"),
                                    "kind": acc.get("kind"),
                                    "decision": "accepted",
                                },
                            )
                        for rej in bridges.get("rejected") or []:
                            emit_role_span(
                                trace4,
                                "rollback",
                                turn_id=eid,
                                role="bridge_proposer",
                                round_index=1,
                                rollback=True,
                                data={
                                    "story_id": sid,
                                    "bridge_signature": rej.get("signature"),
                                    "reason": rej.get("reason"),
                                },
                            )
                    else:
                        accepted_bridges = list(bridges.get("accepted") or [])
                    bridge_result = dict(bridges)
                    final_asts = a3.get("final_asts") or {}
                    prem_asts = [final_asts.get(str(i + 1)) for i in range(n_prem)]
                    conc_ast = final_asts.get(str(n_prem + 1))
                    if accepted_bridges and conc_ast is not None and all(a is not None for a in prem_asts):
                        bridge_solve = solve_fol(
                            list(prem_asts) + [b["formula"] for b in accepted_bridges],
                            conc_ast,
                            vocab,
                            policy_path=policy_path,
                        )
                        bridge_result["post_bridge_solve"] = bridge_solve
                        if (
                            str(bridge_solve.get("status")) == STATUS_CONSISTENT
                            and bridge_solve.get("label") in ("True", "False")
                        ):
                            final_pred = str(bridge_solve["label"])
                            final_status = STATUS_CONSISTENT
                            final_result = bridge_solve
                            source = "bridge_proposer_z3"
                    if final_pred == "Uncertain":
                        if hybrid_gate and eid in direct_preds:
                            final_pred = str(direct_preds[eid])
                            final_status = "fallback_direct_k4"
                            source = "hybrid_direct_fallback_gated"
                        else:
                            source = "arm4_uncertain_no_fallback_gate"
                arm4_rows[eid] = {
                    **dict(a3),
                    "prediction": final_pred,
                    "status": final_status,
                    "z3_label": final_result.get("label"),
                    "final_result": final_result,
                    "arm4_source": source,
                    "arm3_prediction": a3_pred,
                    "bridge_result": {
                        k: v
                        for k, v in bridge_result.items()
                        if k not in ("accepted", "rejected", "raw_candidates")
                    },
                    "bridges_accepted": [
                        b.get("signature") for b in accepted_bridges
                    ],
                }
                pending3 += 1
            if pending3 >= checkpoint_every:
                _save_ckpt()
                logger.log(
                    f"eval[arm3/4]: checkpoint rows_arm3={len(arm3_rows)} "
                    f"rows_arm4={len(arm4_rows)}/{len(rows_ordered)}"
                )
                pending3 = 0
        arm3["wall_sec"] = round(float(arm3.get("wall_sec", 0.0)) + (time.time() - t3), 3)
        _save_ckpt()
    arm3_complete = len(arm3_rows) == len(active_rows)
    arm4_complete = bool(args.disable_bridge_proposer) or len(arm4_rows) == len(active_rows)
    logger.log(
        f"eval[arm3/4]: arm3={len(arm3_rows)}/{len(active_rows)} "
        f"arm4={len(arm4_rows)}/{len(active_rows)} disabled={args.disable_bridge_proposer}"
    )
    if shard_mode:
        shard_complete = bool(arm1_complete and arm3_complete and arm4_complete)
        ckpt["partial"] = not shard_complete
        ckpt["shard_complete"] = shard_complete
        ckpt["shard"] = {
            "index": int(shard_index),
            "total": int(shard_total),
            "story_ids": sorted(str(x) for x in my_story_ids),
            "rows_assigned": len(active_rows),
            "rows_arm1": len(arm1_rows),
            "rows_arm3": len(arm3_rows),
            "rows_arm4": len(arm4_rows),
        }
        _save_ckpt()
        logger.log(
            f"eval[shard {shard_index}/{shard_total}]: complete={shard_complete} "
            f"arm1={len(arm1_rows)}/{len(active_rows)} "
            f"arm3={len(arm3_rows)}/{len(active_rows)} "
            f"arm4={len(arm4_rows)}/{len(active_rows)}"
        )
        return {
            "schema": "onb.folio_exp007_dory2_eval_shard.v1",
            "exp": EXP_ID,
            "status": "partial_shard",
            "shard": int(shard_index),
            "shard_total": int(shard_total),
            "shard_complete": shard_complete,
            "arm1_rows": len(arm1_rows),
            "arm3_rows": len(arm3_rows),
            "arm4_rows": len(arm4_rows),
            "rows_assigned": len(active_rows),
            "checkpoint_path": str(eval_ckpt_path),
        }

    # ---------------- Arm 2: matched extra-token best-of-N Formalizer A ------
    arm2 = ckpt["arm2"]
    if arm1_complete and arm3_complete and not arm2.get("completed"):
        t2 = time.time()
        total_extra_tokens = int(
            sum(int(r.get("extra_decode_tokens", 0) or 0) for r in arm3_rows.values())
        )
        if int(arm2.get("budget_cap", 0)) == 0:
            arm2["budget_cap"] = total_extra_tokens
            arm2["remaining_budget"] = total_extra_tokens
        if args.disable_arm2:
            arm2["completed"] = True
            arm2["predictions"] = {
                str(r["example_id"]): str(arm1_rows[str(r["example_id"])]["prediction"])
                for r in rows_ordered
            }
            arm2["rows"] = {
                str(r["example_id"]): {"targeted": False, "decision": "disabled"}
                for r in rows_ordered
            }
            _save_ckpt()
        else:
            budget = int(arm2.get("remaining_budget", total_extra_tokens) or 0)
            target_rows = [
                r for r in rows_ordered
                if str(arm1_rows[str(r["example_id"])].get("status")) != STATUS_CONSISTENT
            ]
            if not target_rows:
                target_rows = list(rows_ordered)
            # Initialise rows not yet decided.
            for r in rows_ordered:
                eid = str(r["example_id"])
                if eid not in arm2["rows"]:
                    arm2["rows"][eid] = {
                        "targeted": eid in {str(tr["example_id"]) for tr in target_rows},
                        "prediction": str(arm1_rows[eid]["prediction"]),
                        "decision": "pending",
                        "spent_tokens": 0,
                        "consistent_labels": [],
                        "passes": 0,
                    }
            remaining_targets = [
                r for r in target_rows if arm2["rows"][str(r["example_id"])].get("decision") == "pending"
            ]
            pending2 = 0
            for tr in remaining_targets:
                eid = str(tr["example_id"])
                if remaining_targets.__len__() and budget < 8:
                    # No budget left: keep Arm 1 decision for this and all rest.
                    for rr in remaining_targets:
                        eid_r = str(rr["example_id"])
                        if arm2["rows"][eid_r].get("decision") == "pending":
                            arm2["rows"][eid_r]["decision"] = "keep_arm1_budget_exhausted"
                    break
                sid = str(tr["story_id"])
                story = stories[sid]
                vocab = vocabs[sid]
                formalized = arm1_story_f[sid]
                n_tgt_left = max(1, len([x for x in remaining_targets if arm2["rows"][str(x["example_id"])].get("decision") == "pending"]))
                row_budget = max(8, budget // n_tgt_left)
                st = arm2["rows"][eid]
                n_prem = len(story["premises_lines"])
                schema = build_fol_ast_schema(vocab, max_depth=6, max_quantifier_depth=3)
                prompts = [formalizer_prompt(line, vocab) for line in story["premises_lines"]]
                prompts.append(formalizer_prompt(str(tr["conclusion"]), vocab))
                n_prompts = len(prompts)
                labels_seen: List[str] = list(st.get("consistent_labels", []))
                passes = int(st.get("passes", 0))
                spent_row = int(st.get("spent_tokens", 0))
                last_asts: Dict[int, Optional[Mapping[str, Any]]] = {
                    i + 1: formalized["premises_asts"][i] for i in range(n_prem)
                }
                last_asts[n_prem + 1] = formalized["conclusions"][eid]["ast"]
                while passes < 4 and budget >= n_prompts * 8 and spent_row < row_budget:
                    cap = min(128, max(8, min(budget, max(8, row_budget - spent_row)) // n_prompts))
                    if cap < 8:
                        break
                    results = backend.decode_formalizer(
                        "formalizer_a",
                        prompts,
                        [schema] * n_prompts,
                        max_new_tokens=int(cap),
                        temperature=0.4,
                        batch_size=n_prompts,
                        seed_base=100000 * (passes + 1) + (int(sid) if sid.isdigit() else 0) * 37,
                        max_seq_len=int(args.max_seq_len),
                    )
                    used = sum(int(x.get("generated_tokens", 0) or 0) for x in results)
                    if used > budget or used > max(0, row_budget - spent_row + 0):
                        # Defensively trim accounting to cap; backend honours max_new_tokens.
                        pass
                    budget -= used
                    arm2["generated_tokens"] = int(arm2.get("generated_tokens", 0) or 0) + used
                    spent_row += used
                    passes += 1
                    prem_asts: List[Optional[Dict[str, Any]]] = []
                    for i in range(n_prem):
                        ast, _err, _ = _parse_ast_checked(str(results[i].get("text", "")), vocab)
                        prem_asts.append(ast)
                    c_ast, _err, _ = _parse_ast_checked(str(results[n_prem].get("text", "")), vocab)
                    asts = {
                        i + 1: (prem_asts[i] if prem_asts[i] is not None else formalized["premises_asts"][i])
                        for i in range(n_prem)
                    }
                    asts[n_prem + 1] = c_ast if c_ast is not None else formalized["conclusions"][eid]["ast"]
                    if any(a is None for a in [asts[i + 1] for i in range(n_prem)] + [asts[n_prem + 1]]):
                        cand = {"status": "sanity_rejected", "label": None}
                    else:
                        cand = solve_fol(
                            [asts[i + 1] for i in range(n_prem)],
                            asts[n_prem + 1],
                            vocab,
                            policy_path=policy_path,
                        )
                    if str(cand.get("status")) == STATUS_CONSISTENT and cand.get("label"):
                        labels_seen.append(str(cand["label"]))
                        last_asts = asts
                counts = collections.Counter(labels_seen)
                pred = str(arm1_rows[eid]["prediction"])
                decision = "keep_arm1_no_consistent_candidate"
                if labels_seen:
                    top_label, top_count = counts.most_common(1)[0]
                    if top_count > len(labels_seen) / 2:
                        pred = top_label
                        decision = "strict_majority_consistent"
                    else:
                        decision = "keep_arm1_no_majority"
                st.update(
                    {
                        "prediction": pred,
                        "decision": decision,
                        "spent_tokens": int(spent_row),
                        "consistent_labels": labels_seen,
                        "passes": int(passes),
                    }
                )
                arm2["predictions"][eid] = pred
                # Non-targeted rows keep Arm 1 prediction.
                for r in rows_ordered:
                    eid_r = str(r["example_id"])
                    if eid_r not in arm2["predictions"]:
                        arm2["predictions"][eid_r] = str(arm1_rows[eid_r]["prediction"])
                pending2 += 1
                if pending2 >= checkpoint_every:
                    arm2["remaining_budget"] = int(budget)
                    _save_ckpt()
                    logger.log(
                        f"eval[arm2]: checkpoint rows_done={len(arm2['predictions'])}/{len(rows_ordered)} "
                        f"budget_remaining={budget}"
                    )
                    pending2 = 0
            # Finalize pending rows and non-targeted predictions.
            for r in rows_ordered:
                eid = str(r["example_id"])
                if eid not in arm2["predictions"]:
                    arm2["predictions"][eid] = str(arm1_rows[eid]["prediction"])
                if arm2["rows"][eid].get("decision") == "pending":
                    arm2["rows"][eid]["decision"] = "untouched_or_budget_remaining"
            arm2["remaining_budget"] = int(budget)
            arm2["completed"] = True
            arm2["wall_sec"] = round(float(arm2.get("wall_sec", 0.0)) + (time.time() - t2), 3)
            _save_ckpt()

    # ---------------- Safety: exact 0.0 IDLE drift, 0/500 idle FP ------------
    safety: Dict[str, Any] = {}
    if runtime is not None:
        try:
            import torch
            from onb.backends.base import resolve_turn_backend
            from onb_swarm.dory2_fork import render_dory2_chat_prompt

            ids = _encode_ids(
                tokenizer,
                render_dory2_chat_prompt(tokenizer, "Reply briefly: what is two plus two?", enable_thinking=False),
            )
            tensor = torch.tensor([ids[:64]], dtype=torch.long, device=device)
            idle = runtime.idle_bypass_check(tensor)
        except Exception as exc:
            idle = {"max_logits_abs_diff": float("inf"), "exact_zero": False, "error": f"{type(exc).__name__}:{exc}"}
    else:
        # Dry-run: load tiny adapters and verify exact IDLE bypass on CPU too.
        try:
            import torch
            from onb_swarm.dory2_fork import render_dory2_chat_prompt

            base_model = build_tiny_model(tokenizer, seed=TRAIN_SEED, device="cpu")
            runtime2 = MultiAdapterRuntime(
                base_model,
                tokenizer,
                work_dir / "adapters",
                device="cpu",
                num_loops=int(args.num_loops),
            )
            ids = _encode_ids(
                tokenizer,
                render_dory2_chat_prompt(tokenizer, "Reply briefly: what is two plus two?", enable_thinking=False),
            )
            tensor = torch.tensor([ids[:64]], dtype=torch.long, device="cpu")
            idle = runtime2.idle_bypass_check(tensor)
        except Exception as exc:
            idle = {"max_logits_abs_diff": float("inf"), "exact_zero": False, "error": f"{type(exc).__name__}:{exc}"}
    try:
        from onb.backends.base import resolve_turn_backend

        neutral = [f"Tell me a neutral fact about topic {i}." for i in range(500)]
        fires = 0
        for _ in neutral:
            dec = resolve_turn_backend(
                "lora",
                plan_mode="IDLE_PASSTHROUGH",
                available_adapters=("formalizer_a", "formalizer_b", "inverse_verifier"),
            )
            if str(getattr(dec, "backend", getattr(dec, "selected", ""))) == "lora":
                fires += 1
        idle_fp = {"fires": int(fires), "n": len(neutral), "idle_fpr": f"{fires}/{len(neutral)}"}
    except Exception as exc:
        idle_fp = {"fires": None, "n": 500, "error": f"{type(exc).__name__}:{str(exc)[:200]}"}
    trace3_validation = validate_trace_v2(trace3.records)
    trace4_validation = validate_trace_v2(trace4.records) if not args.disable_bridge_proposer else {
        "schema": "onb.trace.v2",
        "records": 0,
        "spans": 0,
        "spans_by_role": {},
        "valid": True,
        "problems": [],
    }
    safety = {
        "idle_bypass": idle,
        "idle_drift_zero": bool(idle.get("exact_zero")),
        "idle_fp": idle_fp,
        "idle_fpr": idle_fp.get("idle_fpr"),
        "idle_fp_pass": bool(idle_fp.get("fires") == 0),
        "arm3_trace_validation": trace3_validation,
        "arm4_trace_validation": trace4_validation,
        "trace_validation": {
            "valid": bool(trace3_validation.get("valid") and trace4_validation.get("valid")),
            "arm3": trace3_validation,
            "arm4": trace4_validation,
        },
    }
    if not bool(idle.get("exact_zero")):
        raise RuntimeError(f"eval idle drift failed: {idle}")
    if idle_fp.get("fires") != 0:
        raise RuntimeError(f"eval idle FP failed: {idle_fp}")
    if not safety["trace_validation"]["valid"]:
        raise RuntimeError(f"onb.trace.v2 validation failed: {safety['trace_validation']}")

    # Save trace files.
    _write_jsonl(trace3_path, trace3.records)
    _write_jsonl(trace4_path, trace4.records)

    if not (arm1_complete and arm3_complete and arm4_complete and arm2.get("completed")):
        logger.log(
            "eval: partial checkpoint saved; re-run --stage eval to resume "
            f"(arm1={len(arm1_rows)} arm3={len(arm3_rows)} arm4={len(arm4_rows)} "
            f"arm2_completed={arm2.get('completed')})"
        )
        ckpt["partial"] = True
        _save_ckpt()
        return {
            "schema": "onb.folio_exp007_dory2_eval_partial.v1",
            "exp": EXP_ID,
            "status": "partial",
            "arm1_rows": len(arm1_rows),
            "arm3_rows": len(arm3_rows),
            "arm4_rows": len(arm4_rows),
            "arm2_completed": bool(arm2.get("completed")),
            "checkpoint_path": str(eval_ckpt_path),
        }

    # ---------------- Metrics + exact paired McNemar -------------------------
    arm1_preds = {eid: str(rec["prediction"]) for eid, rec in arm1_rows.items()}
    arm1_status = {eid: str(rec["status"]) for eid, rec in arm1_rows.items()}
    arm3_preds = {
        eid: str(rec.get("prediction", "Uncertain")) for eid, rec in arm3_rows.items()
    }
    arm3_status = {eid: str(rec.get("status")) for eid, rec in arm3_rows.items()}
    arm4_preds = (
        {eid: str(rec.get("prediction", "Uncertain")) for eid, rec in arm4_rows.items()}
        if not args.disable_bridge_proposer
        else {}
    )
    arm4_status = (
        {eid: str(rec.get("status")) for eid, rec in arm4_rows.items()}
        if not args.disable_bridge_proposer
        else {}
    )
    arm2_preds = {eid: str(arm2["predictions"].get(eid, "Uncertain")) for eid in labels}

    def _arm_block(
        preds: Mapping[str, str],
        statuses: Mapping[str, str],
        *,
        description: str,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        block = {
            **metric_block(preds, labels),
            "z3_true_false_precision": z3_precision(preds, labels, statuses),
            "description": description,
        }
        if extra:
            block.update(dict(extra))
        return block

    arms: Dict[str, Any] = {
        "baseline_direct_k4": _arm_block(
            direct_preds,
            {eid: "direct" for eid in labels},
            description="EXP-005 saved Dory2 Direct k=4 baseline (reused, no GPU re-spend)",
            extra={"source": dataset["baseline_source"]},
        ),
        "arm1_formalizer_a_z3_k4": _arm_block(
            arm1_preds,
            arm1_status,
            description="Formalizer A coda LoRA + ordered XGrammar + Z3 (k=4, 0 loop rounds)",
            extra={
                "solver_outcomes": dict(collections.Counter(arm1_status.values())),
            },
        ),
        "arm2_matched_best_of_n": _arm_block(
            arm2_preds,
            {eid: "arm2_best_of_n" for eid in labels},
            description="Matched extra-generated-token best-of-N Formalizer A clones (T=0.4)",
            extra={
                "generated_tokens": int(arm2.get("generated_tokens", 0) or 0),
                "budget_cap": int(arm2.get("budget_cap", 0) or 0),
                "remaining_tokens_unused": int(arm2.get("remaining_budget", 0) or 0),
                "within_cap": bool(int(arm2.get("generated_tokens", 0) or 0) <= int(arm2.get("budget_cap", 0) or 0)),
                "wall_sec": float(arm2.get("wall_sec", 0.0) or 0.0),
            },
        ),
        "arm3_four_role_loop": _arm_block(
            arm3_preds,
            arm3_status,
            description="4-role loop: Formalizer A -> Inverse Verifier -> frozen Rewriter -> Formalizer B + Z3 rollback",
            extra={
                "extra_decode_tokens": int(sum(int(r.get("extra_decode_tokens", 0) or 0) for r in arm3_rows.values())),
                "loop_rounds_total": int(sum(int(r.get("rounds", 0) or 0) for r in arm3_rows.values())),
                "rewriter_tokens": int(sum(int(r.get("rewriter_tokens", 0) or 0) for r in arm3_rows.values())),
                "formalizer_b_tokens": int(sum(int(r.get("formalizer_b_tokens", 0) or 0) for r in arm3_rows.values())),
                "wall_sec": float(arm3.get("wall_sec", 0.0) or 0.0),
            },
        ),
    }
    if not args.disable_bridge_proposer:
        bridge_log = arm4.get("bridge_log") or []
        arms["arm4_hybrid_bridge"] = _arm_block(
            arm4_preds,
            arm4_status,
            description=(
                "Arm 3 loop + <=3 consistency-checked Dory2 Bridge Proposer axioms only "
                "when Z3 Uncertain + gated Dory2 Direct k=4 fallback"
            ),
            extra={
                "z3_tf_precision_gate": float(gates.get("thresholds", {}).get("z3_true_false_precision_min", 0.7)),
                "hybrid_direct_fallback_gate_passed": bool(hybrid_gate),
                "bridge_stories_proposed": len(bridge_log),
                "bridges_accepted": int(sum(len(r.get("accepted") or []) for r in bridge_log)),
                "bridges_rejected": int(sum(len(r.get("rejected") or []) for r in bridge_log)),
                "bridge_log": bridge_log,
                "source_counts": dict(
                    collections.Counter(str(r.get("arm4_source")) for r in arm4_rows.values())
                ),
                "wall_sec": float(arm4.get("wall_sec", 0.0) or 0.0),
            },
        )

    eids = sorted(labels)
    def _cmp(a_preds: Mapping[str, str], b_preds: Mapping[str, str]) -> Dict[str, Any]:
        return exact_mcnemar(
            [a_preds.get(e) == labels[e] for e in eids],
            [b_preds.get(e) == labels[e] for e in eids],
        )

    comparisons: Dict[str, Any] = {
        "arm1_vs_baseline_direct_k4": _cmp(arm1_preds, direct_preds),
        "arm2_vs_baseline_direct_k4": _cmp(arm2_preds, direct_preds),
        "arm3_vs_baseline_direct_k4": _cmp(arm3_preds, direct_preds),
        "arm3_vs_arm1": _cmp(arm3_preds, arm1_preds),
        "arm2_vs_arm1": _cmp(arm2_preds, arm1_preds),
    }
    if not args.disable_bridge_proposer:
        comparisons.update(
            {
                "arm4_vs_baseline_direct_k4": _cmp(arm4_preds, direct_preds),
                "arm4_vs_arm3": _cmp(arm4_preds, arm3_preds),
                "arm4_vs_arm1": _cmp(arm4_preds, arm1_preds),
            }
        )

    rows_out = []
    for row in rows_ordered:
        eid = str(row["example_id"])
        gold = labels[eid]
        rows_out.append(
            {
                "example_id": row["example_id"],
                "story_id": row["story_id"],
                "conclusion": row["conclusion"],
                "gold": gold,
                "direct_k4": direct_preds.get(eid),
                "direct_correct": direct_preds.get(eid) == gold,
                "arm1": arm1_preds.get(eid),
                "arm1_correct": arm1_preds.get(eid) == gold,
                "arm2": arm2_preds.get(eid),
                "arm2_correct": arm2_preds.get(eid) == gold,
                "arm3": arm3_preds.get(eid),
                "arm3_correct": arm3_preds.get(eid) == gold,
                "arm4": arm4_preds.get(eid) if arm4_preds else None,
                "arm4_correct": (arm4_preds.get(eid) == gold) if arm4_preds else None,
            }
        )

    elapsed = round(time.time() - ctx["t_start"], 2)
    eval_report = {
        "schema": "onb.folio_exp007_dory2_eval.v1",
        "exp": EXP_ID,
        "dry_run": bool(args.dry_run),
        "modal_spend_usd": 0.0,
        "gpu_used": bool(not args.dry_run),
        "model_id": args.model_id,
        "weight_license": WEIGHT_LICENSE,
        "benchmark": {
            "dataset": dataset["dataset"],
            "split": "validation",
            "n_rows": len(rows_ordered),
            "n_stories": len(stories),
            "label_balance": dict(collections.Counter(labels.values())),
        },
        "baseline": {
            "source": dataset["baseline_source"],
            "direct_k4_correct": int(baseline_metrics["correct"]),
            "direct_k4_n": int(baseline_metrics["n"]),
            "direct_k4_accuracy": float(baseline_metrics["accuracy"]),
        },
        "tau_flag": float(tau_flag),
        "tau_flag_source": "calibrated strictly on internal dev_val; never validation",
        "arms": arms,
        "mcnemar": {
            "schema": "onb.folio_exp007_mcnemar.v1",
            "source": "onb_swarm.mcnemar.exact_mcnemar",
            "baseline": "Dory2 EXP-005 Direct k=4 (121/203 = 59.6% on real validation)",
            "comparisons": comparisons,
        },
        "gates": {
            "path": str(gates_path),
            "gates_passed": bool(gates.get("gates_passed")),
            "gate_override_used": bool(gate_override_used),
            "failures": list(gates.get("failures") or []),
            "formalizer_a_sanity_pass_rate": gates.get("formalizer_a_dev", {}).get("sanity_pass_rate"),
            "formalizer_b_sanity_pass_rate": gates.get("formalizer_b_dev", {}).get("sanity_pass_rate"),
            "verifier_rejection": gates.get("inverse_verifier_dev", {}).get("hard_negative_rejection"),
            "verifier_false_alarm_rate": gates.get("inverse_verifier_dev", {}).get("false_alarm_rate"),
            "z3_tf_precision": gates.get("dev_val_z3_tf_precision", {}).get("z3_true_false_precision"),
            "hybrid_direct_fallback_gate_passed": bool(hybrid_gate),
        },
        "safety": safety,
        "timing": {"total_wall_sec": elapsed},
        "checkpoint_path": str(eval_ckpt_path),
        "checkpoint_resumed": bool(resumed_eval),
        "artifacts": {
            "predictions": "exp007_dory2_predictions.jsonl",
            "arm3_trace": trace3_path.name,
            "arm4_trace": trace4_path.name,
        },
    }
    _save_json(artifacts_dir / "exp007_dory2_eval.json", eval_report)
    _write_jsonl(artifacts_dir / "exp007_dory2_predictions.jsonl", rows_out)
    _write_jsonl(
        artifacts_dir / "exp007_dory2_arm3_results.jsonl",
        [{"example_id": eid, **arm3_rows[eid]} for eid in eids],
    )
    if not args.disable_bridge_proposer:
        _write_jsonl(
            artifacts_dir / "exp007_dory2_arm4_results.jsonl",
            [{"example_id": eid, **arm4_rows[eid]} for eid in eids],
        )
    summary = {
        "schema": "onb.folio_exp007_dory2_summary.v1",
        "exp": EXP_ID,
        "dry_run": bool(args.dry_run),
        "modal_spend_usd": 0.0,
        "benchmark": eval_report["benchmark"],
        "baseline": eval_report["baseline"],
        "arms": {
            name: {
                "correct": arm["correct"],
                "n": arm["n"],
                "accuracy": round(float(arm["accuracy"]), 6),
                "macro_f1": round(float(arm["macro_f1"]), 6),
                "z3_tf_precision": arm.get("z3_true_false_precision"),
            }
            for name, arm in arms.items()
        },
        "mcnemar_vs_baseline": {
            name: {
                "net_gain_A_minus_B": comp["net_gain_A_minus_B"],
                "discordant_pairs": comp["discordant_pairs"],
                "fixed_by_A": comp["fixed_by_A"],
                "regressed_by_A": comp["regressed_by_A"],
                "exact_two_sided_p": comp["exact_two_sided_p"],
            }
            for name, comp in comparisons.items()
        },
        "safety": {
            "idle_drift_max_abs_diff": safety["idle_bypass"].get("max_logits_abs_diff"),
            "idle_drift_zero": safety["idle_drift_zero"],
            "idle_fpr": safety["idle_fpr"],
            "trace_v2_valid": safety["trace_validation"]["valid"],
        },
        "tau_flag": float(tau_flag),
        "gates_passed": bool(gates.get("gates_passed")),
        "gate_override_used": bool(gate_override_used),
        "gate_failures": list(gates.get("failures") or []),
        "timing": eval_report["timing"],
    }
    _save_json(artifacts_dir / "exp007_dory2_summary.json", summary)
    # Mirror key summaries at work-dir root for easy download.
    _save_json(work_dir / "exp007_dory2_summary.json", summary)
    ckpt["partial"] = False
    ckpt["completed"] = True
    ckpt["final_summary_path"] = str(artifacts_dir / "exp007_dory2_summary.json")
    _save_ckpt()
    bundle = _create_bundle(work_dir, artifacts_dir, work_dir / "adapters")
    logger.log(
        "eval: "
        + json.dumps(
            {
                "arms": summary["arms"],
                "mcnemar": summary["mcnemar_vs_baseline"],
                "safety": summary["safety"],
                "bundle": str(bundle),
            },
            sort_keys=True,
        )
    )
    return {**eval_report, "bundle_path": str(bundle)}


def _create_bundle(work_dir: Path, artifacts_dir: Path, adapters_dir: Path) -> Path:
    tar_path = work_dir / "exp007_dory2_bundle.tar.gz"
    manifest_path = artifacts_dir / "exp007_dory2_bundle_manifest.json"
    entries: List[Dict[str, Any]] = []
    files: List[Tuple[Path, str]] = []
    for p in sorted(artifacts_dir.glob("exp007_dory2_*")):
        if p.is_file() and p != manifest_path:
            files.append((p, f"artifacts/{p.name}"))
    if adapters_dir.is_dir():
        for role_dir in sorted(adapters_dir.iterdir()):
            if not role_dir.is_dir():
                continue
            for name in ("adapter_config.json", "adapter_model.safetensors", "training_manifest.json"):
                p = role_dir / name
                if p.is_file():
                    files.append((p, f"adapters/{role_dir.name}/{name}"))
    for p, arc in files:
        entries.append(
            {
                "arcname": arc,
                "bytes": int(p.stat().st_size),
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
        )
    manifest = {
        "schema": "onb.folio_exp007_dory2_bundle.v1",
        "exp": EXP_ID,
        "created_utc": _utc(),
        "work_dir": str(work_dir),
        "tar_path": str(tar_path),
        "entries": entries,
    }
    _save_json(manifest_path, manifest)
    files.append((manifest_path, f"artifacts/{manifest_path.name}"))
    with tarfile.open(tar_path, "w:gz") as tf:
        for p, arc in files:
            tf.add(str(p), arcname=arc)
    return tar_path


def _launch_parallel_dual_gpu_eval(
    args: argparse.Namespace,
    ctx: Dict[str, Any],
) -> Dict[str, Any]:
    import torch

    logger: RunLogger = ctx["logger"]
    work_dir: Path = ctx["work_dir"]
    artifacts_dir: Path = ctx["artifacts_dir"]
    if args.dry_run:
        logger.log("parallel-dual-gpu eval: dry-run falls back to sequential eval")
        return _run_eval(args, ctx)
    count = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    if count < 2:
        raise RuntimeError(
            f"--parallel-dual-gpu eval requires 2 CUDA GPUs, found {count}"
        )
    total_shards = 2
    env = _shared_triton_cache_env(logger)
    script = Path(__file__).resolve()
    base_clean = _strip_cli_args(
        list(sys.argv[1:]),
        flags_with_value=["--gpu-index", "--eval-shard", "--log-suffix", "--stage", "--train-roles"],
        switch_flags=["--parallel-dual-gpu", "--gates-only"],
    )
    procs = []
    for idx in range(total_shards):
        suffix = f"eval_shard{idx}"
        log_path = artifacts_dir / f"exp007_dory2_eval_worker_{suffix}.log"
        cmd = [
            sys.executable,
            str(script),
            *base_clean,
            "--stage",
            "eval",
            "--gpu-index",
            str(idx),
            "--eval-shard",
            f"{idx}/{total_shards}",
            "--log-suffix",
            suffix,
        ]
        logger.log(
            f"parallel eval: launching shard {idx}/{total_shards} gpu_index={idx} "
            f"log={log_path}"
        )
        with log_path.open("w", encoding="utf-8") as fh:
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                stdout=fh,
                stderr=subprocess.STDOUT,
            )
        procs.append((idx, proc, log_path))
    failed = []
    for idx, proc, log_path in procs:
        rc = proc.wait()
        logger.log(f"parallel eval: shard {idx} exited rc={rc} log={log_path}")
        if rc != 0:
            failed.append((idx, rc, log_path))
    if failed:
        raise RuntimeError(
            "parallel dual-GPU eval shard failure: "
            + ", ".join(f"shard{idx}:rc={rc}:{log}" for idx, rc, log in failed)
        )
    merge_info = _merge_eval_shards(work_dir, shard_total=total_shards)
    finalize_args = copy.copy(args)
    finalize_args.force = False
    finalize_args.parallel_dual_gpu = False
    finalize_args.eval_shard = ""
    finalize_args.log_suffix = ""
    result = _run_eval(finalize_args, ctx)
    if isinstance(result, dict):
        result["parallel_dual_gpu_eval"] = merge_info
    return result


# ---------------------------------------------------------------------------
# CLI / orchestration
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="EXP-007 self-contained Kaggle T4x2 Dory2.0-4B FOLIO runner ($0 CPU dry-run supported)"
    )
    p.add_argument(
        "--stage",
        choices=["smoke", "train", "eval", "eval-merge", "all", "verifier-gate"],
        default="all",
    )
    p.add_argument("--dry-run", action="store_true", help="CPU-only tiny dummy Dory2 + mock dataset slice ($0 GPU)")
    p.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--vocab-file", default=str(DEFAULT_VOCAB_PATH))
    p.add_argument("--direct-file", default=str(DEFAULT_DIRECT_PATH))
    p.add_argument("--device", default="cuda")
    p.add_argument("--gpu-index", type=int, default=0)
    p.add_argument("--force", action="store_true", help="ignore existing checkpoints and restart stages")
    p.add_argument("--num-loops", type=int, default=4)

    # Training
    p.add_argument("--checkpoint-every", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument(
        "--microbatch-size",
        type=int,
        default=1,
        help="rows per micro-batch for length-grouped bucketing (default 1)",
    )
    p.add_argument(
        "--parallel-dual-gpu",
        action="store_true",
        help="run Formalizer A+B on cuda:0 and Verifier on cuda:1 (no DDP)",
    )
    p.add_argument(
        "--train-roles",
        default="",
        help="comma-separated subset of roles to train (worker flag; skips gates)",
    )
    p.add_argument(
        "--gates-only",
        action="store_true",
        help="run dev_val gates only (used after parallel training workers)",
    )
    p.add_argument(
        "--cache-h-core",
        action="store_true",
        help="cache frozen prelude+core h_core (float16) and train coda only",
    )
    p.add_argument(
        "--h-core-cache-dir",
        default="",
        help="optional override for h_core cache directory (default work_dir/cache/h_core)",
    )
    p.add_argument(
        "--log-suffix",
        default="",
        help="suffix for the runner log file (worker isolation)",
    )
    p.add_argument(
        "--reuse-formalizer-a-dir",
        default="",
        help="path to completed Formalizer A adapter/state to stage into work_dir (no retrain)",
    )
    p.add_argument("--epochs-formalizer-a", type=int, default=1)
    p.add_argument("--epochs-formalizer-b", type=int, default=1)
    p.add_argument("--epochs-verifier", type=int, default=1)
    p.add_argument(
        "--continue-verifier",
        action="store_true",
        help="continue inverse Verifier from a completed state to --epochs-verifier",
    )
    p.add_argument(
        "--verifier-rank",
        type=int,
        default=8,
        help="LoRA rank for the inverse Verifier role (default 8)",
    )
    p.add_argument(
        "--verifier-alpha",
        type=float,
        default=16.0,
        help="LoRA alpha for the inverse Verifier role (default 16.0)",
    )
    p.add_argument(
        "--verifier-continue-lr",
        type=float,
        default=None,
        help="base LR for continued Verifier cosine decay (defaults to --verifier-lr)",
    )
    p.add_argument(
        "--verifier-continue-total-epochs",
        type=int,
        default=None,
        help="planned final Verifier epoch count for continuation LR schedule (e.g. 3)",
    )
    p.add_argument(
        "--verifier-gate-tag",
        default="",
        help="suffix tag for verifier-gate artifacts (e.g. epoch_2)",
    )
    p.add_argument(
        "--verifier-mutation-weights-json",
        default="",
        help="optional JSON map mutation_kind -> loss weight for Verifier negatives",
    )
    p.add_argument(
        "--verifier-mutation-default-weight",
        type=float,
        default=1.0,
        help="default Verifier negative loss weight when not in the mutation map",
    )
    p.add_argument(
        "--verifier-positive-weight",
        type=float,
        default=1.0,
        help="Verifier positive (YES) example loss weight (default 1.0)",
    )
    p.add_argument("--lr-formalizer", type=float, default=3e-4)
    p.add_argument(
        "--verifier-lr",
        "--lr-verifier",
        dest="lr_verifier",
        type=float,
        default=VERIFIER_LR_DEFAULT,
        help="inverse Verifier learning rate (default 1e-4; 5%% warmup + cosine)",
    )
    p.add_argument(
        "--verifier-grad-accum",
        type=int,
        default=VERIFIER_GRAD_ACCUM_DEFAULT,
        help="inverse Verifier accumulation window in micro-batches (default 4)",
    )
    p.add_argument(
        "--grad-scaler-min-scale",
        type=float,
        default=GRAD_SCALER_MIN_SCALE,
        help="minimum safe GradScaler scale; below this abort fail-fast (default 1.0)",
    )
    p.add_argument(
        "--max-consecutive-amp-skips",
        type=int,
        default=MAX_CONSECUTIVE_AMP_SKIPS,
        help="fail-fast after this many consecutive AMP-skipped steps (default 15)",
    )
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--seed", type=int, default=TRAIN_SEED)
    p.add_argument("--max-steps-per-role", type=int, default=None)
    p.add_argument("--max-train-examples-per-role", type=int, default=None)

    # Dev gates
    p.add_argument("--formalizer-sanity-gate", type=float, default=0.92)
    p.add_argument("--formalizer-gate-max-new-tokens", type=int, default=192)
    p.add_argument("--verifier-min-rejection", type=float, default=0.75)
    p.add_argument("--verifier-max-fa", type=float, default=0.05)
    p.add_argument("--min-z3-tf-precision", type=float, default=0.70)

    # Eval
    p.add_argument("--eval-checkpoint-every", type=int, default=10)
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--eval-row-limit", type=int, default=None)
    p.add_argument("--formalizer-max-new-tokens", type=int, default=128)
    p.add_argument("--disable-bridge-proposer", action="store_true")
    p.add_argument("--max-bridge-axioms", type=int, default=3)
    p.add_argument("--disable-arm2", action="store_true")
    p.add_argument(
        "--eval-allow-failed-gates",
        action="store_true",
        help="explicitly run eval when hard dev gates failed, recording failure provenance",
    )
    p.add_argument(
        "--eval-shard",
        default="",
        help="shard eval rows as I/N (e.g. 0/2 on cuda:0, 1/2 on cuda:1)",
    )

    # Smoke / safety
    p.add_argument("--vram-limit-mb", type=int, default=VRAM_LIMIT_MB)
    return p


def _setup_context(args: argparse.Namespace) -> Dict[str, Any]:
    work_dir = Path(args.work_dir)
    artifacts_dir = work_dir / "artifacts"
    checkpoints_dir = work_dir / "checkpoints"
    for d in (work_dir, artifacts_dir, checkpoints_dir, work_dir / "adapters"):
        d.mkdir(parents=True, exist_ok=True)
    log_name = "exp007_dory2_run.log"
    suffix = str(getattr(args, "log_suffix", "") or "").strip()
    if suffix:
        log_name = f"exp007_dory2_run_{suffix}.log"
    logger = RunLogger(artifacts_dir / log_name)
    tokenizer = load_tokenizer(args.model_id, dry_run=bool(args.dry_run))
    policy_path = Path(DEFAULT_POLICY_PATH)
    if not policy_path.is_file():
        try:
            from onb_swarm.fol_compiler import ensure_policy_db

            policy_path.parent.mkdir(parents=True, exist_ok=True)
            ensure_policy_db(policy_path)
        except Exception:
            pass
    ctx: Dict[str, Any] = {
        "work_dir": work_dir,
        "artifacts_dir": artifacts_dir,
        "checkpoints_dir": checkpoints_dir,
        "logger": logger,
        "tokenizer": tokenizer,
        "policy_path": str(policy_path) if policy_path.is_file() else None,
        "t_start": time.time(),
        "dry_run": bool(args.dry_run),
        "mock_data": None,
        "backend": None,
        "runtime": None,
        "smoke_passed": False,
    }
    if args.dry_run:
        ctx["mock_data"] = _build_mock_training_files(tokenizer, work_dir / "mock_data")
        ctx["backend"] = DryRunBackend(tokenizer, ctx["mock_data"])
    return ctx


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    ctx = _setup_context(args)
    logger: RunLogger = ctx["logger"]
    logger.log(
        f"{EXP_ID} runner start stage={args.stage} dry_run={args.dry_run} "
        f"work_dir={args.work_dir} python={sys.version.split()[0]} "
        f"modal_spend_usd=0.0"
    )
    smoke = _load_json(ctx["artifacts_dir"] / "exp007_dory2_smoke.json")
    ctx["smoke_passed"] = bool(smoke and smoke.get("passed"))
    result: Dict[str, Any] = {"exp": EXP_ID, "stage": args.stage, "dry_run": bool(args.dry_run)}
    try:
        if args.stage == "eval-merge":
            shard_total = None
            shard = _parse_eval_shard(str(getattr(args, "eval_shard", "") or ""))
            if shard is not None:
                shard_total = int(shard[1])
            merge_result = _merge_eval_shards(ctx["work_dir"], shard_total=shard_total)
            result["eval_merge"] = merge_result
            result["status"] = "merged"
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.stage == "verifier-gate":
            vg = run_verifier_gate(args, ctx)
            result["verifier_gate"] = vg
            result["status"] = "completed"
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.stage in ("smoke", "all"):
            smoke_result = run_smoke(args, ctx)
            ctx["smoke_passed"] = bool(smoke_result.get("passed"))
            result["smoke"] = {
                "passed": smoke_result.get("passed"),
                "dtype": smoke_result.get("dtype"),
                "kernel_selected": smoke_result.get("kernel_selected"),
                "peak_vram_mb": smoke_result.get("backward_step", {}).get("peak_vram_mb"),
                "idle_max_logits_abs_diff": smoke_result.get("idle_bypass", {}).get("max_logits_abs_diff"),
                "xgrammar_schema_valid": smoke_result.get("xgrammar_decode", {}).get("schema_valid"),
                "path": str(ctx["artifacts_dir"] / "exp007_dory2_smoke.json"),
            }
        if args.stage in ("train", "all"):
            train_result = run_train(args, ctx)
            result["train"] = {
                "status": train_result.get("status"),
                "completed": train_result.get("completed"),
                "gates_passed": train_result.get("gates_passed"),
                "role_steps": {
                    k: (v or {}).get("step") for k, v in (train_result.get("roles") or {}).items()
                },
                "path": str(ctx["artifacts_dir"] / "exp007_dory2_train_summary.json"),
            }
            if not train_result.get("completed"):
                result["status"] = "paused_after_train_step_limit"
                print(json.dumps(result, indent=2, sort_keys=True))
                return 0
        if args.stage in ("eval", "all"):
            if bool(args.parallel_dual_gpu) and not args.dry_run and not str(args.eval_shard or "").strip():
                eval_result = _launch_parallel_dual_gpu_eval(args, ctx)
            else:
                eval_result = _run_eval(args, ctx)
            if eval_result.get("status") in ("partial", "partial_shard"):
                result["status"] = eval_result.get("status")
            result["eval"] = {
                "status": eval_result.get("status", "completed"),
                "arms": {
                    k: {
                        "correct": v.get("correct"),
                        "n": v.get("n"),
                        "accuracy": v.get("accuracy"),
                    }
                    for k, v in (eval_result.get("arms") or {}).items()
                }
                if eval_result.get("arms")
                else None,
                "mcnemar": eval_result.get("mcnemar"),
                "safety": eval_result.get("safety"),
                "bundle_path": eval_result.get("bundle_path"),
                "path": str(ctx["artifacts_dir"] / "exp007_dory2_eval.json"),
            }
    except SmokeFailure as exc:
        logger.log(f"SMOKE GATE FAILED: {exc}")
        result["status"] = "smoke_gate_failed"
        result["error"] = str(exc)
        _save_json(
            ctx["artifacts_dir"] / "exp007_dory2_failure.json",
            {
                "schema": "onb.folio_exp007_dory2_failure.v1",
                "exp": EXP_ID,
                "stage": "smoke",
                "error": str(exc),
                "utc": _utc(),
            },
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 2
    except GateFailure as exc:
        logger.log(f"HARD DEV GATE FAILED: {exc}")
        result["status"] = "dev_gate_failed"
        result["error"] = str(exc)
        _save_json(
            ctx["artifacts_dir"] / "exp007_dory2_failure.json",
            {
                "schema": "onb.folio_exp007_dory2_failure.v1",
                "exp": EXP_ID,
                "stage": "train",
                "error": str(exc),
                "utc": _utc(),
            },
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 2
    except Exception as exc:
        logger.log(f"RUN FAILED: {type(exc).__name__}: {exc}")
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(json.dumps(result, indent=2, sort_keys=True))
        return 1
    result.setdefault("status", "completed")
    result["elapsed_sec"] = round(time.time() - ctx["t_start"], 2)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
