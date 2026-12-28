#!/usr/bin/env python
"""EXP-010 Blood Phase 3b warm-start refresh trainer (CPU-testable, Kaggle T4 safe).

Warm-starts FROM copies of the saved Phase 2 adapters (never modifies them),
then runs two refresh stages on each arm:

1. ``stage_std_refresh`` — causal LM refresh on clean pinned std/ usage chunks
   and compact public API signature blocks (all tokens loss).
2. ``stage_rich_sft`` — strict target-only SFT on the balanced high-signal
   rich-context train slice (labels=-100 on all prompt tokens).

Includes an automated Gate 0 smoke (40 steps on arm_a_fork_p3b) and a short
arm_b_full_p3b throughput calibration, exact layer-scope / idle-drift checks,
GradScaler init=128.0 floor=1.0, gradient checkpointing, and per-stage
manifests with adapter SHA256s.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
for _p in (str(THIS_DIR), str(THIS_DIR.parent.parent / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:  # local repo layout
    from experiments.blood_swarm import phase2_train as p2  # type: ignore
    from experiments.blood_swarm import phase3b  # type: ignore
except Exception:  # Kaggle dataset layout (top-level modules)
    import phase2_train as p2  # type: ignore
    import phase3b  # type: ignore

import torch

SCHEMA = "onb.blood_phase3b.v1"
BASE_MODEL = p2.BASE_MODEL
STD_MAX_SEQ_LEN = phase3b.STD_MAX_SEQ_LEN
RICH_SFT_MAX_SEQ_LEN = phase3b.RICH_SFT_MAX_SEQ_LEN
STD_REFRESH_LR = phase3b.STD_REFRESH_LR
RICH_SFT_LR = phase3b.RICH_SFT_LR
GRAD_ACCUM = phase3b.GRAD_ACCUM
WARMUP_FRACTION = phase3b.WARMUP_FRACTION
WEIGHT_DECAY = phase3b.WEIGHT_DECAY
INIT_SCALE = phase3b.INIT_SCALE
MIN_SCALE_FLOOR = phase3b.MIN_SCALE_FLOOR
P3B_ARMS = phase3b.P3B_ARMS
P3B_SOURCE_ARM = phase3b.P3B_SOURCE_ARM


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: Path) -> str:
    return phase3b.sha256_file(path)


def write_json(path: Path, obj: Any) -> None:
    phase3b.write_json(path, obj)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return phase3b.read_jsonl(path)


def build_rich_sft_items(
    jsonl_path: Path,
    tokenizer: Any,
    *,
    max_seq_len: int = RICH_SFT_MAX_SEQ_LEN,
    verified_only: bool = True,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], Dict[str, Any]]:
    rows = read_jsonl(Path(jsonl_path))
    items: List[Tuple[torch.Tensor, torch.Tensor]] = []
    skipped_unverified = 0
    skipped_other_split = 0
    skipped_empty = 0
    skipped_overlong = 0
    prompt_tokens = 0
    target_tokens = 0
    total_tokens = 0
    compile_plus_test_items = 0
    unique_task_ids = set()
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
        ex = p2.build_sft_example(
            tokenizer, prompt, gold_body, max_seq_len=int(max_seq_len)
        )
        if ex is None:
            skipped_overlong += 1
            continue
        ids_t, labels_t, meta = ex
        items.append((ids_t, labels_t))
        prompt_tokens += int(meta["prompt_tokens"])
        target_tokens += int(meta["target_tokens"])
        total_tokens += int(meta["total_tokens"])
        if row.get("is_compile_plus_test"):
            compile_plus_test_items += 1
        if row.get("task_id"):
            unique_task_ids.add(str(row["task_id"]))
    meta_out = {
        "input_rows": len(rows),
        "items": len(items),
        "unique_tasks": len(unique_task_ids),
        "compile_plus_test_items": int(compile_plus_test_items),
        "verified_only": bool(verified_only),
        "skipped_unverified": skipped_unverified,
        "skipped_other_split": skipped_other_split,
        "skipped_empty": skipped_empty,
        "skipped_overlong": skipped_overlong,
        "max_seq_len": int(max_seq_len),
        "prompt_tokens": int(prompt_tokens),
        "target_tokens": int(target_tokens),
        "total_tokens": int(total_tokens),
        "source_jsonl_sha256": sha256_file(Path(jsonl_path)),
    }
    return items, meta_out


def _normalize_param_key(name: str) -> str:
    return str(name).replace(".default.", ".").replace(".default", "")


def verify_loaded_adapter_matches_source(
    model: torch.nn.Module,
    adapter_dir: Path,
) -> Dict[str, Any]:
    """Verify every source adapter tensor equals the loaded trainable tensor."""
    adapter_path = Path(adapter_dir) / "adapter_model.safetensors"
    if not adapter_path.is_file():
        raise RuntimeError(f"missing source adapter: {adapter_path}")
    model_lora = {
        _normalize_param_key(n): p
        for n, p in model.named_parameters()
        if "lora_" in n
    }
    info: Dict[str, Any] = {
        "adapter_path": str(adapter_path),
        "adapter_sha256": sha256_file(adapter_path),
        "source_tensor_count": 0,
        "loaded_lora_tensor_count": len(model_lora),
        "missing_keys": [],
        "max_abs_diff": None,
        "verified": False,
    }
    from safetensors import safe_open  # type: ignore

    max_diff = 0.0
    missing: List[str] = []
    try:
        with safe_open(str(adapter_path), framework="pt", device="cpu") as fh:
            keys = list(fh.keys())
            info["source_tensor_count"] = len(keys)
            for key in keys:
                nk = _normalize_param_key(key)
                param = model_lora.get(nk)
                if param is None:
                    missing.append(nk)
                    continue
                src = fh.get_tensor(key)
                # Compare in float32 to avoid fp16 rounding noise.
                diff = (
                    param.detach().float().cpu()
                    - src.detach().float().cpu()
                ).abs().max().item()
                if diff > max_diff:
                    max_diff = float(diff)
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info
    info["max_abs_diff"] = float(max_diff)
    info["missing_keys"] = missing[:10]
    info["missing_key_count"] = len(missing)
    info["verified"] = bool(
        len(missing) == 0
        and len(keys) == len(model_lora)
        and max_diff <= 1e-6
    )
    return info


def load_warm_start_model(
    *,
    model_name: str,
    adapter_dir: Path,
    source_arm: str,
    device: torch.device,
    fixed_ids: torch.Tensor,
    arm_config_override: Optional[Mapping[str, Any]] = None,
    base_model_override: Optional[torch.nn.Module] = None,
) -> Tuple[torch.nn.Module, Dict[str, Any], Dict[str, Any], float, Dict[str, Any]]:
    """Load base + saved Phase 2 adapter (trainable) without modifying source."""
    p2._neutralize_incompatible_torchao()
    torch.manual_seed(20261228)
    arm_cfg = dict(arm_config_override or p2.ARM_CONFIGS[source_arm])
    layers = [int(x) for x in arm_cfg["layers"]]
    num_layers = int(arm_cfg.get("num_layers", 28))
    if base_model_override is None:
        base = p2.load_base_model(model_name, device=device)
    else:
        base = base_model_override.to(device)
    base.eval()
    base_logits = p2.compute_base_logits(base, fixed_ids.to(device))
    from peft import PeftModel  # type: ignore

    try:
        model = PeftModel.from_pretrained(
            base,
            str(adapter_dir),
            is_trainable=True,
            autocast_adapter_dtype=True,
        )
    except TypeError:
        try:
            model = PeftModel.from_pretrained(
                base, str(adapter_dir), is_trainable=True
            )
        except TypeError:
            model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.to(device)
    # Ensure only LoRA tensors are trainable.
    for name, param in model.named_parameters():
        param.requires_grad = "lora_" in name
    try:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    except Exception:
        try:
            model.gradient_checkpointing_enable()
        except Exception:
            pass
    if hasattr(model, "config"):
        model.config.use_cache = False
    frozen = [i for i in range(num_layers) if i not in set(layers)]
    wrapped = p2.wrap_frozen_prefix_no_grad(model, frozen)
    scope = p2.check_trainable_scope(model, layers, total_layers=num_layers)
    scope["frozen_prefix_wrapped_layers"] = wrapped
    dropout = float(arm_cfg.get("lora_dropout", 0.05))
    lora_info = {
        "lora_rank": int(arm_cfg.get("lora_rank", 64)),
        "lora_alpha": int(arm_cfg.get("lora_alpha", 128)),
        "lora_dropout": dropout,
        "lora_target_suffixes": list(p2.LORA_TARGET_SUFFIXES),
        "lora_layers": layers,
        "target_module_count": len(p2.make_target_module_names(layers)),
        "warm_start_from": str(adapter_dir),
        "warm_start_source_arm": source_arm,
    }
    warm_check = verify_loaded_adapter_matches_source(model, Path(adapter_dir))
    drift = p2.measure_idle_drift(model, base_logits.cpu(), fixed_ids.to(device))
    model._blood_initial_base_logits = base_logits.cpu().clone()  # type: ignore[attr-defined]
    model._blood_initial_base_logits_input_ids = fixed_ids.detach().cpu().clone()  # type: ignore[attr-defined]
    return model, scope, lora_info, float(drift), warm_check


def _first_last_window(losses: Sequence[float]) -> Dict[str, Any]:
    vals = [float(x) for x in losses if x is not None]
    if not vals:
        return {
            "first_window_avg_loss": None,
            "last_window_avg_loss": None,
            "min_loss": None,
        }
    window = min(5, max(1, len(vals) // 5))
    return {
        "first_window_avg_loss": float(sum(vals[:window]) / window),
        "last_window_avg_loss": float(sum(vals[-window:]) / window),
        "min_loss": float(min(vals)),
    }


def save_p3b_adapter_artifacts(
    *,
    model: torch.nn.Module,
    stage_dir: Path,
    stage: str,
    arm_name: str,
    source_arm: str,
    arm_layers: Sequence[int],
    lora_info: Mapping[str, Any],
    stage_result: p2.StageResult,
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
    warm_start_check: Mapping[str, Any],
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(stage_dir, safe_serialization=True)
    adapter_path = stage_dir / "adapter_model.safetensors"
    adapter_sha = sha256_file(adapter_path) if adapter_path.is_file() else ""
    is_sft = stage == "stage_rich_sft"
    config_obj = {
        "schema": SCHEMA,
        "stage": stage,
        "arm": arm_name,
        "source_arm": source_arm,
        "commit_sha": commit_sha,
        "base_model": base_model_name,
        "device_name": device_name,
        "layer_range": [int(min(arm_layers)), int(max(arm_layers))],
        "lora_layers": [int(x) for x in arm_layers],
        "lora": dict(lora_info),
        "dtype": dict(model_info),
        "amp": "fp16_autocast_gradscaler_init128_floor1",
        "max_seq_len": int(max_seq_len),
        "learning_rate": float(lr),
        "epochs_target": int(epochs),
        "grad_accum": int(grad_accum),
        "per_device_micro_batch": 1,
        "warmup_fraction": float(WARMUP_FRACTION),
        "weight_decay": float(WEIGHT_DECAY),
        "seed": int(seed),
        "deadline_s": float(deadline_s),
        "loss_masking": (
            "target_plus_eos_only_prompt_minus100" if is_sft else "none_all_tokens"
        ),
        "warm_start_from": str(lora_info.get("warm_start_from") or ""),
        "warm_start_source_adapter_sha256": str(warm_start_check.get("adapter_sha256") or ""),
    }
    manifest = {
        "schema": SCHEMA,
        "stage": stage,
        "arm": arm_name,
        "source_arm": source_arm,
        "commit_sha": commit_sha,
        "written_at": utc_now(),
        "warm_start": dict(warm_start_check),
        "decision": {
            "target": "reach" if is_sft else "approach",
            "loss_masking": config_obj["loss_masking"],
            "why": (
                "Rich-context target-only SFT refresh from saved Phase 2 adapter"
                if is_sft
                else "Causal LM std.* API and usage refresh from saved Phase 2 adapter"
            ),
        },
        "arm_layers": [int(x) for x in arm_layers],
        "lora_config_summary": dict(lora_info),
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
        "adapter_model_bytes": int(adapter_path.stat().st_size) if adapter_path.is_file() else 0,
    }
    if extra:
        manifest["extra"] = dict(extra)
    write_json(stage_dir / "train_config.json", config_obj)
    write_json(stage_dir / "manifest.json", manifest)
    return {"adapter_model_sha256": adapter_sha, "stage_dir": str(stage_dir)}


def _sft_probe(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    rich_jsonl: Path,
    device: torch.device,
    amp_guard: p2.AmpGuard,
    max_seq_len: int,
) -> Dict[str, Any]:
    """One worst-case-length rich SFT step to validate memory + target mask."""
    rows = read_jsonl(rich_jsonl)
    if not rows:
        return {"error": "no_rich_rows", "ok": False}
    probe_row = max(
        rows,
        key=lambda r: (
            int(r.get("sft_total_tokens") or 0),
            str(r.get("sample_id") or r.get("task_id") or ""),
        ),
    )
    ex = p2.build_sft_example(
        tokenizer,
        str(probe_row["prompt"]),
        str(probe_row["gold_body"]),
        max_seq_len=int(max_seq_len),
    )
    if ex is None:
        return {"error": "probe_over_max_seq_len", "ok": False}
    ids_t, labels_t, meta = ex
    prompt_mask = int((labels_t == -100).sum().item())
    mask_ok = prompt_mask > 0 and prompt_mask < int(labels_t.numel())
    input_ids = ids_t.to(device=device, dtype=torch.long).unsqueeze(0)
    labels = labels_t.to(device=device, dtype=torch.long).unsqueeze(0)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=RICH_SFT_LR,
        weight_decay=WEIGHT_DECAY,
    )
    model.train()
    with torch.amp.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=(device.type == "cuda"),
    ):
        out = model(input_ids=input_ids, labels=labels)
        probe_loss = out.loss
    finite = bool(torch.isfinite(probe_loss).item())
    grads_finite = False
    if finite:
        if amp_guard.enabled:
            amp_guard.scaler.scale(probe_loss).backward()
            amp_guard.scaler.unscale_(optimizer)
            grads_finite = p2._scan_trainable_grads_finite(model)
            if not grads_finite:
                amp_guard.record_nonfinite_grad()
            amp_guard.scaler.step(optimizer)
            amp_guard.scaler.update()
        else:
            probe_loss.backward()
            grads_finite = p2._scan_trainable_grads_finite(model)
            if not grads_finite:
                amp_guard.record_nonfinite_grad()
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if grads_finite:
            amp_guard.record_finite_step()
        amp_guard.after_update()
    else:
        amp_guard.record_nonfinite_loss()
    peak_alloc = (
        float(torch.cuda.max_memory_allocated(device) / (1024**3))
        if device.type == "cuda"
        else 0.0
    )
    peak_res = (
        float(torch.cuda.max_memory_reserved(device) / (1024**3))
        if device.type == "cuda"
        else 0.0
    )
    return {
        "task_id": probe_row.get("task_id"),
        "sample_id": probe_row.get("sample_id"),
        "seq_len": int(ids_t.numel()),
        "prompt_tokens": int(meta["prompt_tokens"]),
        "target_tokens": int(meta["target_tokens"]),
        "prompt_masked_labels": int(prompt_mask),
        "target_labels": int(labels_t.numel() - prompt_mask),
        "mask_ok": bool(mask_ok),
        "loss": float(probe_loss.detach().float().item()) if finite else None,
        "loss_finite": bool(finite),
        "grads_finite": bool(grads_finite) if finite else False,
        "peak_vram_gb": float(peak_alloc),
        "peak_vram_reserved_gb": float(peak_res),
        "ok": bool(
            mask_ok
            and finite
            and grads_finite
            and (device.type != "cuda" or peak_alloc < 13.5)
        ),
    }


def run_smoke(
    *,
    mode: str,
    arm_name: str,
    data_dir: Path,
    out_dir: Path,
    model_name: str,
    steps: int,
    seed: int,
    commit_sha: str,
    deadline_hours: float = 6.0,
    grad_accum: int = GRAD_ACCUM,
    source_adapter_dir: Optional[Path] = None,
    std_jsonl: Optional[Path] = None,
    rich_jsonl: Optional[Path] = None,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source_arm = P3B_SOURCE_ARM[arm_name]
    arm_cfg = dict(p2.ARM_CONFIGS[source_arm])
    adapter_dir = Path(
        source_adapter_dir
        or (Path(data_dir) / "phase2_adapters" / source_arm / "stage_b_sft")
    )
    std_path = Path(std_jsonl or (Path(data_dir) / "train_std_refresh_p3b.jsonl"))
    rich_path = Path(rich_jsonl or (Path(data_dir) / "train_tasks_rich_p3b.jsonl"))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    start = time.monotonic()
    result: Dict[str, Any] = {
        "schema": SCHEMA,
        "mode": mode,
        "arm": arm_name,
        "source_arm": source_arm,
        "commit_sha": commit_sha,
        "started_at": utc_now(),
        "status": "failed",
        "failure_reasons": [],
        "steps_requested": int(steps),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "base_model": model_name,
        "source_adapter_dir": str(adapter_dir),
        "data_dir": str(data_dir),
    }
    try:
        tokenizer = p2.load_tokenizer(model_name)
        fixed_ids = p2._fixed_input_ids(tokenizer, device)
        model, scope, lora_info, drift, warm_check = load_warm_start_model(
            model_name=model_name,
            adapter_dir=adapter_dir,
            source_arm=source_arm,
            device=device,
            fixed_ids=fixed_ids,
            arm_config_override=arm_cfg,
        )
        model.train()
        model_info = p2.model_dtypes(model)
        result["scope"] = scope
        result["idle_drift"] = float(drift)
        result["warm_start"] = warm_check
        result["lora"] = lora_info
        result["dtypes"] = model_info
        result["autocast_dtype"] = "float16" if device.type == "cuda" else "none"
        result["trainable_params"] = int(scope["trainable_params"])
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        std_items, std_meta = p2.build_cpt_items(
            std_path, tokenizer, max_seq_len=STD_MAX_SEQ_LEN
        )
        result["data_meta"] = std_meta
        amp_guard = p2.AmpGuard(device=device)
        loss_curve = out_dir / "loss_curve.jsonl"
        if loss_curve.exists():
            loss_curve.unlink()
        stage_res = p2.train_stage(
            model,
            stage="gate0_std_refresh" if mode == "gate0" else "calibrate_std_refresh",
            arm_name=arm_name,
            items=std_items,
            out_dir=out_dir,
            device=device,
            epochs=1,
            lr=STD_REFRESH_LR,
            grad_accum=int(grad_accum),
            seed=seed,
            deadline_monotonic=start + min(float(deadline_hours), 2.0) * 3600.0,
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
        result["peak_vram_gb"] = p2._peak_vram_gb(device)
        result["peak_vram_reserved_gb"] = p2._peak_reserved_gb(device)
        losses = [float(x) for x in stage_res.losses]
        win = _first_last_window(losses)
        result.update(win)
        result["loss_all_finite"] = bool(
            bool(losses) and all(math.isfinite(x) for x in losses)
        )
        result["loss_decreased"] = bool(
            result["loss_all_finite"]
            and result["last_window_avg_loss"] is not None
            and result["first_window_avg_loss"] is not None
            and result["last_window_avg_loss"] < result["first_window_avg_loss"]
        )

        sft_probe = None
        probe_ok = True
        if mode == "gate0":
            sft_probe = _sft_probe(
                model=model,
                tokenizer=tokenizer,
                rich_jsonl=rich_path,
                device=device,
                amp_guard=amp_guard,
                max_seq_len=RICH_SFT_MAX_SEQ_LEN,
            )
            probe_ok = bool(sft_probe.get("ok"))
            result["sft_probe"] = sft_probe
            result["sft_probe_ok"] = bool(probe_ok)
            result["peak_vram_gb"] = max(
                float(result["peak_vram_gb"]), float(sft_probe.get("peak_vram_gb") or 0.0)
            )
            result["peak_vram_reserved_gb"] = max(
                float(result["peak_vram_reserved_gb"]),
                float(sft_probe.get("peak_vram_reserved_gb") or 0.0),
            )
        else:
            result["sft_probe"] = None
            result["sft_probe_ok"] = True

        scope_after = p2.check_trainable_scope(
            model, arm_cfg["layers"], total_layers=int(arm_cfg.get("num_layers", 28))
        )
        drift_after = p2.saved_idle_drift(model, fixed_ids.to(device))
        result["scope_after"] = scope_after
        result["idle_drift_after"] = float(drift_after)
        result["amp_stats"] = amp_guard.stats()
        result["wall_clock_s"] = float(time.monotonic() - start)

        checks: Dict[str, bool] = {
            "scope_exact": bool(
                scope_after["scope_ok"]
                and scope["scope_ok"]
                and scope_after["trainable_layers"] == sorted(int(x) for x in arm_cfg["layers"])
                and scope_after["lora_module_layers"] == sorted(int(x) for x in arm_cfg["layers"])
                and int(scope_after["out_of_scope_params"]) == 0
                and int(scope_after["out_of_scope_module_count"]) == 0
            ),
            "warm_start_verified": bool(warm_check.get("verified")),
            "idle_drift_zero": bool(drift <= 1e-7 and drift_after <= 1e-7),
            "amp_zero_nan_inf": bool(amp_guard.nan_inf_hits == 0),
            "amp_zero_floor_hits": bool(amp_guard.floor_hits == 0),
            "vram_below_13_5gb": bool(
                device.type != "cuda" or float(result["peak_vram_gb"]) < 13.5
            ),
            "dtype_float16": bool(
                device.type != "cuda"
                or (
                    model_info["base_dtypes"] == ["float16"]
                    and result["autocast_dtype"] == "float16"
                )
            ),
            "loss_all_finite": bool(result["loss_all_finite"]),
        }
        if mode == "gate0":
            checks["sft_probe_ok"] = bool(probe_ok)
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


def run_warm_start_training(
    *,
    arm_name: str,
    data_dir: Path,
    out_dir: Path,
    model_name: str,
    seed: int,
    commit_sha: str,
    deadline_hours: float = 6.0,
    grad_accum: int = GRAD_ACCUM,
    source_adapter_dir: Optional[Path] = None,
    std_jsonl: Optional[Path] = None,
    rich_jsonl: Optional[Path] = None,
    std_lr: float = STD_REFRESH_LR,
    rich_lr: float = RICH_SFT_LR,
    tokenizer_override: Optional[Any] = None,
    base_model_override: Optional[torch.nn.Module] = None,
    arm_config_override: Optional[Mapping[str, Any]] = None,
    std_items_override: Optional[List[torch.Tensor]] = None,
    rich_items_override: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    max_steps_override_per_stage: Optional[int] = None,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(data_dir)
    source_arm = P3B_SOURCE_ARM[arm_name]
    arm_cfg = dict(arm_config_override or p2.ARM_CONFIGS[source_arm])
    adapter_dir = Path(
        source_adapter_dir
        or (data_dir / "phase2_adapters" / source_arm / "stage_b_sft")
    )
    std_path = Path(std_jsonl or (data_dir / "train_std_refresh_p3b.jsonl"))
    rich_path = Path(rich_jsonl or (data_dir / "train_tasks_rich_p3b.jsonl"))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    start = time.monotonic()
    deadline_monotonic = start + float(deadline_hours) * 3600.0
    result: Dict[str, Any] = {
        "schema": SCHEMA,
        "mode": "train",
        "arm": arm_name,
        "source_arm": source_arm,
        "commit_sha": commit_sha,
        "started_at": utc_now(),
        "status": "failed",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "base_model": model_name,
        "deadline_hours": float(deadline_hours),
        "wall_clock_stopped": False,
        "error": None,
        "source_adapter_dir": str(adapter_dir),
        "stages": {},
        "settings": {
            "std_lr": float(std_lr),
            "rich_sft_lr": float(rich_lr),
            "std_max_seq_len": int(STD_MAX_SEQ_LEN),
            "rich_sft_max_seq_len": int(RICH_SFT_MAX_SEQ_LEN),
            "grad_accum": int(grad_accum),
            "weight_decay": float(WEIGHT_DECAY),
            "warmup_fraction": float(WARMUP_FRACTION),
            "amp_init_scale": float(INIT_SCALE),
            "amp_min_scale_floor": float(MIN_SCALE_FLOOR),
        },
    }
    dataset_hashes = {
        "train_std_refresh_p3b.jsonl": sha256_file(std_path) if std_path.is_file() else "",
        "train_tasks_rich_p3b.jsonl": sha256_file(rich_path) if rich_path.is_file() else "",
        "phase2_adapter_model.safetensors": sha256_file(adapter_dir / "adapter_model.safetensors")
        if (adapter_dir / "adapter_model.safetensors").is_file()
        else "",
    }
    result["dataset_sha256"] = dataset_hashes
    try:
        tokenizer = tokenizer_override or p2.load_tokenizer(model_name)
        fixed_ids = p2._fixed_input_ids(tokenizer, device)
        model, scope, lora_info, drift, warm_check = load_warm_start_model(
            model_name=model_name,
            adapter_dir=adapter_dir,
            source_arm=source_arm,
            device=device,
            fixed_ids=fixed_ids,
            arm_config_override=arm_cfg,
            base_model_override=base_model_override,
        )
        model_info = p2.model_dtypes(model)
        result["scope"] = scope
        result["idle_drift"] = float(drift)
        result["warm_start"] = warm_check
        result["lora"] = lora_info
        result["dtypes"] = model_info
        result["autocast_dtype"] = "float16" if device.type == "cuda" else "none"
        result["trainable_params"] = int(scope["trainable_params"])

        if std_items_override is not None:
            std_items = std_items_override
            std_meta = {
                "items": len(std_items),
                "total_tokens_per_epoch": int(sum(int(x.numel()) for x in std_items)),
                "override": True,
            }
        else:
            std_items, std_meta = p2.build_cpt_items(
                std_path, tokenizer, max_seq_len=STD_MAX_SEQ_LEN
            )
        if rich_items_override is not None:
            rich_items = rich_items_override
            rich_meta = {
                "items": len(rich_items),
                "total_tokens": int(sum(int(ids.numel()) for ids, _ in rich_items)),
                "override": True,
            }
        else:
            rich_items, rich_meta = build_rich_sft_items(
                rich_path, tokenizer, max_seq_len=RICH_SFT_MAX_SEQ_LEN, verified_only=True
            )
        result["std_data_meta"] = std_meta
        result["rich_sft_data_meta"] = rich_meta
        amp_guard = p2.AmpGuard(device=device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        # ---- Stage 1: std.* refresh (causal LM all tokens) ----
        stage_std_dir = out_dir / "stage_std_refresh"
        stage_std_dir.mkdir(parents=True, exist_ok=True)
        loss_std = stage_std_dir / "loss_curve.jsonl"
        if loss_std.exists():
            loss_std.unlink()
        std_start = time.monotonic()
        std_result: Optional[p2.StageResult] = None
        std_status = "not_started"
        try:
            std_result = p2.train_stage(
                model,
                stage="stage_std_refresh",
                arm_name=arm_name,
                items=std_items,
                out_dir=stage_std_dir,
                device=device,
                epochs=1,
                lr=float(std_lr),
                grad_accum=int(grad_accum),
                seed=int(seed),
                deadline_monotonic=deadline_monotonic,
                amp_guard=amp_guard,
                loss_curve_path=loss_std,
                is_sft=False,
                max_steps_override=max_steps_override_per_stage,
            )
            std_status = std_result.status
        except p2.AmpAbort as exc:
            std_status = "amp_abort"
            result["error"] = f"stage_std_amp_abort: {exc}"
            std_result = p2.StageResult(
                stage="stage_std_refresh",
                status="amp_abort",
                wall_s=time.monotonic() - std_start,
                peak_vram_gb=p2._peak_vram_gb(device),
            )
        except Exception as exc:
            std_status = "error"
            result["error"] = f"stage_std_error: {type(exc).__name__}: {exc}"
            std_result = p2.StageResult(
                stage="stage_std_refresh",
                status="error",
                wall_s=time.monotonic() - std_start,
                peak_vram_gb=p2._peak_vram_gb(device),
            )
        result["wall_clock_stopped"] = bool(
            result["wall_clock_stopped"] or std_result.wall_clock_stopped
        )
        scope_std = p2.check_trainable_scope(
            model, arm_cfg["layers"], total_layers=int(arm_cfg.get("num_layers", 28))
        )
        drift_std = p2.saved_idle_drift(model, fixed_ids.to(device))
        save_std = save_p3b_adapter_artifacts(
            model=model,
            stage_dir=stage_std_dir,
            stage="stage_std_refresh",
            arm_name=arm_name,
            source_arm=source_arm,
            arm_layers=arm_cfg["layers"],
            lora_info=lora_info,
            stage_result=std_result,
            data_meta=std_meta,
            dataset_hashes=dataset_hashes,
            scope=scope_std,
            idle_drift=drift_std,
            model_info=model_info,
            amp_stats=amp_guard.stats(),
            commit_sha=commit_sha,
            base_model_name=model_name,
            max_seq_len=STD_MAX_SEQ_LEN,
            lr=float(std_lr),
            epochs=1,
            grad_accum=int(grad_accum),
            seed=int(seed),
            device_name=result["device_name"],
            deadline_s=float(deadline_hours * 3600.0),
            warm_start_check=warm_check,
            extra={"partial": std_status != "completed", "phase3b_stage": 1},
        )
        result["stages"]["stage_std_refresh"] = {
            "status": std_status,
            "stage_dir": str(stage_std_dir),
            "adapter_model_sha256": save_std["adapter_model_sha256"],
            "scope": scope_std,
            "idle_drift": float(drift_std),
            "steps_completed": int(std_result.steps_completed),
            "microsteps": int(std_result.microsteps),
            "epochs_completed": int(std_result.epochs_completed),
            "tokens_processed": int(std_result.tokens_processed),
            "wall_s": float(std_result.wall_s),
            "train_wall_s": float(std_result.train_wall_s),
            "tokens_per_sec": float(std_result.tokens_processed)
            / max(1e-9, float(std_result.train_wall_s)),
            "first_loss": std_result.first_loss,
            "last_loss": std_result.last_loss,
            "window_loss": _first_last_window(std_result.losses),
            "wall_clock_stopped": bool(std_result.wall_clock_stopped),
            "peak_vram_gb": float(p2._peak_vram_gb(device)),
            "loss_curve_path": str(loss_std),
        }
        if device.type == "cuda":
            torch.cuda.empty_cache()
        last_stage = "stage_std_refresh"
        last_stage_dir = stage_std_dir
        allow_rich = std_status == "completed" and not result["wall_clock_stopped"]

        # ---- Stage 2: rich-context target-only SFT ----
        if allow_rich:
            stage_rich_dir = out_dir / "stage_rich_sft"
            stage_rich_dir.mkdir(parents=True, exist_ok=True)
            loss_rich = stage_rich_dir / "loss_curve.jsonl"
            if loss_rich.exists():
                loss_rich.unlink()
            rich_start = time.monotonic()
            rich_result: Optional[p2.StageResult] = None
            rich_status = "not_started"
            try:
                rich_result = p2.train_stage(
                    model,
                    stage="stage_rich_sft",
                    arm_name=arm_name,
                    items=rich_items,
                    out_dir=stage_rich_dir,
                    device=device,
                    epochs=1,
                    lr=float(rich_lr),
                    grad_accum=int(grad_accum),
                    seed=int(seed) + 1,
                    deadline_monotonic=deadline_monotonic,
                    amp_guard=amp_guard,
                    loss_curve_path=loss_rich,
                    is_sft=True,
                    max_steps_override=max_steps_override_per_stage,
                )
                rich_status = rich_result.status
            except p2.AmpAbort as exc:
                rich_status = "amp_abort"
                result["error"] = f"stage_rich_amp_abort: {exc}"
                rich_result = p2.StageResult(
                    stage="stage_rich_sft",
                    status="amp_abort",
                    wall_s=time.monotonic() - rich_start,
                    peak_vram_gb=p2._peak_vram_gb(device),
                )
            except Exception as exc:
                rich_status = "error"
                result["error"] = f"stage_rich_error: {type(exc).__name__}: {exc}"
                rich_result = p2.StageResult(
                    stage="stage_rich_sft",
                    status="error",
                    wall_s=time.monotonic() - rich_start,
                    peak_vram_gb=p2._peak_vram_gb(device),
                )
            result["wall_clock_stopped"] = bool(
                result["wall_clock_stopped"] or rich_result.wall_clock_stopped
            )
            scope_rich = p2.check_trainable_scope(
                model,
                arm_cfg["layers"],
                total_layers=int(arm_cfg.get("num_layers", 28)),
            )
            drift_rich = p2.saved_idle_drift(model, fixed_ids.to(device))
            save_rich = save_p3b_adapter_artifacts(
                model=model,
                stage_dir=stage_rich_dir,
                stage="stage_rich_sft",
                arm_name=arm_name,
                source_arm=source_arm,
                arm_layers=arm_cfg["layers"],
                lora_info=lora_info,
                stage_result=rich_result,
                data_meta=rich_meta,
                dataset_hashes=dataset_hashes,
                scope=scope_rich,
                idle_drift=drift_rich,
                model_info=model_info,
                amp_stats=amp_guard.stats(),
                commit_sha=commit_sha,
                base_model_name=model_name,
                max_seq_len=RICH_SFT_MAX_SEQ_LEN,
                lr=float(rich_lr),
                epochs=1,
                grad_accum=int(grad_accum),
                seed=int(seed) + 1,
                device_name=result["device_name"],
                deadline_s=float(deadline_hours * 3600.0),
                warm_start_check=warm_check,
                extra={
                    "partial": rich_status != "completed",
                    "phase3b_stage": 2,
                    "verified_only": True,
                    "prompt_masked_with": -100,
                },
            )
            result["stages"]["stage_rich_sft"] = {
                "status": rich_status,
                "stage_dir": str(stage_rich_dir),
                "adapter_model_sha256": save_rich["adapter_model_sha256"],
                "scope": scope_rich,
                "idle_drift": float(drift_rich),
                "steps_completed": int(rich_result.steps_completed),
                "microsteps": int(rich_result.microsteps),
                "epochs_completed": int(rich_result.epochs_completed),
                "tokens_processed": int(rich_result.tokens_processed),
                "wall_s": float(rich_result.wall_s),
                "train_wall_s": float(rich_result.train_wall_s),
                "tokens_per_sec": float(rich_result.tokens_processed)
                / max(1e-9, float(rich_result.train_wall_s)),
                "first_loss": rich_result.first_loss,
                "last_loss": rich_result.last_loss,
                "window_loss": _first_last_window(rich_result.losses),
                "wall_clock_stopped": bool(rich_result.wall_clock_stopped),
                "peak_vram_gb": float(p2._peak_vram_gb(device)),
                "loss_curve_path": str(loss_rich),
            }
            last_stage = "stage_rich_sft"
            last_stage_dir = stage_rich_dir

        result["final_stage"] = last_stage
        result["final_stage_dir"] = str(last_stage_dir)
        result["amp_stats"] = amp_guard.stats()
        result["peak_vram_gb"] = p2._peak_vram_gb(device)
        result["peak_vram_reserved_gb"] = p2._peak_reserved_gb(device)
        result["wall_clock_s"] = float(time.monotonic() - start)
        result["setup_and_train_wall_s"] = float(time.monotonic() - start)
        # Save final adapter pointer manifest at arm output root.
        final_adapter = last_stage_dir / "adapter_model.safetensors"
        result["final_adapter"] = {
            "stage": last_stage,
            "stage_dir": str(last_stage_dir),
            "adapter_model_safetensors": str(final_adapter),
            "adapter_model_sha256": sha256_file(final_adapter)
            if final_adapter.is_file()
            else "",
        }
        write_json(out_dir / "final_adapter.json", result["final_adapter"])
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["gate0", "calibrate", "train"])
    ap.add_argument("--arm", required=True, choices=list(P3B_ARMS))
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--commit-sha", default="unknown")
    ap.add_argument("--deadline-hours", type=float, default=6.0)
    ap.add_argument("--grad-accum", type=int, default=GRAD_ACCUM)
    ap.add_argument("--source-adapter-dir", default=None)
    ap.add_argument("--std-jsonl", default=None)
    ap.add_argument("--rich-jsonl", default=None)
    ap.add_argument("--std-lr", type=float, default=STD_REFRESH_LR)
    ap.add_argument("--rich-lr", type=float, default=RICH_SFT_LR)
    args = ap.parse_args(argv)
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    if args.mode in ("gate0", "calibrate"):
        res = run_smoke(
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
            source_adapter_dir=Path(args.source_adapter_dir) if args.source_adapter_dir else None,
            std_jsonl=Path(args.std_jsonl) if args.std_jsonl else None,
            rich_jsonl=Path(args.rich_jsonl) if args.rich_jsonl else None,
        )
        print(json.dumps(res, indent=2, sort_keys=True), flush=True)
        return 0 if res.get("status") == "ok" else 1
    res = run_warm_start_training(
        arm_name=args.arm,
        data_dir=data_dir,
        out_dir=out_dir,
        model_name=args.model,
        seed=int(args.seed),
        commit_sha=args.commit_sha,
        deadline_hours=float(args.deadline_hours),
        grad_accum=int(args.grad_accum),
        source_adapter_dir=Path(args.source_adapter_dir) if args.source_adapter_dir else None,
        std_jsonl=Path(args.std_jsonl) if args.std_jsonl else None,
        rich_jsonl=Path(args.rich_jsonl) if args.rich_jsonl else None,
        std_lr=float(args.std_lr),
        rich_lr=float(args.rich_lr),
    )
    print(json.dumps(res, indent=2, sort_keys=True), flush=True)
    return 0 if res.get("status") in ("completed", "wall_clock_stopped") else 1


if __name__ == "__main__":
    raise SystemExit(main())
