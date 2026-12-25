"""Runtime helpers for FOLIO LoRA training and 4-arm evaluation.

Uses public ``onb`` APIs (``onb.chat``, ``onb.prefill_kv``,
``onb.backends.lora.LoRABackend``, ``onb.backends.constrained_json``,
``onb.backends.composition.ComposedBackend``) and ``onb_swarm`` contracts.
"""

from __future__ import annotations

import copy
import inspect
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from onb.chat import render_chat_prompt, stop_token_ids
from onb.prefill_kv import crop_past_key_values
from onb.backends.composition import ComposedBackend, DynamicXGrammar, layer_l_scope
from onb.backends.constrained_json import ConstrainedJSONBackend
from onb.backends.lora import LoRABackend

TARGET_LAYERS = list(range(17, 28))


def load_frozen_model(model_name: str, device: str, dtype: str = "bfloat16") -> Tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers as _transformers

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    torch_dtype = dtype_map.get(str(dtype).lower(), torch.bfloat16)
    major = int(str(getattr(_transformers, "__version__", "4")).split(".", 1)[0])
    kw = {"dtype": torch_dtype} if major >= 5 else {"torch_dtype": torch_dtype}
    model = AutoModelForCausalLM.from_pretrained(
        model_name, low_cpu_mem_usage=True, **kw
    )
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return tokenizer, model


def render_ids(tokenizer: Any, prompt: str) -> List[int]:
    rendered = render_chat_prompt(tokenizer, prompt, use_chat_template=True)
    enc = tokenizer(rendered, add_special_tokens=False)
    ids = enc.input_ids if hasattr(enc, "input_ids") else enc["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def last_logit_kwargs(model: Any) -> Dict[str, int]:
    for obj in (
        model,
        getattr(model, "base_model", None),
        getattr(getattr(model, "base_model", None), "model", None),
        getattr(model, "model", None),
    ):
        if obj is None:
            continue
        try:
            params = inspect.signature(obj.forward).parameters
        except Exception:
            continue
        if "logits_to_keep" in params:
            return {"logits_to_keep": 1}
        if "num_logits_to_keep" in params:
            return {"num_logits_to_keep": 1}
    return {}


def detect_logits_kw(model: Any) -> Optional[str]:
    for obj in (
        model,
        getattr(model, "base_model", None),
        getattr(getattr(model, "base_model", None), "model", None),
        getattr(model, "model", None),
    ):
        if obj is None:
            continue
        try:
            params = inspect.signature(obj.forward).parameters
        except Exception:
            continue
        if "num_logits_to_keep" in params:
            return "num_logits_to_keep"
        if "logits_to_keep" in params:
            return "logits_to_keep"
    return None


# ---------------------------------------------------------------------------
# LoRA training helpers
# ---------------------------------------------------------------------------

_TRAINABLE_RE = __import__("re").compile(
    r"\.layers\.(?:1[7-9]|2[0-7])\.self_attn\.(?:q_proj|v_proj)\.lora_"
)


def build_peft_model(base_model: Any, *, rank: int, alpha: float) -> Tuple[Any, int, List[str]]:
    from peft import LoraConfig, get_peft_model

    for p in base_model.parameters():
        p.requires_grad = False
    cfg = LoraConfig(
        r=int(rank),
        lora_alpha=float(alpha),
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],
        layers_to_transform=list(TARGET_LAYERS),
        layers_pattern="layers",
    )
    model = get_peft_model(base_model, cfg)
    trainable_names: List[str] = []
    bad_scope: List[str] = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable_names.append(name)
            if not _TRAINABLE_RE.search(name):
                bad_scope.append(name)
    if not trainable_names or bad_scope:
        raise RuntimeError(f"LoRA scope parity failed: bad={bad_scope[:8]}")
    for name, param in model.named_parameters():
        if "lora_" in name and param.requires_grad:
            param.data = param.data.float()
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, int(n_trainable), trainable_names


def snapshot_frozen_layers(model: Any) -> Dict[int, torch.Tensor]:
    out: Dict[int, torch.Tensor] = {}
    for idx in (0, 8, 16):
        for attr in ("base_model.model.model", "model"):
            obj = model
            for part in attr.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            if obj is None:
                continue
            try:
                out[idx] = obj.layers[idx].self_attn.q_proj.weight.detach().clone()
                break
            except Exception:
                continue
    return out


def frozen_layers_unchanged(model: Any, snap: Mapping[int, torch.Tensor]) -> bool:
    for idx, before in snap.items():
        after = None
        for attr in ("base_model.model.model", "model"):
            obj = model
            for part in attr.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            if obj is None:
                continue
            try:
                after = obj.layers[idx].self_attn.q_proj.weight
                break
            except Exception:
                continue
        if after is None or not torch.equal(before, after.detach()):
            return False
    return True


def optimizer_and_scheduler(trainable_params, *, lr: float, total_steps: int):
    optimizer = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=0.0)
    warmup = max(1, int(0.05 * max(1, int(total_steps))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: (
            min(1.0, (step + 1) / warmup)
            if step < warmup
            else max(
                0.05,
                0.5
                * (
                    1.0
                    + math.cos(
                        math.pi * (step - warmup) / max(1, int(total_steps) - warmup)
                    )
                ),
            )
        ),
    )
    return optimizer, scheduler


def encode_supervised_examples(
    examples: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    prompt_fn: Callable[[Mapping[str, Any]], str],
    target_fn: Callable[[Mapping[str, Any]], str],
    max_seq_len: int = 512,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    encoded: List[Dict[str, Any]] = []
    skipped = 0
    truncated = 0
    max_raw = 0
    eos_id = int(tokenizer.eos_token_id)
    for ex in examples:
        prompt_ids = render_ids(tokenizer, prompt_fn(ex))
        target_ids = tokenizer(
            str(target_fn(ex)), add_special_tokens=False
        ).input_ids
        if hasattr(target_ids, "tolist"):
            target_ids = target_ids.tolist()
        target_ids = [int(x) for x in target_ids] + [eos_id]
        if not prompt_ids or not target_ids:
            skipped += 1
            continue
        raw_len = len(prompt_ids) + len(target_ids)
        max_raw = max(max_raw, raw_len)
        budget = int(max_seq_len) - len(target_ids)
        if budget < 32:
            skipped += 1
            continue
        if len(prompt_ids) > budget:
            truncated += 1
            prompt_ids = prompt_ids[-budget:]
        input_ids = list(prompt_ids) + list(target_ids)
        labels = [-100] * len(prompt_ids) + list(target_ids)
        encoded.append(
            {
                "id": ex.get("example_id"),
                "input_ids": input_ids,
                "labels": labels,
                "target_len": len(target_ids),
            }
        )
    stats = {
        "n_encoded": len(encoded),
        "n_skipped": skipped,
        "n_truncated_prompt": truncated,
        "max_raw_seq_len": max_raw,
    }
    return encoded, stats


def _collate_supervised(
    batch: Sequence[Mapping[str, Any]], pad_id: int, device: str
) -> Dict[str, Any]:
    max_len = max(len(item["input_ids"]) for item in batch)
    max_target = max(int(item["target_len"]) for item in batch)
    input_ids, attention_mask, labels = [], [], []
    for item in batch:
        ids = list(item["input_ids"])
        labs = list(item["labels"])
        pad = max_len - len(ids)
        input_ids.append([int(pad_id)] * pad + ids)
        attention_mask.append([0] * pad + [1] * len(ids))
        labels.append([-100] * pad + labs)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
        "max_target": int(max_target),
    }


def _forward_logits(model: Any, batch: Mapping[str, Any], logits_kw: Optional[str]) -> torch.Tensor:
    kwargs: Dict[str, Any] = {
        "input_ids": batch["input_ids"],
        "attention_mask": batch["attention_mask"],
        "use_cache": False,
    }
    if logits_kw is not None:
        kwargs[logits_kw] = int(batch["max_target"]) + 1
    out = model(**kwargs)
    return out.logits


def _compute_loss(logits: torch.Tensor, labels: torch.Tensor, max_target: int) -> torch.Tensor:
    vocab = int(logits.shape[-1])
    if logits.shape[1] > int(max_target):
        logits_use = logits[:, -int(max_target) - 1 : -1, :].float()
        targets = labels[:, -int(max_target) :]
    else:
        logits_use = logits[:, :-1, :].float()
        targets = labels[:, 1:]
    return F.cross_entropy(
        logits_use.reshape(-1, vocab), targets.reshape(-1), ignore_index=-100
    )


def train_supervised_lora(
    base_model: Any,
    tokenizer: Any,
    encoded: Sequence[Mapping[str, Any]],
    *,
    rank: int,
    alpha: float,
    out_dir: str | Path,
    epochs: int = 1,
    batch_size: int = 12,
    lr: float = 3e-4,
    seed: int = 20261230,
    max_train_seconds: float = 180.0,
    device: str = "cuda",
    dtype_name: str = "bfloat16",
    log_fn: Callable[[str], None] = print,
) -> Dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    model, n_trainable, trainable_names = build_peft_model(
        base_model, rank=rank, alpha=alpha
    )
    base_snapshot = snapshot_frozen_layers(model)
    logits_kw = detect_logits_kw(model)
    pad_id = int(
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    max_target = max(int(x["target_len"]) for x in encoded)
    # Group into length buckets to reduce padding.
    ordered = sorted(encoded, key=lambda x: len(x["input_ids"]))
    batches = [
        ordered[i : i + int(batch_size)]
        for i in range(0, len(ordered), max(1, int(batch_size)))
    ]
    optimizer, scheduler = optimizer_and_scheduler(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(lr),
        total_steps=max(1, len(batches) * max(1, int(epochs))),
    )
    dtype = torch.bfloat16 if str(dtype_name).lower() in ("bf16", "bfloat16") else torch.float32
    rng = torch.Generator()
    rng.manual_seed(int(seed))
    steps = 0
    losses: List[float] = []
    epochs_completed = 0
    stop_reason = "epochs_complete"
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for epoch in range(max(1, int(epochs))):
        if time.time() - t0 >= float(max_train_seconds):
            stop_reason = "time_budget"
            break
        model.train()
        order = torch.randperm(len(batches), generator=rng).tolist()
        ep_losses: List[float] = []
        hit_budget = False
        for bidx in order:
            if time.time() - t0 >= float(max_train_seconds):
                stop_reason = "time_budget"
                hit_budget = True
                break
            batch = _collate_supervised(batches[int(bidx)], pad_id, device)
            optimizer.zero_grad(set_to_none=True)
            autocast = dict(
                device_type="cuda" if str(device).startswith("cuda") else "cpu",
                dtype=dtype,
                enabled=bool(str(device).startswith("cuda")),
            )
            with torch.autocast(**autocast):
                try:
                    logits = _forward_logits(model, batch, logits_kw)
                except TypeError:
                    logits_kw = None
                    logits = _forward_logits(model, batch, None)
                loss = _compute_loss(logits, batch["labels"], int(batch["max_target"]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            scheduler.step()
            steps += 1
            lv = float(loss.detach().float().item())
            losses.append(lv)
            ep_losses.append(lv)
            if steps % 50 == 0:
                log_fn(
                    json.dumps(
                        {
                            "stage": "formalizer_train",
                            "step": steps,
                            "loss": round(lv, 4),
                            "elapsed_sec": round(time.time() - t0, 1),
                        }
                    )
                )
        if not hit_budget:
            epochs_completed += 1
            log_fn(
                json.dumps(
                    {
                        "stage": "formalizer_epoch",
                        "epoch": epoch + 1,
                        "mean_loss": round(sum(ep_losses) / max(1, len(ep_losses)), 4),
                        "steps": steps,
                        "elapsed_sec": round(time.time() - t0, 1),
                    }
                )
            )
        if hit_budget:
            break
    base_unchanged = frozen_layers_unchanged(model, base_snapshot)
    model.eval()
    model.save_pretrained(str(out_path))
    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "steps_done": int(steps),
        "epochs_completed": int(epochs_completed),
        "stop_reason": stop_reason,
        "train_loss_last": float(losses[-1]) if losses else None,
        "train_loss_mean": float(sum(losses) / len(losses)) if losses else None,
        "trainable_params": int(n_trainable),
        "trainable_tensors": len(trainable_names),
        "base_layers_0_16_unchanged": bool(base_unchanged),
        "merged": False,
        "rank": int(rank),
        "alpha": float(alpha),
        "target_modules": ["q_proj", "v_proj"],
        "layers_to_transform": list(TARGET_LAYERS),
        "freeze_through": 16,
        "kv_cache_policy": "upper_layers_only",
        "logits_kw": logits_kw,
        "max_target_tokens": int(max_target),
    }


# ---------------------------------------------------------------------------
# Inverse Verifier ONB-path training (LoRA OFF prefill + LoRA ON last token)
# ---------------------------------------------------------------------------


def encode_verifier_prefixes(
    pairs: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    prompt_fn: Callable[[str, Mapping[str, Any], Mapping[str, Any]], str],
    max_seq_len: int = 512,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    from experiments.folio_loop.folio_data import verifier_prompt

    out: List[Dict[str, Any]] = []
    skipped = 0
    max_len = 0
    for p in pairs:
        prompt = (
            prompt_fn(p["sentence"], p["vocab"], p["ast"])
            if prompt_fn is not None
            else verifier_prompt(p["sentence"], p["vocab"], p["ast"])
        )
        ids = render_ids(tokenizer, prompt)
        if len(ids) > int(max_seq_len):
            ids = ids[-int(max_seq_len):]
        max_len = max(max_len, len(ids))
        if not ids:
            skipped += 1
            continue
        out.append(
            {
                "input_ids": ids,
                "label": 1 if str(p["label"]).upper() == "YES" else 0,
            }
        )
    return out, {"n_encoded": len(out), "n_skipped": skipped, "max_len": max_len}


def _collate_prefix_batch(
    items: Sequence[Mapping[str, Any]], pad_id: int, device: str
) -> Dict[str, Any]:
    max_len = max(len(x["input_ids"]) for x in items)
    batch = len(items)
    input_ids = torch.full((batch, max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
    for row, item in enumerate(items):
        ids = list(item["input_ids"])
        pos = max_len - len(ids)
        input_ids[row, pos:] = torch.tensor(ids, dtype=torch.long, device=device)
        attention_mask[row, pos:] = 1
    positions = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
    labels = torch.tensor(
        [int(item["label"]) for item in items], dtype=torch.long, device=device
    )
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": positions,
        "last_input_ids": input_ids[:, -1:],
        "last_positions": positions[:, -1:],
        "labels": labels,
    }


def label_token_pair(tokenizer: Any) -> Dict[str, Any]:
    yes_ids = tokenizer("YES", add_special_tokens=False).input_ids
    no_ids = tokenizer("NO", add_special_tokens=False).input_ids
    if isinstance(yes_ids, list) and yes_ids and isinstance(yes_ids[0], list):
        yes_ids = yes_ids[0]
    if isinstance(no_ids, list) and no_ids and isinstance(no_ids[0], list):
        no_ids = no_ids[0]
    return {
        "yes_id": int(yes_ids[0]),
        "no_id": int(no_ids[0]),
        "yes_ids": [int(x) for x in yes_ids],
        "no_ids": [int(x) for x in no_ids],
        "yes_token": "YES",
        "no_token": "NO",
    }


@torch.no_grad()
def evaluate_verifier_onb_path(
    model: Any,
    tokenizer: Any,
    items: Sequence[Mapping[str, Any]],
    *,
    yes_id: int,
    no_id: int,
    device: str,
    batch_size: int = 64,
    active_upper_prefill: bool = False,
) -> Dict[str, Any]:
    model.eval()
    pad_id = int(
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    logits_kw = last_logit_kwargs(model)
    order = sorted(range(len(items)), key=lambda i: len(items[i]["input_ids"]))
    diffs = [0.0] * len(items)
    for start in range(0, len(order), int(batch_size)):
        idxs = order[start : start + int(batch_size)]
        batch = _collate_prefix_batch([items[i] for i in idxs], pad_id, device)
        max_len = int(batch["input_ids"].shape[1])
        autocast = dict(
            device_type="cuda" if str(device).startswith("cuda") else "cpu",
            dtype=torch.bfloat16,
            enabled=bool(str(device).startswith("cuda")),
        )
        with torch.autocast(**autocast):
            if active_upper_prefill:
                # onb.fork.v2 ACTIVE verifier path: layers 0..16 have no LoRA
                # attached (frozen), layers 17..27 LoRA ON for the whole prompt
                # continuation + the YES/NO prediction step (matches training).
                out = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    position_ids=batch["position_ids"],
                    use_cache=False,
                    **logits_kw,
                )
                logits = out.logits[:, -1, :].float()
            else:
                with torch.no_grad():
                    with model.disable_adapter():
                        pf = model(
                            input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"],
                            position_ids=batch["position_ids"],
                            use_cache=True,
                            **logits_kw,
                        )
                    past = pf.past_key_values
                    cropped = crop_past_key_values(past, max_len - 1) if max_len > 1 else past
                out = model(
                    input_ids=batch["last_input_ids"],
                    attention_mask=batch["attention_mask"],
                    position_ids=batch["last_positions"],
                    past_key_values=cropped,
                    use_cache=True,
                    **logits_kw,
                )
                logits = out.logits[:, -1, :].float()
            vals = (logits[:, int(yes_id)] - logits[:, int(no_id)]).detach().cpu().tolist()
        for row, i in enumerate(idxs):
            diffs[i] = float(vals[row])
    from onb_swarm.pheromone import calibrate_verifier_threshold, p_yes_from_logits

    pos, neg = [], []
    correct_half = 0
    for item, diff in zip(items, diffs):
        p = p_yes_from_logits(diff, 0.0)
        if int(item["label"]) == 1:
            pos.append(p)
        else:
            neg.append(p)
        if (p >= 0.5) == bool(int(item["label"])):
            correct_half += 1
    cal = calibrate_verifier_threshold(pos, neg, max_false_alarm=0.05)
    return {
        "n": len(items),
        "n_positive": len(pos),
        "n_negative": len(neg),
        "raw_accuracy_at_0_5": correct_half / max(1, len(items)),
        "calibration": cal,
        "tau_flag": float(cal["tau_flag"]),
        "hard_negative_rejection": float(cal["hard_negative_rejection"]),
        "false_alarm_rate": float(cal["false_alarm_rate"]),
        "positive_p_yes": pos,
        "negative_p_yes": neg,
    }


def train_verifier_onb_path(
    base_model: Any,
    tokenizer: Any,
    train_items: Sequence[Mapping[str, Any]],
    val_items: Sequence[Mapping[str, Any]],
    *,
    rank: int,
    alpha: float,
    out_dir: str | Path,
    yes_id: int,
    no_id: int,
    epochs: int = 2,
    batch_size: int = 32,
    lr: float = 8e-4,
    seed: int = 20261231,
    max_train_seconds: float = 220.0,
    device: str = "cuda",
    dtype_name: str = "bfloat16",
    soup_top_k: int = 2,
    active_upper_prefill: bool = False,
    log_fn: Callable[[str], None] = print,
) -> Dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    model, n_trainable, trainable_names = build_peft_model(
        base_model, rank=rank, alpha=alpha
    )
    base_snapshot = snapshot_frozen_layers(model)
    logits_kw = last_logit_kwargs(model)
    pad_id = int(
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    ordered = sorted(train_items, key=lambda x: len(x["input_ids"]))
    batches = [
        ordered[i : i + int(batch_size)]
        for i in range(0, len(ordered), max(1, int(batch_size)))
    ]
    optimizer, scheduler = optimizer_and_scheduler(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(lr),
        total_steps=max(1, len(batches) * max(1, int(epochs))),
    )
    dtype = torch.bfloat16 if str(dtype_name).lower() in ("bf16", "bfloat16") else torch.float32
    rng = torch.Generator()
    rng.manual_seed(int(seed))
    epoch_candidates: List[
        Tuple[Tuple[float, float, float], Dict[str, torch.Tensor], Dict[str, Any], int]
    ] = []
    best_gate: Optional[Dict[str, Any]] = None
    soup_info: Dict[str, Any] = {"enabled": bool(int(soup_top_k) >= 2), "used": False}
    steps = 0
    losses: List[float] = []
    epochs_completed = 0
    stop_reason = "epochs_complete"
    for epoch in range(max(1, int(epochs))):
        if time.time() - t0 >= float(max_train_seconds) and steps > 0:
            stop_reason = "time_budget"
            break
        model.train()
        order = torch.randperm(len(batches), generator=rng).tolist()
        ep_losses: List[float] = []
        hit_budget = False
        for bidx in order:
            if time.time() - t0 >= float(max_train_seconds) and steps > 0:
                stop_reason = "time_budget"
                hit_budget = True
                break
            batch = _collate_prefix_batch(batches[int(bidx)], pad_id, device)
            max_len = int(batch["input_ids"].shape[1])
            optimizer.zero_grad(set_to_none=True)
            autocast = dict(
                device_type="cuda" if str(device).startswith("cuda") else "cpu",
                dtype=dtype,
                enabled=bool(str(device).startswith("cuda")),
            )
            with torch.autocast(**autocast):
                if active_upper_prefill:
                    # Exact onb.fork.v2 ACTIVE path: 0..16 frozen (no LoRA
                    # attached), 17..27 LoRA ON across prompt + YES/NO step.
                    out = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        position_ids=batch["position_ids"],
                        use_cache=False,
                        **logits_kw,
                    )
                    logits = out.logits[:, -1, :]
                else:
                    with torch.no_grad():
                        with model.disable_adapter():
                            pf = model(
                                input_ids=batch["input_ids"],
                                attention_mask=batch["attention_mask"],
                                position_ids=batch["position_ids"],
                                use_cache=True,
                                **logits_kw,
                            )
                        past = pf.past_key_values
                        cropped = crop_past_key_values(past, max_len - 1) if max_len > 1 else past
                    out = model(
                        input_ids=batch["last_input_ids"],
                        attention_mask=batch["attention_mask"],
                        position_ids=batch["last_positions"],
                        past_key_values=cropped,
                        use_cache=True,
                        **logits_kw,
                    )
                    logits = out.logits[:, -1, :]
                # Pair order [NO, YES] matches binary labels 0=NO, 1=YES.
                pair_logits = torch.stack(
                    [logits[:, int(no_id)], logits[:, int(yes_id)]], dim=-1
                ).float()
                loss = F.cross_entropy(pair_logits, batch["labels"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            scheduler.step()
            steps += 1
            lv = float(loss.detach().float().item())
            losses.append(lv)
            ep_losses.append(lv)
            if steps % 50 == 0:
                log_fn(
                    json.dumps(
                        {
                            "stage": "verifier_train",
                            "step": steps,
                            "loss": round(lv, 4),
                            "elapsed_sec": round(time.time() - t0, 1),
                        }
                    )
                )
        # Gate after each epoch.
        metrics = evaluate_verifier_onb_path(
            model,
            tokenizer,
            val_items,
            yes_id=yes_id,
            no_id=no_id,
            device=device,
            batch_size=64,
            active_upper_prefill=active_upper_prefill,
        )
        metric_key = (
            float(metrics["hard_negative_rejection"]),
            -float(metrics["false_alarm_rate"]),
            float(metrics["raw_accuracy_at_0_5"]),
        )
        log_fn(
            json.dumps(
                {
                    "stage": "verifier_val",
                    "epoch": epoch + 1,
                    "raw_accuracy_at_0_5": metrics["raw_accuracy_at_0_5"],
                    "hard_negative_rejection": metrics["hard_negative_rejection"],
                    "false_alarm_rate": metrics["false_alarm_rate"],
                    "tau_flag": metrics["tau_flag"],
                    "elapsed_sec": round(time.time() - t0, 1),
                }
            )
        )
        snapshot = {
            name: p.detach().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }
        epoch_candidates.append((metric_key, snapshot, metrics, epoch + 1))
        if not hit_budget:
            epochs_completed += 1
        if hit_budget:
            break
    # Select best single epoch and optionally a 2-checkpoint weight soup.
    chosen_state: Optional[Dict[str, torch.Tensor]] = None
    if epoch_candidates:
        ranked = sorted(epoch_candidates, key=lambda x: x[0], reverse=True)
        best_key, chosen_state, best_gate, best_epoch = ranked[0]
        soup_info["best_single_epoch"] = int(best_epoch)
        soup_info["best_single_metric"] = {
            "hard_negative_rejection": float(best_gate["hard_negative_rejection"]),
            "false_alarm_rate": float(best_gate["false_alarm_rate"]),
            "raw_accuracy_at_0_5": float(best_gate["raw_accuracy_at_0_5"]),
        }
        top_k = max(1, min(int(soup_top_k), len(ranked)))
        soup_info["top_k"] = int(top_k)
        if top_k >= 2:
            soup_state = {
                name: sum(ranked[i][1][name].float() for i in range(top_k)) / float(top_k)
                for name in ranked[0][1]
            }
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if p.requires_grad and name in soup_state:
                        p.copy_(soup_state[name].to(device=p.device, dtype=p.dtype))
            soup_metrics = evaluate_verifier_onb_path(
                model,
                tokenizer,
                val_items,
                yes_id=yes_id,
                no_id=no_id,
                device=device,
                batch_size=64,
                active_upper_prefill=active_upper_prefill,
            )
            soup_key = (
                float(soup_metrics["hard_negative_rejection"]),
                -float(soup_metrics["false_alarm_rate"]),
                float(soup_metrics["raw_accuracy_at_0_5"]),
            )
            soup_info["soup_metric"] = {
                "hard_negative_rejection": float(soup_metrics["hard_negative_rejection"]),
                "false_alarm_rate": float(soup_metrics["false_alarm_rate"]),
                "raw_accuracy_at_0_5": float(soup_metrics["raw_accuracy_at_0_5"]),
            }
            soup_info["soup_epochs"] = [int(ranked[i][3]) for i in range(top_k)]
            log_fn(
                json.dumps(
                    {
                        "stage": "verifier_soup_eval",
                        "soup_epochs": soup_info["soup_epochs"],
                        "hard_negative_rejection": soup_metrics["hard_negative_rejection"],
                        "false_alarm_rate": soup_metrics["false_alarm_rate"],
                        "tau_flag": soup_metrics["tau_flag"],
                    }
                )
            )
            if soup_key >= best_key:
                chosen_state = soup_state
                best_gate = soup_metrics
                soup_info["used"] = True
    if chosen_state is not None:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.requires_grad and name in chosen_state:
                    p.copy_(chosen_state[name].to(device=p.device, dtype=p.dtype))
    base_unchanged = frozen_layers_unchanged(model, base_snapshot)
    model.eval()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_path))
    if best_gate is not None:
        # Drop raw score lists from manifest to keep it compact.
        best_gate = {
            k: v
            for k, v in best_gate.items()
            if k not in ("positive_p_yes", "negative_p_yes")
        }
    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "steps_done": int(steps),
        "epochs_completed": int(epochs_completed),
        "stop_reason": stop_reason,
        "train_loss_last": float(losses[-1]) if losses else None,
        "train_loss_mean": float(sum(losses) / len(losses)) if losses else None,
        "trainable_params": int(n_trainable),
        "trainable_tensors": len(trainable_names),
        "base_layers_0_16_unchanged": bool(base_unchanged),
        "merged": False,
        "rank": int(rank),
        "alpha": float(alpha),
        "target_modules": ["q_proj", "v_proj"],
        "layers_to_transform": list(TARGET_LAYERS),
        "freeze_through": 16,
        "kv_cache_policy": "upper_layers_only",
        "verifier_train_path": (
            "onb_fork_v2_active_upper_prefill_17_27_lora"
            if active_upper_prefill
            else "onb_frozen_prefill_last_token_lora"
        ),
        "gate_metric_path": (
            "onb_fork_v2_active_upper_prefill_17_27_lora"
            if active_upper_prefill
            else "onb_frozen_prefill_last_token_lora"
        ),
        "lower_layers_0_16_frozen": True,
        "active_upper_layers": list(TARGET_LAYERS),
        "validation": best_gate,
        "checkpoint_soup": soup_info,
        "tau_flag": float((best_gate or {}).get("tau_flag", 0.5)),
    }


# ---------------------------------------------------------------------------
# ONB inference runtime (unmerged LoRA + dynamic XGrammar)
# ---------------------------------------------------------------------------


def build_onb_runtime(
    model: Any,
    tokenizer: Any,
    adapter_dirs: Mapping[str, str | Path],
    *,
    logits: bool = True,
) -> Dict[str, Any]:
    scope = layer_l_scope(total_layers=28, freeze_through=16)
    lora = LoRABackend(
        model=model,
        suffixes=("q_proj", "v_proj"),
        layer_indices=scope.layer_indices,
        upper_layer_start=scope.upper_layer_start,
        kv_cache_policy=scope.kv_cache_policy,
    )
    for name, directory in adapter_dirs.items():
        lora.load_peft_adapter(str(name), str(directory))
    constrained = ConstrainedJSONBackend(provider="xgrammar", tokenizer=tokenizer)
    dynamic = DynamicXGrammar(constrained)
    composed = ComposedBackend(
        lora,
        dynamic,
        adapter_name=next(iter(adapter_dirs), None),
        kv_cache_policy=scope.kv_cache_policy,
        name="folio_unmerged_lora_x_xgrammar",
    )
    return {
        "lora": lora,
        "constrained": constrained,
        "dynamic": dynamic,
        "composed": composed,
        "scope": scope.to_dict(),
    }


def make_sure_lora_off(lora: Any) -> None:
    if lora is not None:
        lora.disable_all()


@torch.no_grad()
def generate_plain_batch(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    lora: Any = None,
    device: str = "cuda",
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    batch_size: int = 16,
    max_seq_len: int = 1400,
    stop_on_newline: bool = False,
) -> List[Dict[str, Any]]:
    """Frozen-host plain generation (all LoRA adapters disabled)."""
    if not prompts:
        return []
    if lora is not None:
        lora.disable_all()
    id_lists = [render_ids(tokenizer, p) for p in prompts]
    if all(len(x) > max_seq_len for x in id_lists):
        id_lists = [x[-max_seq_len:] for x in id_lists]
    pad_id = int(
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    eos_ids = set(stop_token_ids(tokenizer))
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    results: List[Optional[Dict[str, Any]]] = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(id_lists[i]))
    logits_kw = last_logit_kwargs(model)
    temp = float(temperature or 0.0)
    for start in range(0, len(order), int(batch_size)):
        idxs = order[start : start + int(batch_size)]
        max_len = max(len(id_lists[i]) for i in idxs)
        batch = len(idxs)
        input_ids = torch.full((batch, max_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
        for row, i in enumerate(idxs):
            ids = id_lists[i]
            pos = max_len - len(ids)
            input_ids[row, pos:] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[row, pos:] = 1
        positions = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        generated: List[List[int]] = [[] for _ in range(batch)]
        finished = [False] * batch
        texts = [""] * batch
        samplers = (
            [
                torch.Generator(device=device).manual_seed(1000 + int(i))
                for i in idxs
            ]
            if temp > 0.0
            else None
        )
        with torch.inference_mode():
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=positions,
                use_cache=True,
                **logits_kw,
            )
            past = out.past_key_values
            logits = out.logits[:, -1, :]
            current_mask = attention_mask
            for _ in range(int(max_new_tokens)):
                active = [r for r in range(batch) if not finished[r]]
                if not active:
                    break
                if temp > 0.0:
                    probs = torch.softmax(logits.float() / temp, dim=-1).clamp_min(0.0)
                    tokens = torch.zeros(batch, dtype=torch.long, device=device)
                    for r in active:
                        row_probs = probs[r].reshape(-1)
                        if (
                            not bool(torch.isfinite(row_probs).all())
                            or float(row_probs.sum().item()) <= 0.0
                        ):
                            tokens[r] = int(logits[r].argmax(dim=-1).item())
                        else:
                            tokens[r] = int(
                                torch.multinomial(
                                    row_probs, 1, generator=samplers[r]
                                ).item()
                            )
                else:
                    tokens = logits.argmax(dim=-1)
                for r in range(batch):
                    if finished[r]:
                        continue
                    tok = int(tokens[r].item())
                    if tok in eos_ids:
                        finished[r] = True
                        continue
                    generated[r].append(tok)
                    texts[r] = tokenizer.decode(generated[r], skip_special_tokens=True)
                    if "\n" in texts[r] and stop_on_newline:
                        texts[r] = texts[r].splitlines()[0]
                        finished[r] = True
                if all(finished):
                    break
                next_ids = torch.full((batch, 1), pad_id, dtype=torch.long, device=device)
                for r in range(batch):
                    if not finished[r]:
                        next_ids[r, 0] = int(generated[r][-1])
                    else:
                        next_ids[r, 0] = int(pad_id)
                next_positions = current_mask.sum(dim=-1, keepdim=True)
                current_mask = torch.cat(
                    [
                        current_mask,
                        torch.ones((batch, 1), dtype=current_mask.dtype, device=device),
                    ],
                    dim=1,
                )
                out = model(
                    input_ids=next_ids,
                    attention_mask=current_mask,
                    position_ids=next_positions,
                    past_key_values=past,
                    use_cache=True,
                    **logits_kw,
                )
                past = out.past_key_values
                logits = out.logits[:, -1, :]
        for row, i in enumerate(idxs):
            results[i] = {
                "text": texts[row].strip(),
                "generated_tokens": int(len(generated[row])),
                "prompt_tokens": int(len(id_lists[i])),
            }
    return [r for r in results if r is not None]


@torch.no_grad()
def decode_constrained_onb_batch(
    model: Any,
    tokenizer: Any,
    composed: ComposedBackend,
    prompts: Sequence[str],
    *,
    schema: Mapping[str, Any],
    adapter_name: str,
    device: str = "cuda",
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    batch_size: int = 8,
    seed_base: int = 1000,
    max_seq_len: int = 1024,
) -> List[Dict[str, Any]]:
    """Batched ONB constrained decode: frozen prefill, LoRA+XGrammar decode."""
    if not prompts:
        return []
    id_lists = [render_ids(tokenizer, p) for p in prompts]
    id_lists = [x[-max_seq_len:] if len(x) > max_seq_len else x for x in id_lists]
    pad_id = int(
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    eos_ids = set(stop_token_ids(tokenizer))
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    active_schema = copy.deepcopy(dict(schema))
    results: List[Optional[Dict[str, Any]]] = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(id_lists[i]))
    temp = float(temperature or 0.0)
    logits_kw = last_logit_kwargs(model)
    for start in range(0, len(order), int(batch_size)):
        idxs = order[start : start + int(batch_size)]
        max_len = max(len(id_lists[i]) for i in idxs)
        batch = len(idxs)
        input_ids = torch.full((batch, max_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
        for row, i in enumerate(idxs):
            ids = id_lists[i]
            pos = max_len - len(ids)
            input_ids[row, pos:] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[row, pos:] = 1
        prefill_positions = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        composed.activate(route_tag="PHASE_SCHEDULE", schema=active_schema)
        generated: List[List[int]] = [[] for _ in range(batch)]
        finished = [False] * batch
        samplers = (
            [
                torch.Generator(device=device).manual_seed(int(seed_base) + int(i))
                for i in idxs
            ]
            if temp > 0.0
            else None
        )
        try:
            with torch.inference_mode():
                out = composed.prefill(
                    model,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=prefill_positions,
                    use_cache=True,
                    **logits_kw,
                )
                composed.begin_decode(
                    adapter_name=str(adapter_name), has_prefill_cache=True
                )
                past = out.past_key_values
                cropped = crop_past_key_values(past, max_len - 1) if max_len > 1 else None
                if cropped is not None:
                    last_positions = (
                        attention_mask.sum(dim=-1, keepdim=True) - 1
                    ).clamp_min(0)
                    out = model(
                        input_ids=input_ids[:, -1:],
                        attention_mask=attention_mask,
                        position_ids=last_positions,
                        past_key_values=cropped,
                        use_cache=True,
                        **logits_kw,
                    )
                else:
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=prefill_positions,
                        use_cache=True,
                        **logits_kw,
                    )
                past = out.past_key_values
                logits = out.logits[:, -1, :]
                current_mask = attention_mask
                for _ in range(int(max_new_tokens)):
                    active = [r for r in range(batch) if not finished[r]]
                    if not active:
                        break
                    masked = composed.mask_logits_batch(
                        logits,
                        prefix_ids_batch=[list(g) for g in generated],
                        finished_batch=list(finished),
                    )
                    if temp > 0.0:
                        probs = torch.softmax(masked.float() / temp, dim=-1).clamp_min(0.0)
                        tokens = torch.zeros(batch, dtype=torch.long, device=device)
                        for r in active:
                            row_probs = probs[r].reshape(-1)
                            if (
                                not bool(torch.isfinite(row_probs).all())
                                or float(row_probs.sum().item()) <= 0.0
                            ):
                                tokens[r] = int(masked[r].argmax(dim=-1).item())
                            else:
                                tokens[r] = int(
                                    torch.multinomial(
                                        row_probs, 1, generator=samplers[r]
                                    ).item()
                                )
                    else:
                        tokens = masked.argmax(dim=-1)
                    for r in range(batch):
                        if finished[r]:
                            continue
                        tok = int(tokens[r].item())
                        if tok in eos_ids:
                            finished[r] = True
                            continue
                        generated[r].append(tok)
                        composed.accept_token_row(r, tok)
                        text_r = tokenizer.decode(generated[r], skip_special_tokens=True)
                        if composed.is_valid_output(text_r, schema=active_schema):
                            finished[r] = True
                    if all(finished):
                        break
                    next_ids = torch.full((batch, 1), pad_id, dtype=torch.long, device=device)
                    for r in range(batch):
                        if not finished[r]:
                            next_ids[r, 0] = int(generated[r][-1])
                    next_positions = current_mask.sum(dim=-1, keepdim=True)
                    current_mask = torch.cat(
                        [
                            current_mask,
                            torch.ones((batch, 1), dtype=current_mask.dtype, device=device),
                        ],
                        dim=1,
                    )
                    out = model(
                        input_ids=next_ids,
                        attention_mask=current_mask,
                        position_ids=next_positions,
                        past_key_values=past,
                        use_cache=True,
                        **logits_kw,
                    )
                    past = out.past_key_values
                    logits = out.logits[:, -1, :]
        finally:
            composed.deactivate()
        for row, i in enumerate(idxs):
            results[i] = {
                "text": tokenizer.decode(generated[row], skip_special_tokens=True)
                if generated[row]
                else "",
                "generated_tokens": int(len(generated[row])),
                "finished": bool(finished[row]),
                "prompt_tokens": int(len(id_lists[i])),
                "temperature": temp,
            }
    return [r for r in results if r is not None]


@torch.no_grad()
def decode_constrained_frozen_batch(
    model: Any,
    tokenizer: Any,
    constrained: ConstrainedJSONBackend,
    prompts: Sequence[str],
    *,
    schema: Mapping[str, Any],
    lora: Any = None,
    device: str = "cuda",
    max_new_tokens: int = 160,
    temperature: float = 0.0,
    batch_size: int = 8,
    seed_base: int = 2000,
    repetition_penalty: float = 1.0,
    no_repeat_guard: Any = None,
) -> List[Dict[str, Any]]:
    """Batched frozen-host constrained JSON generation (no LoRA active)."""
    if not prompts:
        return []
    if lora is not None:
        lora.disable_all()
    id_lists = [render_ids(tokenizer, p) for p in prompts]
    pad_id = int(
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    eos_ids = set(stop_token_ids(tokenizer))
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    active_schema = copy.deepcopy(dict(schema))
    results: List[Optional[Dict[str, Any]]] = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(id_lists[i]))
    temp = float(temperature or 0.0)
    logits_kw = last_logit_kwargs(model)
    for start in range(0, len(order), int(batch_size)):
        idxs = order[start : start + int(batch_size)]
        max_len = max(len(id_lists[i]) for i in idxs)
        batch = len(idxs)
        input_ids = torch.full((batch, max_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
        for row, i in enumerate(idxs):
            ids = id_lists[i]
            pos = max_len - len(ids)
            input_ids[row, pos:] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[row, pos:] = 1
        positions = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        constrained.activate(route_tag="PHASE_SCHEDULE", schema=active_schema)
        generated: List[List[int]] = [[] for _ in range(batch)]
        finished = [False] * batch
        samplers = (
            [
                torch.Generator(device=device).manual_seed(int(seed_base) + int(i))
                for i in idxs
            ]
            if temp > 0.0
            else None
        )
        try:
            with torch.inference_mode():
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=positions,
                    use_cache=True,
                    **logits_kw,
                )
                past = out.past_key_values
                logits = out.logits[:, -1, :]
                current_mask = attention_mask
                for _ in range(int(max_new_tokens)):
                    active = [r for r in range(batch) if not finished[r]]
                    if not active:
                        break
                    masked = constrained.mask_logits_batch(
                        logits,
                        prefix_ids_batch=[list(g) for g in generated],
                        finished_batch=list(finished),
                    )
                    if float(repetition_penalty or 1.0) != 1.0:
                        masked = masked.clone()
                        pen = float(repetition_penalty)
                        for r in active:
                            seen_ids = {int(t) for t in generated[r]}
                            if not seen_ids:
                                continue
                            idx_t = torch.tensor(
                                sorted(seen_ids), dtype=torch.long, device=masked.device
                            )
                            vals = masked[r, idx_t]
                            masked[r, idx_t] = torch.where(
                                vals > 0, vals / pen, vals * pen
                            )
                    if no_repeat_guard is not None:
                        prefix_texts = [
                            tokenizer.decode(generated[r], skip_special_tokens=True)
                            for r in range(batch)
                        ]
                        masked = no_repeat_guard.mask_logits(masked, prefix_texts)
                    if temp > 0.0:
                        probs = torch.softmax(masked.float() / temp, dim=-1).clamp_min(0.0)
                        tokens = torch.zeros(batch, dtype=torch.long, device=device)
                        for r in active:
                            row_probs = probs[r].reshape(-1)
                            if (
                                not bool(torch.isfinite(row_probs).all())
                                or float(row_probs.sum().item()) <= 0.0
                            ):
                                tokens[r] = int(masked[r].argmax(dim=-1).item())
                            else:
                                tokens[r] = int(
                                    torch.multinomial(
                                        row_probs, 1, generator=samplers[r]
                                    ).item()
                                )
                    else:
                        tokens = masked.argmax(dim=-1)
                    for r in range(batch):
                        if finished[r]:
                            continue
                        tok = int(tokens[r].item())
                        if tok in eos_ids:
                            finished[r] = True
                            continue
                        generated[r].append(tok)
                        constrained.accept_token_row(r, tok)
                        text_r = tokenizer.decode(generated[r], skip_special_tokens=True)
                        if constrained.is_valid_output(text_r, schema=active_schema):
                            finished[r] = True
                    if all(finished):
                        break
                    next_ids = torch.full((batch, 1), pad_id, dtype=torch.long, device=device)
                    for r in range(batch):
                        if not finished[r]:
                            next_ids[r, 0] = int(generated[r][-1])
                    next_positions = current_mask.sum(dim=-1, keepdim=True)
                    current_mask = torch.cat(
                        [
                            current_mask,
                            torch.ones((batch, 1), dtype=current_mask.dtype, device=device),
                        ],
                        dim=1,
                    )
                    out = model(
                        input_ids=next_ids,
                        attention_mask=current_mask,
                        position_ids=next_positions,
                        past_key_values=past,
                        use_cache=True,
                        **logits_kw,
                    )
                    past = out.past_key_values
                    logits = out.logits[:, -1, :]
        finally:
            constrained.deactivate()
        for row, i in enumerate(idxs):
            results[i] = {
                "text": tokenizer.decode(generated[row], skip_special_tokens=True)
                if generated[row]
                else "",
                "generated_tokens": int(len(generated[row])),
                "finished": bool(finished[row]),
                "prompt_tokens": int(len(id_lists[i])),
            }
    return [r for r in results if r is not None]


@torch.no_grad()
def score_verifier_onb_batch(
    model: Any,
    tokenizer: Any,
    lora: LoRABackend,
    prompts: Sequence[str],
    *,
    yes_id: int,
    no_id: int,
    device: str = "cuda",
    adapter_name: str = "inverse_verifier",
    batch_size: int = 48,
    max_seq_len: int = 768,
) -> List[Dict[str, Any]]:
    """ONB frozen-prefill + last-token LoRA-on YES/NO scoring batch."""
    if not prompts:
        return []
    id_lists = [render_ids(tokenizer, p) for p in prompts]
    id_lists = [x[-max_seq_len:] if len(x) > max_seq_len else x for x in id_lists]
    pad_id = int(
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    logits_kw = last_logit_kwargs(model)
    results: List[Optional[Dict[str, Any]]] = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(id_lists[i]))
    from onb_swarm.pheromone import p_yes_from_logits, sigmoid

    for start in range(0, len(order), int(batch_size)):
        idxs = order[start : start + int(batch_size)]
        max_len = max(len(id_lists[i]) for i in idxs)
        batch = len(idxs)
        input_ids = torch.full((batch, max_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
        for row, i in enumerate(idxs):
            ids = id_lists[i]
            pos = max_len - len(ids)
            input_ids[row, pos:] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[row, pos:] = 1
        prefill_positions = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        try:
            with torch.inference_mode():
                out = lora.prefill(
                    model,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=prefill_positions,
                    use_cache=True,
                    **logits_kw,
                )
                lora.activate(str(adapter_name), has_prefill_cache=True)
                past = out.past_key_values
                cropped = crop_past_key_values(past, max_len - 1) if max_len > 1 else None
                if cropped is not None:
                    last_positions = (
                        attention_mask.sum(dim=-1, keepdim=True) - 1
                    ).clamp_min(0)
                    out = model(
                        input_ids=input_ids[:, -1:],
                        attention_mask=attention_mask,
                        position_ids=last_positions,
                        past_key_values=cropped,
                        use_cache=True,
                        **logits_kw,
                    )
                else:
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=prefill_positions,
                        use_cache=True,
                        **logits_kw,
                    )
                logits = out.logits[:, -1, :].float()
                ly = logits[:, int(yes_id)]
                ln = logits[:, int(no_id)]
                diffs = (ly - ln).detach().cpu().tolist()
        finally:
            lora.deactivate()
        for row, i in enumerate(idxs):
            diff = float(diffs[row])
            results[i] = {
                "logit_yes": float(ly[row].item()),
                "logit_no": float(ln[row].item()),
                "entailment_log_odds": diff,
                "p_yes": p_yes_from_logits(diff, 0.0),
                "sigmoid_diff": sigmoid(diff),
                "prompt_tokens": int(len(id_lists[i])),
            }
    return [r for r in results if r is not None]


@torch.no_grad()
def score_verifier_active_prefill_batch(
    model: Any,
    tokenizer: Any,
    lora: LoRABackend,
    prompts: Sequence[str],
    *,
    yes_id: int,
    no_id: int,
    device: str = "cuda",
    adapter_name: str = "inverse_verifier",
    batch_size: int = 48,
    max_seq_len: int = 768,
) -> List[Dict[str, Any]]:
    """Score FOL faithfulness on ``onb.fork.v2`` ACTIVE upper-layer path.

    Layers ``0..16`` (``0..L_fork``) contain no adapters and stay 100% frozen;
    layers ``17..27`` have the verifier LoRA enabled for the complete prompt
    continuation and the final ``YES/NO`` prediction token.  This is the exact
    path used while training the EXP-004 verifier.
    """
    if not prompts:
        return []
    id_lists = [render_ids(tokenizer, p) for p in prompts]
    id_lists = [x[-max_seq_len:] if len(x) > max_seq_len else x for x in id_lists]
    pad_id = int(
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    logits_kw = last_logit_kwargs(model)
    results: List[Optional[Dict[str, Any]]] = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(id_lists[i]))
    from onb_swarm.pheromone import p_yes_from_logits, sigmoid

    for start in range(0, len(order), int(batch_size)):
        idxs = order[start : start + int(batch_size)]
        max_len = max(len(id_lists[i]) for i in idxs)
        batch = len(idxs)
        input_ids = torch.full((batch, max_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
        for row, i in enumerate(idxs):
            ids = id_lists[i]
            pos = max_len - len(ids)
            input_ids[row, pos:] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[row, pos:] = 1
        prefill_positions = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        lora.activate(str(adapter_name), has_prefill_cache=False)
        try:
            with torch.inference_mode():
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=prefill_positions,
                    use_cache=False,
                    **logits_kw,
                )
                logits = out.logits[:, -1, :].float()
                ly = logits[:, int(yes_id)]
                ln = logits[:, int(no_id)]
                diffs = (ly - ln).detach().cpu().tolist()
        finally:
            lora.deactivate()
        for row, i in enumerate(idxs):
            diff = float(diffs[row])
            results[i] = {
                "logit_yes": float(ly[row].item()),
                "logit_no": float(ln[row].item()),
                "entailment_log_odds": diff,
                "p_yes": p_yes_from_logits(diff, 0.0),
                "sigmoid_diff": sigmoid(diff),
                "prompt_tokens": int(len(id_lists[i])),
                "verifier_path": "onb_fork_v2_active_upper_prefill_17_27_lora",
            }
    return [r for r in results if r is not None]


@torch.no_grad()
def decode_constrained_onb_multi_schema_batch(
    model: Any,
    tokenizer: Any,
    lora: LoRABackend,
    prompts: Sequence[str],
    *,
    schemas: Sequence[Mapping[str, Any]],
    adapter_name: str,
    device: str = "cuda",
    max_new_tokens: int = 384,
    temperature: float = 0.0,
    batch_size: int = 32,
    seed_base: int = 1000,
    max_seq_len: int = 1024,
) -> List[Dict[str, Any]]:
    """Frozen-host prefills + LoRA decode with a distinct XGrammar schema per row.

    Unlike :func:`decode_constrained_onb_batch` (one story/schema per call),
    this batches prompts from many stories together while keeping an
    independent XGrammar matcher per row.  Prompt prefill still runs frozen
    (LoRA OFF), decode runs the active upper-layer adapter, and every row owns
    the exact per-story ``onb.schema.v2`` schema.
    """
    if not prompts:
        return []
    if len(prompts) != len(schemas):
        raise ValueError("prompts and schemas must have the same length")
    try:
        from onb.backends.constrained_json import (
            _XGrammarMask,
            validate_json_text,
        )
        import xgrammar as _xgr  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on optional package
        raise RuntimeError(
            "multi-schema constrained decode requires xgrammar installed"
        ) from exc

    id_lists = [render_ids(tokenizer, p) for p in prompts]
    id_lists = [x[-max_seq_len:] if len(x) > max_seq_len else x for x in id_lists]
    pad_id = int(
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    eos_ids = set(stop_token_ids(tokenizer))
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    logits_kw = last_logit_kwargs(model)
    temp = float(temperature or 0.0)
    results: List[Optional[Dict[str, Any]]] = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(id_lists[i]))

    def _apply_bitmask(
        logits: torch.Tensor,
        active_rows: Sequence[int],
        row_masks: Sequence[Any],
    ) -> torch.Tensor:
        vocab = int(logits.shape[-1])
        out = logits.clone()
        rows = out[list(active_rows)].clone()
        xgr = row_masks[0]._xgr
        grammar_vocab = int(row_masks[0]._grammar_vocab_size or vocab)
        grammar_vocab = max(1, min(grammar_vocab, vocab))
        alloc = getattr(xgr, "allocate_token_bitmask", None)
        if callable(alloc):
            bitmask = alloc(len(active_rows), grammar_vocab)
        else:  # pragma: no cover - older xgrammar fallback
            bitmask = torch.full(
                (len(active_rows), max(1, (grammar_vocab + 31) // 32)),
                -1,
                dtype=torch.int32,
                device=logits.device,
            )
        for j, rm in enumerate(row_masks):
            rm._matcher.fill_next_token_bitmask(bitmask, j)
        bitmask = bitmask.to(logits.device)
        apply_inplace = getattr(xgr, "apply_token_bitmask_inplace", None)
        if callable(apply_inplace):
            if grammar_vocab < vocab:
                sub = rows[:, :grammar_vocab].clone()
                apply_inplace(sub, bitmask, vocab_size=grammar_vocab)
                rows[:, :grammar_vocab] = sub
                rows[:, grammar_vocab:] = float("-inf")
            else:
                apply_inplace(rows, bitmask, vocab_size=vocab)
        else:  # pragma: no cover - older xgrammar fallback
            words = bitmask.to(torch.int64)
            shifts = torch.arange(32, device=words.device, dtype=torch.int64).view(
                1, 1, 32
            )
            bits = ((words.unsqueeze(-1) >> shifts) & 1).reshape(
                len(active_rows), -1
            )
            allowed = torch.zeros(
                (len(active_rows), vocab), dtype=torch.bool, device=out.device
            )
            allowed[:, :grammar_vocab] = bits[:, :grammar_vocab].bool().to(out.device)
            rows = rows.masked_fill(~allowed, float("-inf"))
        out[list(active_rows)] = rows
        return out

    for start in range(0, len(order), int(batch_size)):
        idxs = order[start : start + int(batch_size)]
        max_len = max(len(id_lists[i]) for i in idxs)
        batch = len(idxs)
        input_ids = torch.full((batch, max_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
        for row, i in enumerate(idxs):
            ids = id_lists[i]
            pos = max_len - len(ids)
            input_ids[row, pos:] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[row, pos:] = 1
        prefill_positions = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        row_schemas = [copy.deepcopy(dict(schemas[i])) for i in idxs]
        row_masks = []
        for schema in row_schemas:
            mask = _XGrammarMask(schema, tokenizer)
            if not mask._ensure():
                raise RuntimeError("xgrammar grammar matcher unavailable")
            row_masks.append(mask)
        generated: List[List[int]] = [[] for _ in range(batch)]
        finished = [False] * batch
        samplers = (
            [
                torch.Generator(device=device).manual_seed(int(seed_base) + int(i))
                for i in idxs
            ]
            if temp > 0.0
            else None
        )
        try:
            with torch.inference_mode():
                prefill_out = lora.prefill(
                    model,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=prefill_positions,
                    use_cache=True,
                    **logits_kw,
                )
                lora.activate(str(adapter_name), has_prefill_cache=True)
                past = prefill_out.past_key_values
                if max_len > 1:
                    cropped = crop_past_key_values(past, max_len - 1)
                    last_positions = (
                        attention_mask.sum(dim=-1, keepdim=True) - 1
                    ).clamp_min(0)
                    out = model(
                        input_ids=input_ids[:, -1:],
                        attention_mask=attention_mask,
                        position_ids=last_positions,
                        past_key_values=cropped,
                        use_cache=True,
                        **logits_kw,
                    )
                else:
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=prefill_positions,
                        use_cache=True,
                        **logits_kw,
                    )
                past = out.past_key_values
                logits = out.logits[:, -1, :]
                current_mask = attention_mask
                for _ in range(int(max_new_tokens)):
                    active = [r for r in range(batch) if not finished[r]]
                    if not active:
                        break
                    logits = _apply_bitmask(
                        logits, active, [row_masks[r] for r in active]
                    )
                    if temp > 0.0:
                        probs = torch.softmax(logits.float() / temp, dim=-1).clamp_min(0.0)
                        tokens = torch.zeros(batch, dtype=torch.long, device=device)
                        for r in active:
                            row_probs = probs[r].reshape(-1)
                            if (
                                not bool(torch.isfinite(row_probs).all())
                                or float(row_probs.sum().item()) <= 0.0
                            ):
                                tokens[r] = int(logits[r].argmax(dim=-1).item())
                            else:
                                tokens[r] = int(
                                    torch.multinomial(
                                        row_probs, 1, generator=samplers[r]
                                    ).item()
                                )
                    else:
                        tokens = logits.argmax(dim=-1)
                    for r in active:
                        tok = int(tokens[r].item())
                        if tok in eos_ids:
                            finished[r] = True
                            continue
                        generated[r].append(tok)
                        row_masks[r].accept(tok)
                        text_r = tokenizer.decode(generated[r], skip_special_tokens=True)
                        if validate_json_text(text_r, row_schemas[r]):
                            finished[r] = True
                    if all(finished):
                        break
                    next_ids = torch.full((batch, 1), pad_id, dtype=torch.long, device=device)
                    for r in range(batch):
                        if not finished[r]:
                            next_ids[r, 0] = int(generated[r][-1])
                    next_positions = current_mask.sum(dim=-1, keepdim=True)
                    current_mask = torch.cat(
                        [
                            current_mask,
                            torch.ones((batch, 1), dtype=current_mask.dtype, device=device),
                        ],
                        dim=1,
                    )
                    out = model(
                        input_ids=next_ids,
                        attention_mask=current_mask,
                        position_ids=next_positions,
                        past_key_values=past,
                        use_cache=True,
                        **logits_kw,
                    )
                    past = out.past_key_values
                    logits = out.logits[:, -1, :]
        finally:
            lora.deactivate()
        for row, i in enumerate(idxs):
            results[i] = {
                "text": tokenizer.decode(generated[row], skip_special_tokens=True)
                if generated[row]
                else "",
                "generated_tokens": int(len(generated[row])),
                "finished": bool(finished[row]),
                "prompt_tokens": int(len(id_lists[i])),
                "temperature": temp,
            }
    return [r for r in results if r is not None]
