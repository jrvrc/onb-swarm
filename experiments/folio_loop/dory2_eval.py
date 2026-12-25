"""Generation helpers for the standalone Dory2.0 inference implementation.

The existing FOLIO helpers in :mod:`folio_runtime` assume a Hugging Face
``AutoModelForCausalLM`` with Qwen's tokenizer/chat template and (for
constrained decode) ONB LoRA bindings.  Dory2 needs its own ChatML rendering
with an explicit ``enable_thinking`` switch, fresh looped caches per call, and
no LoRA/prefill cropping.  This module mirrors the proven greedy/batched decode
loops while keeping labels out until scoring.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from onb.chat import render_chat_prompt, stop_token_ids

# Require the final-answer marker at the start of a line (not inside the
# prompt-echoed instruction phrase "then write 'Final answer: True' ...").
FINAL_ANSWER_RE = re.compile(
    r"(?:^|\n)\s*Final answer:\s*(True|False|Uncertain)\b", re.IGNORECASE
)


def render_dory2_ids(
    tokenizer: Any, prompt: str, *, enable_thinking: bool
) -> List[int]:
    rendered = render_chat_prompt(
        tokenizer,
        prompt,
        use_chat_template=True,
        enable_thinking=bool(enable_thinking),
    )
    enc = tokenizer(rendered, add_special_tokens=False)
    ids = enc.input_ids if hasattr(enc, "input_ids") else enc["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def dory2_eos_ids(tokenizer: Any) -> set[int]:
    ids = set(int(x) for x in stop_token_ids(tokenizer))
    if getattr(tokenizer, "eos_token_id", None) is not None:
        ids.add(int(tokenizer.eos_token_id))
    # Dory2 generation_config allows both </s> (2) and <|im_end|> (11).
    for tok in ("</s>", "<|im_end|>"):
        try:
            tid = tokenizer.convert_tokens_to_ids(tok)
        except Exception:
            tid = None
        if isinstance(tid, int) and tid >= 0:
            ids.add(int(tid))
    return ids


def _prompt_ids_and_tokens(tokenizer: Any, prompt: str, enable_thinking: bool) -> List[int]:
    return render_dory2_ids(tokenizer, prompt, enable_thinking=enable_thinking)


@torch.no_grad()
def generate_dory2_plain_batch(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    enable_thinking: bool,
    max_new_tokens: int,
    batch_size: int = 4,
    num_loops: int = 4,
    device: str = "cuda",
    temperature: float = 0.0,
    max_seq_len: int = 1400,
    early_stop_final_answer: bool = False,
    deadline: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Frozen Dory2 greedy/sampled generation with fresh caches per batch."""
    if not prompts:
        return []
    id_lists = [
        _prompt_ids_and_tokens(tokenizer, p, enable_thinking) for p in prompts
    ]
    id_lists = [x[-max_seq_len:] if len(x) > max_seq_len else x for x in id_lists]
    pad_id = int(
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    eos_ids = dory2_eos_ids(tokenizer)
    results: List[Optional[Dict[str, Any]]] = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(id_lists[i]))
    temp = float(temperature or 0.0)
    logits_kw = {"logits_to_keep": 1}
    for start in range(0, len(order), int(batch_size)):
        idxs = order[start : start + int(batch_size)]
        if deadline is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
        if deadline is not None:
            import time

            if time.time() > deadline:
                raise TimeoutError("dory2 plain decode deadline")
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
            [torch.Generator(device=device).manual_seed(5000 + int(i)) for i in idxs]
            if temp > 0.0
            else None
        )
        with torch.inference_mode():
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=positions,
                use_cache=True,
                num_loops=int(num_loops),
                **logits_kw,
            )
            past = out.past_key_values
            logits = out.logits[:, -1, :]
            current_mask = attention_mask
            for _ in range(int(max_new_tokens)):
                if deadline is not None:
                    import time

                    if time.time() > deadline:
                        raise TimeoutError("dory2 plain decode deadline")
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
                    if early_stop_final_answer:
                        texts[r] = tokenizer.decode(
                            generated[r], skip_special_tokens=True
                        )
                        if FINAL_ANSWER_RE.search(texts[r]):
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
                    num_loops=int(num_loops),
                    **logits_kw,
                )
                past = out.past_key_values
                logits = out.logits[:, -1, :]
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
        # Drop per-batch cache/logits references before allocating the next
        # batch's fresh cache (cleared across loop-count switches too).
        cache = None
        past = None
        out = None
        logits = None
        masked = None
        input_ids = attention_mask = positions = current_mask = None
        generated = []
        row_masks = []
        row_schemas = []
    return [r for r in results if r is not None]


def _apply_bitmask(
    logits: torch.Tensor,
    active_rows: Sequence[int],
    row_masks: Sequence[Any],
) -> torch.Tensor:
    """Apply one XGrammar matcher bitmask per active row (copied contract)."""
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
        shifts = torch.arange(32, device=words.device, dtype=torch.int64).view(1, 1, 32)
        bits = ((words.unsqueeze(-1) >> shifts) & 1).reshape(len(active_rows), -1)
        allowed = torch.zeros(
            (len(active_rows), vocab), dtype=torch.bool, device=out.device
        )
        allowed[:, :grammar_vocab] = bits[:, :grammar_vocab].bool().to(out.device)
        rows = rows.masked_fill(~allowed, float("-inf"))
    out[list(active_rows)] = rows
    return out


@torch.no_grad()
def decode_dory2_constrained_batch(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    schemas: Optional[Sequence[Mapping[str, Any]]] = None,
    schema: Optional[Mapping[str, Any]] = None,
    enable_thinking: bool = False,
    max_new_tokens: int = 128,
    batch_size: int = 8,
    num_loops: int = 4,
    device: str = "cuda",
    temperature: float = 0.0,
    seed_base: int = 1000,
    max_seq_len: int = 1024,
    repetition_penalty: float = 1.0,
    no_repeat_guard: Any = None,
    deadline: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Batched Dory2 decode under one per-row XGrammar schema.

    A fresh :class:`Dory2Cache` is used per batch (cleared between loop
    switches).  ``schemas`` supplies one JSON schema per prompt; otherwise
    ``schema`` is shared across the batch.
    """
    if not prompts:
        return []
    if schemas is not None and len(schemas) != len(prompts):
        raise ValueError("schemas and prompts must have the same length")
    if schemas is None:
        if schema is None:
            raise ValueError("either schema or schemas is required")
        schemas = [schema] * len(prompts)
    try:
        from onb.backends.constrained_json import _XGrammarMask, validate_json_text
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("constrained Dory2 decode requires xgrammar/onb") from exc

    id_lists = [
        _prompt_ids_and_tokens(tokenizer, p, enable_thinking) for p in prompts
    ]
    id_lists = [x[-max_seq_len:] if len(x) > max_seq_len else x for x in id_lists]
    pad_id = int(
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    eos_ids = dory2_eos_ids(tokenizer)
    results: List[Optional[Dict[str, Any]]] = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(id_lists[i]))
    temp = float(temperature or 0.0)
    logits_kw = {"logits_to_keep": 1}
    for start in range(0, len(order), int(batch_size)):
        idxs = order[start : start + int(batch_size)]
        if deadline is not None:
            import time

            if time.time() > deadline:
                raise TimeoutError("dory2 constrained decode deadline")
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
        for s in row_schemas:
            mask = _XGrammarMask(s, tokenizer)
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
        with torch.inference_mode():
            # Fresh cache per call, so switching num_loops never reuses stale
            # recurrence/conv states.
            from experiments.folio_loop.dory2_model import Dory2Cache

            cache = Dory2Cache()
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=prefill_positions,
                past_key_values=cache,
                use_cache=True,
                num_loops=int(num_loops),
                **logits_kw,
            )
            past = out.past_key_values
            logits = out.logits[:, -1, :]
            current_mask = attention_mask
            for _ in range(int(max_new_tokens)):
                if deadline is not None:
                    import time

                    if time.time() > deadline:
                        raise TimeoutError("dory2 constrained decode deadline")
                active = [r for r in range(batch) if not finished[r]]
                if not active:
                    break
                masked = _apply_bitmask(
                    logits, active, [row_masks[r] for r in active]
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
                    num_loops=int(num_loops),
                    **logits_kw,
                )
                past = out.past_key_values
                logits = out.logits[:, -1, :]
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
        # Drop per-batch cache/logits references before allocating the next
        # batch's fresh cache (cleared across loop-count switches too).
        cache = None
        past = None
        out = None
        logits = None
        masked = None
        input_ids = attention_mask = positions = current_mask = None
        generated = []
        row_masks = []
        row_schemas = []
    return [r for r in results if r is not None]
