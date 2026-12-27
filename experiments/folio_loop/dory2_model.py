"""Standalone inference implementation of NVIDIA Nemotron-Labs Dory2.0.

Dory2.0 (``nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16``) is a looped hybrid
decoder: 14 input layers, 24 shared recurrent layers run ``k`` times with
per-loop conditioning, and 14 output layers.  Each layer is one of three
mixers: gated delta product (GDP / linear attention), grouped-query attention
without positional embeddings, or a squared-ReLU MLP.

This module is a compact inference-only adaptation of the reference forward in
NVIDIA-NeMo/Automodel ``nemo_automodel/components/models/dory2`` (Apache-2.0,
Copyright NVIDIA Corporation), which follows the vLLM Dory2 implementation.
The official Hugging Face checkpoint ships no remote Python code, so we load
its safetensors shards directly into matching parameter names.  Model weights
are released under OpenMDW-1.1; this wrapper code keeps the upstream Apache-2.0
attribution above and is separate from the repository's core license.

For prefill we call flash-linear-attention's chunked gated delta rule (GDP)
kernel; for one-token incremental decode we call its fused recurrent kernel on
the ``m = 3`` virtual householder steps.  Attention uses PyTorch SDPA.  The
torch GDP path is a numerically faithful CPU/small-test fallback.
"""

from __future__ import annotations

import glob
import json
import math
import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn


# ---------------------------------------------------------------------------
# GDP kernels (adapted from NeMo Automodel dory2/gdp.py, Apache-2.0)
# ---------------------------------------------------------------------------

_L2_EPS = 1e-6


def _l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + _L2_EPS)


def _delta_update(state: torch.Tensor, key: torch.Tensor, value: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    error = value - torch.einsum("...hk,...hkv->...hv", key, state)
    return state + torch.einsum("...hk,...hv->...hkv", key, beta.unsqueeze(-1) * error)


def _positions(cu_seqlens: torch.Tensor, tokens: int) -> torch.Tensor:
    token = torch.arange(tokens, device=cu_seqlens.device)
    starts = cu_seqlens[:-1].long()
    sequence = torch.bucketize(token, starts, right=True) - 1
    return token - starts[sequence]


def _gdp_gates_torch(
    a: torch.Tensor, b: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    log_decay = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    return log_decay, torch.sigmoid(b)


def _gated_group_rms_norm(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, group: int, eps: float
) -> torch.Tensor:
    gated = x.float() * F.silu(gate.float())
    grouped = gated.view(*gated.shape[:-1], -1, group)
    grouped = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + eps)
    return (grouped.view_as(gated) * weight.float()).to(x.dtype)


def _causal_conv1d_prefill(
    x: torch.Tensor, weight: torch.Tensor, cu_seqlens: torch.Tensor
) -> torch.Tensor:
    position = _positions(cu_seqlens, x.shape[0])
    taps = x.float()
    width = weight.shape[-1]
    output = taps * weight[:, width - 1].float()
    for lag in range(1, width):
        earlier = F.pad(taps, (0, 0, lag, 0))[: x.shape[0]].masked_fill(
            (position < lag).unsqueeze(-1), 0.0
        )
        output = output + earlier * weight[:, width - 1 - lag].float()
    return F.silu(output).to(x.dtype)


def _causal_conv1d_step(
    x: torch.Tensor, weight: torch.Tensor, state: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    window = torch.cat((state, x.unsqueeze(-1)), dim=-1)
    output = F.silu((window.float() * weight.float()).sum(-1)).to(x.dtype)
    return output, window[..., 1:]


def _gdp_prefill_torch(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    output_final_state: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    tokens, key_heads, key_dim = query.shape
    num_householder = key.shape[0] // max(tokens, 1)
    value_heads, value_dim = value.shape[1:]
    groups = value_heads // key_heads
    q = _l2_normalize(query.float()).repeat_interleave(groups, dim=1) * key_dim**-0.5
    k = _l2_normalize(key.float()).repeat_interleave(groups, dim=1).view(
        tokens, num_householder, value_heads, -1
    )
    v = value.float().view(tokens, num_householder, value_heads, value_dim)
    b = beta.float().view(tokens, num_householder, value_heads)
    decay = log_decay.float().exp()
    outputs: List[torch.Tensor] = []
    finals: List[torch.Tensor] = []
    bounds = cu_seqlens.tolist()
    for start, end in zip(bounds[:-1], bounds[1:]):
        state = q.new_zeros(value_heads, key_dim, value_dim)
        for t in range(start, end):
            state = state * decay[t][:, None, None]
            for step in range(num_householder):
                state = _delta_update(state, k[t, step], v[t, step], b[t, step])
            outputs.append(torch.einsum("hk,hkv->hv", q[t], state))
        finals.append(state)
    output = (
        torch.stack(outputs)
        if outputs
        else value.new_zeros(0, value_heads, value_dim, dtype=torch.float32)
    )
    final = torch.stack(finals) if output_final_state else None
    return output.to(value.dtype), final


def _gdp_prefill_fla(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    output_final_state: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    tokens, key_heads, key_dim = query.shape
    num_householder = key.shape[0] // max(tokens, 1)
    value_heads = value.shape[1]
    dtype = value.dtype if value.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    virtual_query = query.new_zeros(
        tokens, num_householder, key_heads, key_dim, dtype=dtype
    )
    virtual_query[:, -1] = query.to(dtype)
    virtual_decay = log_decay.new_zeros(
        tokens, num_householder, value_heads, dtype=torch.float32
    )
    virtual_decay[:, 0] = log_decay
    output, final = chunk_gated_delta_rule(
        virtual_query.view(1, tokens * num_householder, key_heads, key_dim),
        key.unsqueeze(0).to(dtype),
        value.unsqueeze(0).to(dtype),
        virtual_decay.view(1, tokens * num_householder, value_heads),
        beta.unsqueeze(0).to(dtype),
        scale=key_dim**-0.5,
        initial_state=None,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=(cu_seqlens * num_householder).long(),
    )
    output = output.view(tokens, num_householder, value_heads, -1)[:, -1]
    return output.to(value.dtype), final


def _gdp_step_torch(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # query [B, H, K]; key [B, m, H, K]; value [B, m, HV, V]; beta [B, m, HV]
    groups = value.shape[-2] // key.shape[-2]
    q = _l2_normalize(query.float()).repeat_interleave(groups, dim=1) * query.shape[-1] ** -0.5
    k = _l2_normalize(key.float()).repeat_interleave(groups, dim=2)
    state = state * log_decay.float().exp()[..., None, None]
    for step in range(key.shape[1]):
        state = _delta_update(
            state, k[:, step], value[:, step].float(), beta[:, step].float()
        )
    output = torch.einsum("bhk,bhkv->bhv", q, state)
    return output.to(value.dtype), state


def _gdp_step_fla(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule

    batch, num_householder, key_heads, key_dim = key.shape
    value_heads, value_dim = value.shape[-2:]
    dtype = value.dtype if value.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    q_virtual = query.new_zeros(batch, num_householder, key_heads, key_dim, dtype=dtype)
    q_virtual[:, -1] = query.to(dtype)
    g_virtual = log_decay.new_zeros(batch, num_householder, value_heads, dtype=torch.float32)
    g_virtual[:, 0] = log_decay.float()
    output, final = fused_recurrent_gated_delta_rule(
        q=q_virtual,
        k=key.to(dtype),
        v=value.to(dtype),
        g=g_virtual,
        beta=beta.to(dtype),
        scale=key_dim**-0.5,
        initial_state=state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    return output[:, -1].to(value.dtype), final


# ---------------------------------------------------------------------------
# Layers (adapted from NeMo Automodel dory2/layers.py, Apache-2.0)
# ---------------------------------------------------------------------------


class Dory2RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return xf.to(x.dtype) * self.weight.to(x.dtype)


class Dory2Attention(nn.Module):
    def __init__(self, config: Any, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.scale = config.head_dim**-0.5
        hidden = config.hidden_size
        self.q_proj = nn.Linear(
            hidden, config.num_attention_heads * config.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            hidden, config.num_key_value_heads * config.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            hidden, config.num_key_value_heads * config.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * config.head_dim, hidden, bias=False
        )

    def forward(self, x: torch.Tensor, stream: "_Stream", slot: int) -> torch.Tensor:
        tokens = x.shape[0]
        query = self.q_proj(x).view(tokens, -1, self.head_dim)
        key = self.k_proj(x).view(tokens, -1, self.head_dim)
        value = self.v_proj(x).view(tokens, -1, self.head_dim)
        generation = stream.generation
        cache = generation.cache if generation is not None else None

        if generation is None or not generation.incremental:
            if cache is not None:
                cache.attn_k[slot] = _pad_cache_rows(
                    key, generation.valid, generation.rows, generation.new_tokens
                ).transpose(1, 2).contiguous()
                cache.attn_v[slot] = _pad_cache_rows(
                    value, generation.valid, generation.rows, generation.new_tokens
                ).transpose(1, 2).contiguous()
            output = _varlen_sdpa(query, key, value, stream.cu_seqlens, self.scale)
        else:
            rows, new = generation.rows, generation.new_tokens
            q = query.view(rows, new, -1, self.head_dim).transpose(1, 2)
            k_new = key.view(rows, new, -1, self.head_dim).transpose(1, 2).contiguous()
            v_new = value.view(rows, new, -1, self.head_dim).transpose(1, 2).contiguous()
            all_k = torch.cat([cache.attn_k[slot], k_new], dim=2)
            all_v = torch.cat([cache.attn_v[slot], v_new], dim=2)
            cache.attn_k[slot] = all_k
            cache.attn_v[slot] = all_v
            total = all_k.shape[2]
            causal = torch.ones(new, total, dtype=torch.bool, device=x.device).tril(total - new)
            mask = causal[None, None] & generation.key_mask[:, None, None, :]
            output = F.scaled_dot_product_attention(
                q, all_k, all_v, attn_mask=mask, scale=self.scale, enable_gqa=True
            )
            output = output.transpose(1, 2).reshape(tokens, -1, self.head_dim)
        return self.o_proj(output.reshape(tokens, -1))


def _pad_cache_rows(
    key_or_value: torch.Tensor, valid: torch.Tensor, rows: int, length: int
) -> torch.Tensor:
    padded = key_or_value.new_zeros(rows, length, *key_or_value.shape[1:])
    padded[valid] = key_or_value
    return padded


def _varlen_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    outputs = []
    bounds = cu_seqlens.tolist()
    for start, end in zip(bounds[:-1], bounds[1:]):
        if end == start:
            continue
        q, k, v = (t[start:end].transpose(0, 1) for t in (query, key, value))
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, scale=scale, enable_gqa=True
        )
        outputs.append(out.transpose(0, 1))
    return torch.cat(outputs) if outputs else torch.empty_like(query)


class Dory2MLP(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, stream: "_Stream", slot: int) -> torch.Tensor:
        return self.down_proj(F.relu(self.up_proj(x)).pow(2))


class Dory2GatedDeltaProduct(nn.Module):
    def __init__(self, config: Any, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        hidden = config.hidden_size
        self.num_householder = m = config.linear_num_householder
        self.key_head_dim = config.linear_key_head_dim
        self.value_head_dim = config.linear_value_head_dim
        self.value_dim = config.linear_num_value_heads * config.linear_value_head_dim
        self.key_dim = config.linear_num_key_heads * config.linear_key_head_dim
        self.norm_group = self.value_dim // config.linear_num_key_heads
        self.eps = config.rms_norm_eps
        self.z_proj = nn.Linear(hidden, self.value_dim, bias=False)
        self.v_proj = nn.Linear(hidden, m * self.value_dim, bias=False)
        self.k_proj = nn.Linear(hidden, m * self.key_dim, bias=False)
        self.q_proj = nn.Linear(hidden, self.key_dim, bias=False)
        self.b_proj = nn.Linear(hidden, m * config.linear_num_value_heads, bias=False)
        self.a_proj = nn.Linear(hidden, config.linear_num_value_heads, bias=False)
        conv_dim = m * self.value_dim + (m + 1) * self.key_dim
        self.conv_blocks = (m * self.value_dim, m * self.key_dim, self.key_dim)
        self.conv1d = nn.Conv1d(
            conv_dim,
            conv_dim,
            kernel_size=config.linear_conv_kernel_dim,
            groups=conv_dim,
            padding=config.linear_conv_kernel_dim - 1,
            bias=False,
        )
        self.dt_bias = nn.Parameter(torch.ones(config.linear_num_value_heads))
        self.A_log = nn.Parameter(torch.zeros(config.linear_num_value_heads))
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.ones(self.value_dim))
        self.out_proj = nn.Linear(self.value_dim, hidden, bias=False)

    def forward(self, x: torch.Tensor, stream: "_Stream", slot: int) -> torch.Tensor:
        tokens, m = x.shape[0], self.num_householder
        gate = self.z_proj(x)
        mixed = torch.cat([self.v_proj(x), self.k_proj(x), self.q_proj(x)], dim=-1)
        b, a = self.b_proj(x), self.a_proj(x)
        convolved = self._convolve(mixed, stream, slot)
        value, key, query = convolved.split(self.conv_blocks, dim=-1)
        value = value.reshape(tokens * m, -1, self.value_head_dim)
        key = key.reshape(tokens * m, -1, self.key_head_dim)
        query = query.reshape(tokens, -1, self.key_head_dim)
        log_decay, beta = _gdp_gates_torch(a, b, self.A_log, self.dt_bias)
        beta = beta.reshape(tokens * m, -1)
        output = self._recur(query, key, value, log_decay, beta, stream, slot)
        output = _gated_group_rms_norm(
            output.reshape(tokens, self.value_dim),
            gate,
            self.norm.weight,
            self.norm_group,
            self.eps,
        )
        return self.out_proj(output)

    def _convolve(self, mixed: torch.Tensor, stream: "_Stream", slot: int) -> torch.Tensor:
        weight = self.conv1d.weight.squeeze(1)
        generation = stream.generation
        cache = generation.cache if generation is not None else None
        if generation is None or not generation.incremental:
            if cache is not None:
                width = weight.shape[-1]
                padded = mixed.new_zeros(
                    generation.rows, generation.new_tokens, mixed.shape[-1]
                )
                padded[generation.valid] = mixed
                history = F.pad(
                    padded.transpose(1, 2), (width - 1, 0)
                )[..., -(width - 1) :]
                cache.conv_states[slot] = history.contiguous()
            return _causal_conv1d_prefill(mixed, weight, stream.cu_seqlens)
        state = cache.conv_states[slot]
        rows = mixed.view(generation.rows, generation.new_tokens, -1)
        outputs = []
        for step in range(generation.new_tokens):
            out, state = _causal_conv1d_step(rows[:, step], weight, state)
            outputs.append(out)
        cache.conv_states[slot] = state
        return torch.stack(outputs, dim=1).reshape_as(mixed)

    def _recur(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        log_decay: torch.Tensor,
        beta: torch.Tensor,
        stream: "_Stream",
        slot: int,
    ) -> torch.Tensor:
        generation = stream.generation
        kernel = stream.kernel
        if generation is None:
            if kernel == "fla" and query.is_cuda:
                output, _ = _gdp_prefill_fla(
                    query, key, value, log_decay, beta, stream.cu_seqlens,
                    output_final_state=False,
                )
            else:
                output, _ = _gdp_prefill_torch(
                    query, key, value, log_decay, beta, stream.cu_seqlens,
                    output_final_state=False,
                )
            return output
        cache, m = generation.cache, self.num_householder
        if not generation.incremental:
            if kernel == "fla" and query.is_cuda:
                output, final = _gdp_prefill_fla(
                    query, key, value, log_decay, beta, stream.cu_seqlens,
                    output_final_state=True,
                )
            else:
                output, final = _gdp_prefill_torch(
                    query, key, value, log_decay, beta, stream.cu_seqlens,
                    output_final_state=True,
                )
            cache.recurrent_states[slot] = final
            return output
        rows, new = generation.rows, generation.new_tokens
        state = cache.recurrent_states[slot]
        q = query.view(rows, new, *query.shape[1:])
        log_decay = log_decay.view(rows, new, -1)
        k = key.view(rows, new, m, *key.shape[1:])
        v = value.view(rows, new, m, *value.shape[1:])
        beta = beta.view(rows, new, m, -1)
        outputs = []
        for step in range(new):
            if kernel == "fla" and query.is_cuda:
                out, state = _gdp_step_fla(
                    q[:, step], k[:, step], v[:, step], log_decay[:, step],
                    beta[:, step], state,
                )
            else:
                out, state = _gdp_step_torch(
                    q[:, step], k[:, step], v[:, step], log_decay[:, step],
                    beta[:, step], state,
                )
            outputs.append(out)
        cache.recurrent_states[slot] = state
        return torch.stack(outputs, dim=1).flatten(0, 1)


class Dory2LoopConditioner(nn.Module):
    def __init__(self, cond_dim: int) -> None:
        super().__init__()
        self.cond_dim = cond_dim
        self.mlp = nn.Sequential(
            nn.Linear(2 * cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

    def forward(self, progress: torch.Tensor, budget: torch.Tensor) -> torch.Tensor:
        weight = self.mlp[0].weight
        embedding = torch.cat(
            [_sinusoidal(progress, self.cond_dim), _sinusoidal(budget, self.cond_dim)],
            dim=-1,
        )
        return self.mlp(embedding.to(weight.dtype))


def _sinusoidal(value: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(100.0)
        * torch.arange(half, device=value.device, dtype=torch.float32)
        / half
    )
    args = value[:, None].float() * freqs * 100.0
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class Dory2LoopConditioning(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        hidden = config.hidden_size
        cond = config.loop_conditioning_hidden_size
        rank = config.loop_adapter_rank
        self.gamma_head = nn.Linear(cond, hidden)
        self.beta_head = nn.Linear(cond, hidden)
        self.gate_head = nn.Linear(cond, hidden)
        self.adapter_gate = nn.Linear(cond, rank) if rank else None
        self.down_proj = nn.Linear(hidden, rank, bias=False) if rank else None
        self.up_proj = nn.Linear(rank, hidden, bias=False) if rank else None

    def modulate(self, normed: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = (1 + self.gamma_head(cond)) * normed + self.beta_head(cond)
        if self.adapter_gate is not None:
            hidden = hidden + self.up_proj(
                self.adapter_gate(cond) * self.down_proj(hidden)
            )
        return hidden, 1 + self.gate_head(cond)


class Dory2LoopSeam(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        hidden = config.hidden_size
        cond = config.loop_conditioning_hidden_size
        self.entry_norm = Dory2RMSNorm(hidden, config.rms_norm_eps)
        self.entry_gamma = nn.Linear(cond, hidden)
        self.entry_beta = nn.Linear(cond, hidden)
        self.exit_gate = nn.Linear(cond, hidden)
        self.input_mix = nn.Linear(cond, hidden) if config.loop_input_mixing else None

    def entry(self, loop_input: torch.Tensor, input_h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        output = (1 + self.entry_gamma(cond)) * self.entry_norm(loop_input) + self.entry_beta(cond)
        if self.input_mix is not None:
            output = output + self.input_mix(cond) * input_h
        return output

    def exit(self, state: torch.Tensor, new_state: torch.Tensor, cond: torch.Tensor, loop: int) -> torch.Tensor:
        gate = (1.0 if loop == 0 else 0.0) + self.exit_gate(cond)
        return state + gate * (new_state - state)


class Dory2StateUpdate(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.base_alpha_raw = nn.Parameter(torch.zeros(config.hidden_size))

    def forward(self, state: torch.Tensor, new_state: torch.Tensor, loop_input: torch.Tensor) -> torch.Tensor:
        step = torch.sigmoid(self.proj(loop_input)) * F.softplus(self.base_alpha_raw)
        return state + step * (new_state - state)


class Dory2DecoderLayer(nn.Module):
    def __init__(self, config: Any, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.norm = Dory2RMSNorm(config.hidden_size, config.rms_norm_eps)
        if self.layer_type == "linear_attention":
            self.mixer = Dory2GatedDeltaProduct(config, layer_idx)
        elif self.layer_type == "full_attention":
            self.mixer = Dory2Attention(config, layer_idx)
        elif self.layer_type == "mlp":
            self.mixer = Dory2MLP(config)
        else:
            raise ValueError(f"unsupported Dory2 layer type: {self.layer_type!r}")
        self.loop_conditioning = (
            Dory2LoopConditioning(config) if layer_idx >= config.n_input_layers else None
        )

    def forward(
        self,
        x: torch.Tensor,
        stream: "_Stream",
        cond: Optional[torch.Tensor] = None,
        slot: Optional[int] = None,
    ) -> torch.Tensor:
        slot = self.layer_idx if slot is None else slot
        hidden = self.norm(x)
        gate = None
        if cond is not None and self.loop_conditioning is not None:
            hidden, gate = self.loop_conditioning.modulate(hidden, cond)
        hidden = self.mixer(hidden, stream, slot)
        if gate is not None:
            hidden = hidden * gate
        return x + hidden


# ---------------------------------------------------------------------------
# Token stream/cache and model
# ---------------------------------------------------------------------------


@dataclass
class _Generation:
    cache: "Dory2Cache"
    rows: int
    incremental: bool
    new_tokens: int
    valid: torch.Tensor
    key_mask: Optional[torch.Tensor]
    kernel: str


@dataclass
class _Stream:
    cu_seqlens: torch.Tensor
    max_seqlen: int
    generation: Optional[_Generation] = None
    kernel: str = "torch"


class Dory2Cache:
    def __init__(self) -> None:
        self.attn_k: Dict[int, torch.Tensor] = {}
        self.attn_v: Dict[int, torch.Tensor] = {}
        self.conv_states: Dict[int, torch.Tensor] = {}
        self.recurrent_states: Dict[int, torch.Tensor] = {}
        self.tokens = 0
        self.num_loops: Optional[int] = None


class Dory2Model(nn.Module):
    def __init__(self, config: Any, kernel: str = "fla") -> None:
        super().__init__()
        self.config = config
        self.kernel = kernel
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Dory2DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm_f = Dory2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.loop_conditioner = Dory2LoopConditioner(config.loop_conditioning_hidden_size)
        self.loop_seam = Dory2LoopSeam(config)
        self.state_update = Dory2StateUpdate(config)
        # When True, training runs the frozen prelude + core x k propagation
        # strictly under torch.no_grad() and detaches the coda input before the
        # 14 coda layers, keeping autograd/checkpointing on coda-only LoRA.
        self.coda_autograd_only = False
        self._last_coda_input_grad_fn_is_none = None
        self._last_coda_input_requires_grad = None
        self._last_coda_from_cached_h_core = None

    def loop_conditions(self, num_loops: int) -> torch.Tensor:
        max_loops = self.config.loop_conditioning_max_loops
        device = self.loop_conditioner.mlp[0].weight.device
        progress = torch.tensor(
            [(t + 1) / num_loops for t in range(num_loops)] + [1.0],
            device=device,
            dtype=torch.float32,
        )
        budget = torch.full_like(progress, min(num_loops, max_loops) / max_loops)
        return self.loop_conditioner(progress, budget)

    def _forward_prefix(
        self,
        inputs_embeds: torch.Tensor,
        stream: _Stream,
        conds: torch.Tensor,
        num_loops: int,
    ) -> torch.Tensor:
        c = self.config
        n_in, n_rec = c.n_input_layers, c.n_recurrent_layers
        h = self._run_segment(self.layers[:n_in], inputs_embeds, stream, None, 0)
        input_h, state = h, h
        for loop in range(num_loops):
            loop_input = state + input_h
            x = loop_input if loop == 0 else self.loop_seam.entry(loop_input, input_h, conds[loop])
            x = self._run_segment(
                self.layers[n_in : n_in + n_rec],
                x,
                stream,
                conds[loop],
                loop * c.num_hidden_layers,
            )
            new_state = self.state_update(state, x, loop_input)
            state = self.loop_seam.exit(state, new_state, conds[loop], loop)
        return state

    def extract_prefix_hidden(
        self,
        inputs_embeds: torch.Tensor,
        stream: _Stream,
        num_loops: Optional[int] = None,
    ) -> torch.Tensor:
        """Return detached frozen prelude + core x k hidden state ``h_core``.

        Runs strictly under ``torch.no_grad()`` in the same flattened valid-token
        stream layout used by :meth:`forward`, so the returned tensor can be
        cached (float16) and later fed to :meth:`forward_coda_from_h_core`.
        """
        c = self.config
        num_loops = c.n_recurrent_loops if num_loops is None else int(num_loops)
        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")
        with torch.no_grad():
            conds = self.loop_conditions(num_loops)
            state = self._forward_prefix(inputs_embeds, stream, conds, num_loops)
            return state.detach()

    def forward_coda_from_h_core(
        self,
        h_core: torch.Tensor,
        stream: _Stream,
        num_loops: Optional[int] = None,
    ) -> torch.Tensor:
        """Run only the 14 trainable coda layers from a cached ``h_core``.

        ``h_core`` is a flat valid-token tensor matching ``stream.cu_seqlens``;
        it is detached / marked leaf-requires-grad so autograd and gradient
        checkpointing stay confined to the coda-only LoRA graph.
        """
        c = self.config
        num_loops = c.n_recurrent_loops if num_loops is None else int(num_loops)
        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")
        n_in, n_rec = c.n_input_layers, c.n_recurrent_layers
        conds = self.loop_conditions(num_loops)
        if torch.is_grad_enabled():
            h_core = h_core.detach()
            if not h_core.requires_grad:
                h_core.requires_grad_(True)
        else:
            h_core = h_core.detach()
        self._last_coda_input_grad_fn_is_none = bool(h_core.grad_fn is None)
        self._last_coda_input_requires_grad = bool(h_core.requires_grad)
        self._last_coda_from_cached_h_core = True
        h = self._run_segment(
            self.layers[n_in + n_rec :],
            h_core,
            stream,
            conds[num_loops],
            0,
        )
        return self.norm_f(h)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        stream: _Stream,
        num_loops: Optional[int] = None,
    ) -> torch.Tensor:
        c = self.config
        num_loops = c.n_recurrent_loops if num_loops is None else int(num_loops)
        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")
        n_in, n_rec = c.n_input_layers, c.n_recurrent_layers
        isolate_coda = bool(getattr(self, "coda_autograd_only", False))
        if isolate_coda and torch.is_grad_enabled():
            with torch.no_grad():
                conds = self.loop_conditions(num_loops)
                state = self._forward_prefix(inputs_embeds, stream, conds, num_loops)
            h_core = state.detach()
            if not h_core.requires_grad:
                h_core.requires_grad_(True)
            self._last_coda_input_grad_fn_is_none = bool(h_core.grad_fn is None)
            self._last_coda_input_requires_grad = bool(h_core.requires_grad)
            self._last_coda_from_cached_h_core = False
            h = self._run_segment(
                self.layers[n_in + n_rec :],
                h_core,
                stream,
                conds[num_loops],
                0,
            )
        else:
            conds = self.loop_conditions(num_loops)
            state = self._forward_prefix(inputs_embeds, stream, conds, num_loops)
            h = self._run_segment(
                self.layers[n_in + n_rec :], state, stream, conds[num_loops], 0
            )
        return self.norm_f(h)

    def _run_segment(
        self,
        layers: Sequence[Dory2DecoderLayer],
        h: torch.Tensor,
        stream: _Stream,
        cond: Optional[torch.Tensor],
        slot_offset: int,
    ) -> torch.Tensor:
        for layer in layers:
            h = layer(h, stream, cond, layer.layer_idx + slot_offset)
        return h


def _cu_seqlens_from_valid(valid: torch.Tensor) -> torch.Tensor:
    """Row-wise contiguous valid tokens -> cumulative sequence boundaries."""
    rows, length = valid.shape
    row_of = torch.arange(rows, device=valid.device).unsqueeze(1).expand_as(valid)
    flat_valid = valid.reshape(-1)
    flat_rows = row_of.reshape(-1)[flat_valid]
    if flat_valid.numel() == 0:
        return torch.zeros(1, dtype=torch.int32, device=valid.device)
    starts = torch.ones_like(flat_rows, dtype=torch.bool)
    if flat_rows.numel() > 1:
        starts[1:] = flat_rows[1:] != flat_rows[:-1]
    boundaries = torch.nonzero(starts).flatten().to(torch.int32)
    total = torch.tensor([flat_valid.sum()], dtype=torch.int32, device=valid.device)
    return torch.cat([boundaries, total])


class Dory2ForCausalLM(nn.Module):
    def __init__(self, config: Any, kernel: str = "fla") -> None:
        super().__init__()
        self.config = config
        self.kernel = kernel
        self.model = Dory2Model(config, kernel=kernel)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def extract_h_core(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        num_loops: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Extract detached float valid-token ``h_core`` for a prefill batch.

        Returns ``h_core_flat`` in row-major valid-token order plus the boolean
        valid mask and per-row lengths; splitting by lengths recovers each row's
        ``[len_i, hidden]`` tensor for the optional disk cache.
        """
        rows, new_tokens = input_ids.shape[:2]
        if attention_mask is None:
            valid_mask = torch.ones(
                rows, new_tokens, dtype=torch.bool, device=input_ids.device
            )
        else:
            valid_mask = attention_mask[:, -new_tokens:] > 0
        if not bool(valid_mask.any()):
            raise ValueError("empty Dory2 prompt batch")
        flat_ids = input_ids[valid_mask]
        embeds = self.model.embed_tokens(flat_ids)
        cu = _cu_seqlens_from_valid(valid_mask)
        lengths = cu[1:] - cu[:-1]
        max_seqlen = int(lengths.max().item()) if lengths.numel() else 0
        stream = _Stream(cu, max_seqlen, generation=None, kernel=self.kernel)
        num_loops_use = int(
            self.config.n_recurrent_loops if num_loops is None else num_loops
        )
        h_core_flat = self.model.extract_prefix_hidden(
            embeds, stream, num_loops_use
        )
        return {
            "h_core_flat": h_core_flat,
            "valid_mask": valid_mask,
            "lengths": [int(x) for x in lengths.tolist()],
            "cu_seqlens": cu,
            "num_loops": num_loops_use,
        }

    def forward_from_h_core(
        self,
        h_core: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        num_loops: Optional[int] = None,
        logits_to_keep: Any = 0,
    ) -> SimpleNamespace:
        """Run coda-only forward from padded ``[rows, seq, hidden]`` ``h_core``."""
        rows, new_tokens = h_core.shape[:2]
        if attention_mask is None:
            valid_mask = torch.ones(
                rows, new_tokens, dtype=torch.bool, device=h_core.device
            )
        else:
            valid_mask = attention_mask[:, -new_tokens:] > 0
        if not bool(valid_mask.any()):
            raise ValueError("empty Dory2 cached h_core batch")
        flat_h_core = h_core[valid_mask]
        cu = _cu_seqlens_from_valid(valid_mask)
        lengths = cu[1:] - cu[:-1]
        max_seqlen = int(lengths.max().item()) if lengths.numel() else 0
        num_loops_use = int(
            self.config.n_recurrent_loops if num_loops is None else num_loops
        )
        stream = _Stream(cu, max_seqlen, generation=None, kernel=self.kernel)
        flat_hidden = self.model.forward_coda_from_h_core(
            flat_h_core, stream, num_loops_use
        )
        hidden = flat_hidden.new_zeros(rows, new_tokens, flat_hidden.shape[-1])
        hidden[valid_mask] = flat_hidden
        if isinstance(logits_to_keep, int):
            if logits_to_keep > 0:
                hidden_for_logits = hidden[:, -logits_to_keep:, :]
            else:
                hidden_for_logits = hidden
        else:
            hidden_for_logits = hidden[:, logits_to_keep, :]
        logits = self.lm_head(hidden_for_logits)
        return SimpleNamespace(logits=logits, past_key_values=None)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[Dory2Cache] = None,
        use_cache: Optional[bool] = None,
        logits_to_keep: Any = 0,
        num_loops: Optional[int] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        if use_cache is None:
            use_cache = True
        rows, new_tokens = input_ids.shape[:2]
        cache = past_key_values if use_cache else None
        if use_cache and cache is None:
            cache = Dory2Cache()
        incremental = cache is not None and cache.tokens > 0

        if attention_mask is None:
            valid_mask = torch.ones(
                rows, new_tokens, dtype=torch.bool, device=input_ids.device
            )
            key_mask = None
        else:
            valid_mask = attention_mask[:, -new_tokens:] > 0
            key_mask = attention_mask.bool() if incremental else None

        num_loops_use = int(self.config.n_recurrent_loops if num_loops is None else num_loops)
        if cache is not None and cache.num_loops not in (None, num_loops_use):
            raise ValueError(
                f"cannot reuse Dory2 cache built with {cache.num_loops} loops for {num_loops_use}"
            )

        if not incremental:
            if not bool(valid_mask.any()):
                raise ValueError("empty Dory2 prompt batch")
            flat_ids = input_ids[valid_mask]
            embeds = self.model.embed_tokens(flat_ids)
            cu = _cu_seqlens_from_valid(valid_mask)
            lengths = cu[1:] - cu[:-1]
            max_seqlen = int(lengths.max().item()) if lengths.numel() else 0
            generation = (
                _Generation(cache, rows, False, new_tokens, valid_mask, None, self.kernel)
                if cache is not None
                else None
            )
            stream = _Stream(cu, max_seqlen, generation=generation, kernel=self.kernel)
            flat_hidden = self.model(embeds, stream, num_loops_use)
            hidden = flat_hidden.new_zeros(rows, new_tokens, flat_hidden.shape[-1])
            hidden[valid_mask] = flat_hidden
            if cache is not None:
                cache.tokens += new_tokens
        else:
            if not bool(valid_mask.all()):
                raise ValueError("Dory2 incremental decode expects all new tokens valid")
            embeds = self.model.embed_tokens(input_ids.reshape(-1))
            total = rows * new_tokens
            cu = torch.arange(rows + 1, dtype=torch.int32, device=input_ids.device) * new_tokens
            key_mask_tensor = (
                key_mask
                if key_mask is not None
                else torch.ones(rows, cache.tokens + new_tokens, dtype=torch.bool, device=input_ids.device)
            )
            generation = _Generation(
                cache, rows, True, new_tokens, valid_mask, key_mask_tensor, self.kernel
            )
            stream = _Stream(cu, new_tokens, generation=generation, kernel=self.kernel)
            flat_hidden = self.model(embeds, stream, num_loops_use)
            hidden = flat_hidden.reshape(rows, new_tokens, -1)
            cache.tokens += new_tokens

        if cache is not None and cache.num_loops is None:
            cache.num_loops = num_loops_use

        if isinstance(logits_to_keep, int):
            if logits_to_keep > 0:
                hidden_for_logits = hidden[:, -logits_to_keep:, :]
            else:
                hidden_for_logits = hidden
        else:
            hidden_for_logits = hidden[:, logits_to_keep, :]
        logits = self.lm_head(hidden_for_logits)
        return SimpleNamespace(
            logits=logits,
            past_key_values=cache if use_cache else None,
        )


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_dory2_model(
    model_name: str,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    *,
    kernel: str = "fla",
    cache_dir: Optional[str] = None,
    local_files_only: bool = False,
) -> Tuple[Any, Dory2ForCausalLM]:
    """Download/read Dory2 config+checkpoint and return ``(tokenizer, model)``."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import PreTrainedTokenizerFast

    model_dir = snapshot_download(
        model_name,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        allow_patterns=[
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "special_tokens_map.json",
            "model.safetensors.index.json",
            "model-*.safetensors",
        ],
    )
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as fh:
        config = SimpleNamespace(**json.load(fh))
    # AutoTokenizer would route through AutoConfig and reject this new architecture;
    # the checkpoint ships a standard fast tokenizer.
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_dir, local_files_only=True)

    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device("meta"):
            model = Dory2ForCausalLM(config, kernel=kernel)
    finally:
        torch.set_default_dtype(previous_dtype)
    model.to_empty(device=device)

    params = dict(model.named_parameters())
    expected = set(params)
    shard_paths: List[str] = []
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as fh:
            weight_map = json.load(fh)["weight_map"]
        for filename in sorted(set(weight_map.values())):
            path = os.path.join(model_dir, filename)
            if not os.path.isfile(path):
                raise FileNotFoundError(path)
            shard_paths.append(path)
    else:
        shard_paths = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))

    loaded = set()
    with torch.no_grad():
        for path in shard_paths:
            with safe_open(path, framework="pt", device="cpu") as reader:
                for name in reader.keys():
                    if name not in params:
                        raise KeyError(f"unexpected checkpoint tensor {name!r} in {path}")
                    tensor = reader.get_tensor(name)
                    param = params[name]
                    if tuple(param.shape) != tuple(tensor.shape):
                        raise ValueError(
                            f"shape mismatch for {name}: param {tuple(param.shape)} vs ckpt {tuple(tensor.shape)}"
                        )
                    param.copy_(tensor.to(device=param.device, dtype=param.dtype))
                    loaded.add(name)
    missing = expected - loaded
    if missing:
        raise RuntimeError(f"missing checkpoint tensors: {sorted(missing)[:10]}")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tokenizer, model
