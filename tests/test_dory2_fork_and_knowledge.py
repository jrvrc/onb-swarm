"""CPU-only tests for EXP-006: WordNet bridge tool + Dory2 coda LoRA/GDP fork."""

from __future__ import annotations

import copy
import gc
import glob
import json
import math
import os
import subprocess
import sys
import tarfile
import time
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from experiments.folio_loop.dory2_eval import decode_dory2_constrained_batch
from experiments.folio_loop.dory2_model import Dory2ForCausalLM
from onb.backends.constrained_json import validate_json_text
from onb_swarm.dory2_fork import (
    Dory2ForkAdapter,
    caches_share_storage,
    compile_dory2_xgrammar,
    describe_dory2_cache,
    dory2_chat_template_contract,
    inspect_dory2_config,
    order_preserving_schema_text,
)
from onb_swarm.fol_compiler import (
    STATUS_CONSISTENT,
    solve_fol,
)
from onb_swarm.fol_compiler import build_fol_ast_schema
from onb_swarm.knowledge_tool import (
    KNOWLEDGE_TOOL_SCHEMA,
    BridgeConsistencyFilter,
    WordNetKnowledgeTool,
    collect_unary_predicates_from_asts,
)


def _tiny_dory2_config(*, vocab_size: int = 64, n_recurrent_loops: int = 4):
    return SimpleNamespace(
        architectures=["Dory2ForCausalLM"],
        model_type="dory2",
        vocab_size=int(vocab_size),
        hidden_size=16,
        rms_norm_eps=1e-5,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=2,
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
        n_recurrent_loops=int(n_recurrent_loops),
        loop_conditioning_hidden_size=8,
        loop_conditioning_max_loops=4,
        loop_adapter_rank=4,
        loop_input_mixing=True,
    )


def _tiny_model(seed: int = 0, *, vocab_size: int = 64):
    torch.manual_seed(int(seed))
    model = Dory2ForCausalLM(_tiny_dory2_config(vocab_size=vocab_size), kernel="torch")
    model.eval()
    return model


def _atom1(pred: str, arg: str, neg: bool = False):
    return {"op": "atom1", "pred": pred, "a": arg, "neg": neg}


# ---------------------------------------------------------------------------
# WordNet knowledge tool + consistency filter
# ---------------------------------------------------------------------------


def test_wordnet_bridges_isa_synonym_disjoint_contract_and_speed():
    tool = WordNetKnowledgeTool()
    # Cold load warms the NLTK corpus/provider; subsequent stories are <5 ms.
    tool.invoke({"predicates": {"Cat": 1, "Mammal": 1}})

    out = tool.invoke(
        {"predicates": {"Cat": 1, "Mammal": 1, "Dog": 1}, "story_id": "s1"}
    )
    assert out.status == "ok"
    assert out.facts_json["schema"] == KNOWLEDGE_TOOL_SCHEMA
    candidates = out.facts_json["candidates"]
    by_sig = {c["signature"]: c for c in candidates}
    isa = by_sig["isa:Cat->Mammal"]
    assert isa["kind"] == "isa"
    assert isa["formula"]["op"] == "forall"
    assert isa["formula"]["body"]["op"] == "implies"
    assert isa["formula"]["body"]["left"] == _atom1("Cat", "x")
    assert isa["formula"]["body"]["right"] == _atom1("Mammal", "x")
    disjoint = by_sig["disjoint:Cat->Dog"]
    assert disjoint["kind"] == "disjoint"
    assert disjoint["formula"]["body"]["op"] == "not"
    assert disjoint["formula"]["body"]["arg"]["op"] == "and"

    syn = tool.invoke({"predicates": {"Sofa": 1, "Couch": 1}})
    syn_cands = syn.facts_json["candidates"]
    assert any(
        c["kind"] == "synonym"
        and c["formula"]["body"]["op"] == "iff"
        and c["relation"] == "shared_primary_noun_synset"
        for c in syn_cands
    )

    ant = tool.invoke({"predicates": {"Supervised": 1, "Unsupervised": 1}})
    ant_cands = ant.facts_json["candidates"]
    assert any(
        c["kind"] == "disjoint" and c["relation"] == "antonym"
        for c in ant_cands
    )

    # Warm per-story latency must stay under the 5 ms budget.
    elapsed = []
    for _ in range(10):
        t0 = time.perf_counter()
        tool.invoke({"predicates": {"Cat": 1, "Mammal": 1, "Dog": 1}})
        elapsed.append((time.perf_counter() - t0) * 1000.0)
    assert sum(elapsed) / len(elapsed) < 5.0
    assert max(elapsed) < 5.0


def test_wordnet_consistency_filter_rollback_disjoint_and_cap():
    vocab = {
        "predicates": [
            {"name": "Cat", "arity": 1},
            {"name": "Mammal", "arity": 1},
            {"name": "Dog", "arity": 1},
        ],
        "constants": ["a"],
    }
    not_both = {
        "op": "forall",
        "var": "x",
        "body": {
            "op": "not",
            "arg": {
                "op": "and",
                "left": _atom1("Cat", "x"),
                "right": _atom1("Mammal", "x"),
            },
        },
    }
    tool = WordNetKnowledgeTool()
    candidates = tool.invoke(
        {"predicates": {"Cat": 1, "Mammal": 1}}
    ).facts_json["candidates"]
    res = BridgeConsistencyFilter(max_bridges_per_story=8).filter(
        story_id="rollback",
        premises=[not_both, _atom1("Cat", "a")],
        vocab=vocab,
        candidates=candidates,
    )
    assert res["accepted_count"] == 0
    assert res["rejected_count"] == 1
    assert res["rollback_events"] >= 1
    assert res["rejected"][0]["reason"] == "inconsistent_premises"

    # A consistent disjointness bridge changes Z3 from Uncertain to False.
    disjoint_candidates = [
        c
        for c in tool.invoke(
            {"predicates": {"Cat": 1, "Dog": 1}}
        ).facts_json["candidates"]
        if c["kind"] == "disjoint"
    ]
    premises = [_atom1("Cat", "a")]
    before = solve_fol(premises, _atom1("Dog", "a"), vocab)
    assert before["status"] == STATUS_CONSISTENT
    assert before["label"] == "Uncertain"
    accepted = BridgeConsistencyFilter(max_bridges_per_story=8).filter(
        story_id="disjoint",
        premises=premises,
        vocab=vocab,
        candidates=disjoint_candidates,
    )
    assert accepted["accepted_count"] == 1
    after = solve_fol(
        premises + [accepted["accepted"][0]["formula"]],
        _atom1("Dog", "a"),
        vocab,
    )
    assert after["label"] == "False"

    # Hard per-story bridge cap is enforced (<= 8 hard, configurable lower).
    cap_vocab = {
        "predicates": [
            {"name": f"P{i}", "arity": 1} for i in range(1, 7)
        ],
        "constants": ["a"],
    }
    cap_candidates = []
    for i in range(1, 7):
        for j in range(i + 1, 7):
            a, b = f"P{i}", f"P{j}"
            cap_candidates.append(
                {
                    "kind": "disjoint",
                    "a": a,
                    "b": b,
                    "signature": f"disjoint:{a}->{b}",
                    "formula": {
                        "op": "forall",
                        "var": "x",
                        "body": {
                            "op": "not",
                            "arg": {
                                "op": "and",
                                "left": _atom1(a, "x"),
                                "right": _atom1(b, "x"),
                            },
                        },
                    },
                }
            )
    capped = BridgeConsistencyFilter(max_bridges_per_story=2).filter(
        story_id="cap", premises=[], vocab=cap_vocab, candidates=cap_candidates
    )
    assert capped["accepted_count"] <= 2
    assert capped["capped_count"] >= 1


def test_collect_unary_predicates_skips_arity_conflicts():
    asts = [
        {"op": "forall", "var": "x", "body": _atom1("Cat", "x")},
        {"op": "forall", "var": "x", "body": _atom1("Mammal", "x")},
        {"op": "forall", "var": "x", "body": {
            "op": "forall", "var": "y", "body": {
                "op": "atom2", "pred": "Likes", "a": "x", "b": "y", "neg": False
            }
        }},
        {"op": "atom2", "pred": "Cat", "a": "a", "b": "b", "neg": False},
    ]
    assert collect_unary_predicates_from_asts(asts) == {"Mammal": 1}


# ---------------------------------------------------------------------------
# Dory2 coda LoRA + cache/GDP fork + loop switching
# ---------------------------------------------------------------------------


def test_dory2_inspection_maps_14_24_14_contract():
    cfg = _tiny_dory2_config()
    info = inspect_dory2_config(cfg)
    assert info["layout"]["roles"]["prelude"]["count"] == 2
    assert info["layout"]["roles"]["core"]["count"] == 2
    assert info["layout"]["roles"]["coda"]["count"] == 2
    assert info["module_paths"]["prelude"]["range"] == [0, 2]
    assert info["module_paths"]["core"]["range"] == [2, 4]
    assert info["module_paths"]["coda"]["range"] == [4, 6]
    assert info["cache_structure"]["nemo_automodel_reference"]["last_loop_mode"]
    assert info["cache_slots"]["coda_attention_slots"] == [5]
    assert info["cache_slots"]["coda_gdp_slots"] == [4]


def test_tiny_dory2_coda_lora_scope_and_idle_zero_drift():
    model = _tiny_model(seed=0)
    reference = copy.deepcopy(model)
    x = torch.randint(0, 64, (2, 5))
    adapter = Dory2ForkAdapter(
        model,
        mount_coda_lora=True,
        lora_r=2,
        lora_alpha=4,
        k_idle=2,
        k_active=4,
    )
    scope = adapter.lora_scope_report()
    assert scope["scope_ok"] is True
    assert scope["lora_attached"] is True
    assert scope["merged"] is False
    assert scope["prelude_lora_modules"] == []
    assert scope["core_lora_modules"] == []
    assert scope["prelude_trainable_params"] == 0
    assert scope["core_trainable_params"] == 0
    assert scope["coda_trainable_params"] > 0
    assert scope["base_params_frozen"] is True
    assert scope["prelude_core_frozen_verified"] is True
    assert scope["coda_layers"] == [4, 5]
    assert scope["coda_projection_module_count"] > 0

    # Make the active coda LoRA contribution definitely non-zero.
    with torch.no_grad():
        for name, param in adapter.model.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.5)
    reference_logits = reference(
        input_ids=x, use_cache=False, num_loops=2, logits_to_keep=0
    ).logits
    adapter.set_mode("ACTIVE")
    active_logits = adapter(
        input_ids=x, use_cache=False, fresh_cache=True
    ).logits
    assert (active_logits - reference_logits).abs().max().item() > 0.0

    idle = adapter.idle_bypass_check(x, reference, k=2)
    assert idle["max_logits_abs_diff"] == 0.0
    assert idle["exact_zero"] is True
    assert idle["drift_pct"] == 0.0
    assert idle["mode"] == "IDLE"
    assert idle["lora_attached"] is True
    assert idle["lora_scope_ok"] is True


def test_coda_only_training_no_grad_prelude_core_and_detached_coda_input():
    """EXP-007: prelude + core x k run under no_grad; coda input is detached."""
    model = _tiny_model(seed=2)
    adapter = Dory2ForkAdapter(
        model,
        mount_coda_lora=True,
        lora_r=2,
        lora_alpha=4,
        k_idle=4,
        k_active=4,
    )
    with torch.no_grad():
        for name, param in adapter.model.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.25)
    iso = adapter.enable_coda_only_training(True)
    assert iso["enabled"] is True
    assert iso["prelude_core_no_grad"] is True
    assert iso["coda_input_detach"] is True
    assert iso["inner_flag_verified"] is True
    assert iso["prelude_layer_count"] == 2
    assert iso["core_layer_count"] == 2
    assert iso["coda_layer_count"] == 2

    inner = adapter.vanilla_model.model
    prelude_core_ids = list(adapter.layout.prelude_range) + list(adapter.layout.core_range)
    grads_enabled_in_prelude_core = []
    core_output_grad_fns = []
    coda_input_meta = []
    handles = []
    for idx in prelude_core_ids:
        layer = inner.layers[idx]

        def _pre_hook(_mod, _args, _idx=idx):
            grads_enabled_in_prelude_core.append((_idx, torch.is_grad_enabled()))

        def _post_hook(_mod, _args, output, _idx=idx):
            if _idx in adapter.layout.core_range:
                core_output_grad_fns.append(output.grad_fn is None)

        handles.append(layer.register_forward_pre_hook(_pre_hook))
        handles.append(layer.register_forward_hook(_post_hook))

    first_coda_idx = min(adapter.layout.coda_range)
    first_coda = inner.layers[first_coda_idx]

    def _coda_pre_hook(_mod, args):
        x = args[0]
        coda_input_meta.append(
            {
                "grad_fn_is_none": x.grad_fn is None,
                "is_leaf": bool(x.is_leaf),
                "requires_grad": bool(x.requires_grad),
            }
        )

    handles.append(first_coda.register_forward_pre_hook(_coda_pre_hook))
    adapter.set_mode("ACTIVE")
    adapter.set_loops(2)
    adapter.reset_cache()
    x = torch.randint(0, 64, (2, 5))
    out = adapter(
        input_ids=x,
        use_cache=False,
        fresh_cache=True,
        num_loops=2,
        logits_to_keep=0,
    )
    assert inner._last_coda_input_grad_fn_is_none is True
    assert inner._last_coda_input_requires_grad is True
    loss = out.logits.float().pow(2).mean()
    loss.backward()
    for handle in handles:
        handle.remove()

    assert grads_enabled_in_prelude_core
    assert all(flag is False for _idx, flag in grads_enabled_in_prelude_core)
    assert core_output_grad_fns and all(core_output_grad_fns)
    assert coda_input_meta
    assert all(
        m["grad_fn_is_none"] and m["is_leaf"] and m["requires_grad"]
        for m in coda_input_meta
    )
    # Frozen prelude/core base parameters got no gradients and no autograd graph.
    for idx in prelude_core_ids:
        for p in inner.layers[idx].parameters():
            assert p.grad is None
    coda_lora_grads = [
        p.grad
        for name, p in adapter.model.named_parameters()
        if "lora_" in name and p.requires_grad
    ]
    assert coda_lora_grads
    assert any(
        g is not None and bool(torch.isfinite(g).all()) and float(g.abs().max()) > 0.0
        for g in coda_lora_grads
    )


def test_tiny_dory2_loop_switcher_and_cache_isolation():
    model = _tiny_model(seed=1)
    adapter = Dory2ForkAdapter(
        model,
        mount_coda_lora=True,
        lora_r=2,
        lora_alpha=4,
        k_idle=2,
        k_active=4,
    )
    with torch.no_grad():
        for name, param in adapter.model.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.3)
    x = torch.randint(0, 64, (2, 5))
    adapter.set_mode("ACTIVE")
    logits_by_k = {}
    for k in (1, 4, 2):
        adapter.set_loops(k, mode="active")
        out = adapter(input_ids=x, use_cache=False, fresh_cache=True)
        assert tuple(out.logits.shape) == (2, 5, 64)
        assert bool(torch.isfinite(out.logits).all())
        logits_by_k[k] = out.logits
    assert (logits_by_k[1] - logits_by_k[4]).abs().max().item() > 0.0
    assert (logits_by_k[4] - logits_by_k[2]).abs().max().item() > 0.0
    assert (logits_by_k[2] - logits_by_k[1]).abs().max().item() > 0.0
    # Same k + fresh cache is deterministic (no cross-switch cache corruption).
    adapter.set_loops(4, mode="active")
    repeat = adapter(input_ids=x, use_cache=False, fresh_cache=True).logits
    assert torch.equal(repeat, logits_by_k[4])

    # Prefill + incremental decode cache shapes for k=2.
    adapter.set_loops(2, mode="active")
    prefill = adapter(input_ids=x, use_cache=True, fresh_cache=True)
    cache = adapter.get_cache("ACTIVE", 2)
    assert cache is prefill.past_key_values
    desc = describe_dory2_cache(cache)
    assert desc["num_loops"] == 2
    assert desc["tokens"] == 5
    assert desc["attn_k"] and desc["attn_v"]
    assert desc["conv_states"] and desc["recurrent_states"]
    assert all(len(shape) == 4 for shape in desc["recurrent_states"].values())

    forked = adapter.fork_cache("ACTIVE", "IDLE", k=2)
    assert forked is not None
    assert not caches_share_storage(cache, forked)
    assert forked.tokens == 5
    next_ids = torch.randint(0, 64, (2, 1))
    mask = torch.ones(2, 6, dtype=torch.long)
    pos = torch.tensor([[5], [5]])
    decoded = adapter(
        input_ids=next_ids,
        attention_mask=mask,
        position_ids=pos,
        past_key_values=cache,
        use_cache=True,
    )
    assert tuple(decoded.logits.shape) == (2, 1, 64)
    assert cache.tokens == 6
    assert forked.tokens == 5  # IDLE fork was cleanly cloned
    assert not caches_share_storage(cache, forked)

    # Reusing a cache built for another loop count raises rather than corrupting.
    adapter.set_loops(4, mode="active")
    with pytest.raises(ValueError):
        adapter(
            input_ids=next_ids,
            attention_mask=mask,
            position_ids=pos,
            past_key_values=cache,
            use_cache=True,
        )


def test_padded_bs2_forward_matches_bs1_and_label_mask_ignores_pads():
    """EXP-007: padded bs=2 (right & left) matches bs=1 logits/loss on valid tokens."""
    import torch.nn.functional as F

    torch.manual_seed(3)
    model = _tiny_model(seed=3)
    model.eval()
    x = torch.randint(0, 64, (1, 7))
    y = torch.randint(0, 64, (1, 4))
    with torch.no_grad():
        logits_x = model(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            use_cache=False,
            num_loops=2,
            logits_to_keep=0,
        ).logits
        logits_y = model(
            input_ids=y,
            attention_mask=torch.ones_like(y),
            use_cache=False,
            num_loops=2,
            logits_to_keep=0,
        ).logits
    # Right padding (training collate layout).
    inp_r = torch.full((2, 7), 2, dtype=torch.long)
    att_r = torch.zeros((2, 7), dtype=torch.long)
    inp_r[0, :7] = x[0]
    inp_r[1, :4] = y[0]
    att_r[0, :7] = 1
    att_r[1, :4] = 1
    with torch.no_grad():
        out_r = model(
            input_ids=inp_r,
            attention_mask=att_r,
            use_cache=False,
            num_loops=2,
            logits_to_keep=0,
        ).logits
    assert torch.allclose(out_r[0, :7], logits_x[0], atol=2e-5, rtol=1e-4)
    assert torch.allclose(out_r[1, :4], logits_y[0], atol=2e-5, rtol=1e-4)
    # Left padding (generation collate layout).
    inp_l = torch.full((2, 7), 2, dtype=torch.long)
    att_l = torch.zeros((2, 7), dtype=torch.long)
    inp_l[0, :7] = x[0]
    inp_l[1, 3:] = y[0]
    att_l[0, :7] = 1
    att_l[1, 3:] = 1
    with torch.no_grad():
        out_l = model(
            input_ids=inp_l,
            attention_mask=att_l,
            use_cache=False,
            num_loops=2,
            logits_to_keep=0,
        ).logits
    assert torch.allclose(out_l[0, :7], logits_x[0], atol=2e-5, rtol=1e-4)
    assert torch.allclose(out_l[1, 3:], logits_y[0], atol=2e-5, rtol=1e-4)

    # Label masking: pads use -100 and must not change token-mean loss.
    lab_x = torch.tensor([[-100, -100] + [int(t) for t in x[0, 2:]]], dtype=torch.long)
    lab_y = torch.tensor([[-100] + [int(t) for t in y[0, 1:]]], dtype=torch.long)
    labels = torch.full((2, 7), -100, dtype=torch.long)
    labels[0, :7] = lab_x[0]
    labels[1, :4] = lab_y[0]
    loss_padded = F.cross_entropy(
        out_r[:, :-1, :].reshape(-1, 64),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="mean",
    )
    loss_x_sum = F.cross_entropy(
        logits_x[:, :-1, :].reshape(-1, 64),
        lab_x[:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    loss_y_sum = F.cross_entropy(
        logits_y[:, :-1, :].reshape(-1, 64),
        lab_y[:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    n_valid = int(((labels[:, 1:] != -100)).sum().item())
    expected = (loss_x_sum + loss_y_sum) / float(n_valid)
    assert abs(float(loss_padded.item()) - float(expected.item())) < 1e-5


def test_cached_h_core_gradients_match_live_with_float16_roundtrip():
    """EXP-007: cached coda-only gradients match live no_grad prelude/core."""
    import torch.nn.functional as F

    torch.manual_seed(5)
    model = _tiny_model(seed=5)
    adapter = Dory2ForkAdapter(
        model,
        mount_coda_lora=True,
        lora_r=2,
        lora_alpha=4,
        k_idle=4,
        k_active=4,
    )
    with torch.no_grad():
        for name, param in adapter.model.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.2)
    adapter.enable_coda_only_training(True)
    adapter.set_mode("ACTIVE")
    adapter.set_loops(2)
    inp = torch.randint(0, 64, (2, 7))
    mask = torch.ones_like(inp)
    mask[1, 5:] = 0
    labels = inp.clone()
    labels[mask == 0] = -100

    adapter.reset_cache()
    out_live = adapter(
        input_ids=inp,
        attention_mask=mask,
        use_cache=False,
        fresh_cache=True,
        num_loops=2,
        logits_to_keep=0,
    )
    loss_live = F.cross_entropy(
        out_live.logits.float()[:, :-1, :].reshape(-1, 64),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    loss_live.backward()
    grads_live = {
        n: p.grad.detach().clone()
        for n, p in adapter.model.named_parameters()
        if p.requires_grad and p.grad is not None
    }
    adapter.model.zero_grad(set_to_none=True)

    # Extract frozen h_core and simulate the disk cache float16 roundtrip.
    with torch.no_grad():
        extracted = adapter.vanilla_model.extract_h_core(inp, mask, num_loops=2)
    lens = extracted["lengths"]
    assert lens == [7, 5]
    flat = extracted["h_core_flat"]
    rows = []
    cursor = 0
    for L in lens:
        row = flat[cursor : cursor + L]
        rows.append(row.to(torch.float16).to(torch.float32))
        cursor += L
    padded = torch.zeros(2, 7, flat.shape[-1])
    padded[0, :7] = rows[0]
    padded[1, :5] = rows[1]
    out_cached = adapter.vanilla_model.forward_from_h_core(
        padded, mask, num_loops=2, logits_to_keep=0
    )
    loss_cached = F.cross_entropy(
        out_cached.logits.float()[:, :-1, :].reshape(-1, 64),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    loss_cached.backward()
    grads_cached = {
        n: p.grad.detach().clone()
        for n, p in adapter.model.named_parameters()
        if p.requires_grad and p.grad is not None
    }
    assert set(grads_live) == set(grads_cached)
    assert abs(float(loss_live.item()) - float(loss_cached.item())) < 2e-2
    max_grad_diff = max(
        float((grads_live[n] - grads_cached[n]).abs().max().item())
        for n in grads_live
    )
    max_grad_ref = max(float(grads_live[n].abs().max().item()) for n in grads_live)
    assert max_grad_diff <= max(5e-2, 5e-2 * max_grad_ref)
    inner = adapter.vanilla_model.model
    assert inner._last_coda_from_cached_h_core is True
    assert inner._last_coda_input_grad_fn_is_none is True
    # Frozen prelude/core parameters remain gradient-free.
    for idx in list(adapter.layout.prelude_range) + list(adapter.layout.core_range):
        for p in inner.layers[idx].parameters():
            assert p.grad is None


def test_microbatch_config_length_grouping_and_exact_window_weighting():
    """EXP-007: --microbatch-size preserves effective batch + exact token weight."""
    from types import SimpleNamespace
    from scripts import kaggle_dory2_folio as runner

    args = SimpleNamespace(microbatch_size=1, batch_size=1, grad_accum=4)
    cfg1 = runner._effective_batch_config(args, dry_run=False)
    assert cfg1["microbatch_size"] == 1
    assert cfg1["grad_accum"] == 4
    assert cfg1["effective_batch_rows"] == 4
    args.microbatch_size = 2
    cfg2 = runner._effective_batch_config(args, dry_run=False)
    assert cfg2["microbatch_size"] == 2
    assert cfg2["grad_accum"] == 2
    assert cfg2["effective_batch_rows"] == 4
    args.microbatch_size = 4
    cfg4 = runner._effective_batch_config(args, dry_run=False)
    assert cfg4["microbatch_size"] == 4
    assert cfg4["grad_accum"] == 1
    assert cfg4["effective_batch_rows"] == 4
    args.microbatch_size = 3
    with pytest.raises(ValueError):
        runner._effective_batch_config(args, dry_run=False)
    args.microbatch_size = 8
    with pytest.raises(ValueError):
        runner._effective_batch_config(args, dry_run=False)

    lengths = [7, 4, 9, 5, 6, 8, 3, 10]
    plan = runner._epoch_length_plan(lengths, 2, seed=123, epoch=0)
    flat = [i for group in plan for i in group]
    assert sorted(flat) == list(range(len(lengths)))
    assert all(1 <= len(group) <= 2 for group in plan)
    # Consecutive length-sorted rows are bucketed together (small spread).
    spreads = [max(lengths[i] for i in g) - min(lengths[i] for i in g) for g in plan]
    assert max(spreads) <= 2
    # Deterministic for the same seed+epoch.
    assert plan == runner._epoch_length_plan(lengths, 2, seed=123, epoch=0)

    rows = []
    for L in lengths:
        rows.append(
            {
                "prompt_ids": list(range(1, 4)),
                "target_ids": list(range(10, 10 + L - 3)),
            }
        )
    queue = runner._build_microbatch_queue(
        rows,
        role="formalizer_a",
        max_seq_len=64,
        microbatch_size=2,
        seed=123,
        epochs=1,
        start_epoch=0,
        start_cursor=0,
    )
    assert sum(len(item["indices"]) for item in queue) == len(rows)
    # Window weight over next 2 micro-batches equals exact sum of target tokens.
    first_two = queue[:2]
    expected_tokens = sum(
        len(rows[i]["target_ids"]) for item in first_two for i in item["indices"]
    )
    got_weight = runner._window_weight(
        rows, queue, 0, 2, role="formalizer_a", max_seq_len=64
    )
    assert got_weight == expected_tokens
    # Resume queue from mid-epoch cursor skips completed rows exactly.
    cursor = sum(len(item["indices"]) for item in queue[:2])
    resumed = runner._build_microbatch_queue(
        rows,
        role="formalizer_a",
        max_seq_len=64,
        microbatch_size=2,
        seed=123,
        epochs=1,
        start_epoch=0,
        start_cursor=cursor,
    )
    assert sum(len(item["indices"]) for item in resumed) == len(rows) - cursor


def _dry_run_runner_ctx(tmp_path, extra_args):
    from scripts import kaggle_dory2_folio as runner

    args = runner.build_arg_parser().parse_args(
        [
            "--dry-run",
            "--stage",
            "train",
            "--work-dir",
            str(tmp_path / "exp007_dory2"),
            *list(extra_args),
        ]
    )
    ctx = runner._setup_context(args)
    ctx["train_device"] = "cpu"
    ctx["dtype"] = torch.float32
    ctx["dtype_name"] = "float32"
    ctx["kernel"] = "torch"
    return runner, args, ctx


def _verifier_train_kwargs(runner, args, ctx, *, limit=2):
    role_spec = {s[0]: s for s in runner._role_specs(args)}["inverse_verifier"]
    _, data_key, rank, alpha, dropout, seed, epochs, lr = role_spec
    return {
        "rank": rank,
        "alpha": alpha,
        "dropout": dropout,
        "seed": seed,
        "epochs": epochs,
        "lr": lr,
        "data_path": Path(ctx["mock_data"]["paths"][data_key]),
        "limit": limit,
    }


def test_verifier_batch_override_and_length_mixing():
    from scripts import kaggle_dory2_folio as runner

    args = SimpleNamespace(
        microbatch_size=2, batch_size=1, grad_accum=4, verifier_grad_accum=4
    )
    cfg_v = runner._effective_batch_config(args, dry_run=False, role="inverse_verifier")
    assert cfg_v["microbatch_size"] == 2
    assert cfg_v["grad_accum"] == 4
    assert cfg_v["effective_batch_rows"] == 8
    assert cfg_v.get("verifier_grad_accum_override") is True
    cfg_f = runner._effective_batch_config(args, dry_run=False, role="formalizer_b")
    assert cfg_f["microbatch_size"] == 2
    assert cfg_f["grad_accum"] == 2
    assert cfg_f["effective_batch_rows"] == 4

    # Synthetic label-blocked, length-grouped rows: stable tie-break pairs same
    # labels; shuffling within exact lengths restores near-random label mixing.
    lengths = [100] * 40 + [140] * 40
    labels = ["YES"] * 20 + ["NO"] * 20 + ["YES"] * 20 + ["NO"] * 20
    unmixed = runner._epoch_length_plan(
        lengths, 2, seed=7, epoch=0, mix_within_lengths=False
    )
    mixed = runner._epoch_length_plan(
        lengths, 2, seed=7, epoch=0, mix_within_lengths=True
    )
    pure_unmixed = sum(1 for g in unmixed if len({labels[i] for i in g}) == 1)
    pure_mixed = sum(1 for g in mixed if len({labels[i] for i in g}) == 1)
    assert pure_unmixed == len(unmixed)
    assert pure_mixed < int(0.75 * len(mixed))
    assert max(
        max(lengths[i] for i in g) - min(lengths[i] for i in g) for g in mixed
    ) == 0

    lr_base = 1e-4
    total_steps = 100
    lr0 = runner._verifier_lr_at_step(0, total_steps, lr_base)
    lr_mid_warmup = runner._verifier_lr_at_step(2, total_steps, lr_base)
    lr_peak = runner._verifier_lr_at_step(4, total_steps, lr_base)
    lr_late = runner._verifier_lr_at_step(99, total_steps, lr_base)
    assert 0.0 < lr0 < lr_mid_warmup < lr_peak
    assert math.isclose(lr_peak, lr_base, rel_tol=1e-9)
    assert lr_late < lr_peak * 0.2


def test_amp_guard_rejects_subnormal_scale_and_nonfinite_grads():
    from scripts import kaggle_dory2_folio as runner

    class _FakeScaler:
        def __init__(self, scale):
            self.scale = float(scale)
            self.step_calls = 0
            self.unscale_calls = 0
            self.update_calls = []

        def is_enabled(self):
            return True

        def get_scale(self):
            return self.scale

        def unscale_(self, optimizer):
            self.unscale_calls += 1
            inv = 1.0 / self.scale
            for group in optimizer.param_groups:
                for p in group["params"]:
                    if p.grad is not None:
                        p.grad.mul_(inv)

        def step(self, optimizer):
            self.step_calls += 1
            optimizer.step()

        def update(self, new_scale=None):
            self.update_calls.append(new_scale)
            if new_scale is not None:
                self.scale = float(new_scale)

    assert runner._grad_scale_is_safe(2.0 ** -128, 1.0) is False
    assert runner._grad_scale_is_safe(1.0, 1.0) is True
    assert runner._grad_scale_is_safe(128.0, 1.0) is True

    # 2**-128 makes GradScaler inv_scale inf in float32; never step/unscale.
    p1 = torch.nn.Parameter(torch.ones(2, dtype=torch.float32))
    opt1 = torch.optim.AdamW([p1], lr=0.1)
    p1.grad = torch.zeros_like(p1)
    sc1 = _FakeScaler(2.0 ** -128)
    info1 = runner._apply_optimizer_step_guarded(opt1, [p1], sc1, min_scale=1.0)
    assert info1["applied"] is False
    assert info1["reason"] == "invalid_grad_scale"
    assert info1["scale_ok"] is False
    assert sc1.step_calls == 0
    assert sc1.unscale_calls == 0
    assert torch.equal(p1.detach(), torch.ones_like(p1))
    assert not opt1.state
    assert bool(torch.isfinite(p1).all())
    assert sc1.update_calls and sc1.update_calls[-1] >= 1.0

    # Non-finite grads at a safe scale must never trigger optimizer.step().
    p2 = torch.nn.Parameter(torch.ones(2, dtype=torch.float32))
    opt2 = torch.optim.AdamW([p2], lr=0.1)
    p2.grad = torch.tensor([float("nan"), 1.0])
    sc2 = _FakeScaler(8.0)
    info2 = runner._apply_optimizer_step_guarded(opt2, [p2], sc2, min_scale=1.0)
    assert info2["applied"] is False
    assert info2["reason"] == "nonfinite_grads"
    assert sc2.unscale_calls == 1
    assert sc2.step_calls == 0
    assert torch.equal(p2.detach(), torch.ones_like(p2))
    assert not opt2.state
    assert p2.grad is None
    assert bool(torch.isfinite(p2).all())
    assert math.isclose(sc2.scale, 4.0)


def test_train_role_releases_inner_model_memory_and_breaks_cycle(tmp_path, monkeypatch):
    from scripts import kaggle_dory2_folio as runner

    runner_mod, args, ctx = _dry_run_runner_ctx(
        tmp_path,
        ["--microbatch-size", "1", "--checkpoint-every", "1", "--max-steps-per-role", "1"],
    )
    refs = []
    orig_build = runner_mod.build_tiny_model

    def _wrapped_build(*a, **kw):
        model = orig_build(*a, **kw)
        refs.append(weakref.ref(model.model))
        return model

    monkeypatch.setattr(runner_mod, "build_tiny_model", _wrapped_build)
    kwargs_ = _verifier_train_kwargs(runner_mod, args, ctx, limit=2)
    man = runner_mod._train_role("inverse_verifier", args, ctx, **kwargs_)
    assert man["step"] == 1
    gc.collect()
    assert refs and all(ref() is None for ref in refs)
    assert "memory cleanup" in (
        ctx["artifacts_dir"] / "exp007_dory2_train_inverse_verifier.log"
    ).read_text(encoding="utf-8")


def test_nonfinite_forward_loss_skips_backward_and_records_diagnostics(tmp_path, monkeypatch):
    from scripts import kaggle_dory2_folio as runner
    from safetensors.torch import load_file

    runner_mod, args, ctx = _dry_run_runner_ctx(
        tmp_path,
        ["--microbatch-size", "1", "--checkpoint-every", "1", "--max-steps-per-role", "2"],
    )
    ctx["debug_force_nonfinite_loss_steps"] = [1]
    kwargs_ = _verifier_train_kwargs(runner_mod, args, ctx, limit=2)
    man = runner_mod._train_role("inverse_verifier", args, ctx, **kwargs_)
    assert man["step"] == 2
    assert man["amp_skipped_steps"] == 1
    assert man["non_skipped_steps"] == 1
    assert man["adamw_step"] == 1
    assert man["loss_mean"] is not None and math.isfinite(float(man["loss_mean"]))
    events = json.loads(
        (
            ctx["artifacts_dir"]
            / "exp007_dory2_nonfinite_loss_inverse_verifier.json"
        ).read_text(encoding="utf-8")
    )["events"]
    assert len(events) == 1
    event = events[0]
    assert event["step"] == 1
    for key in (
        "row_ids",
        "seq_lens",
        "logits_min",
        "logits_max",
        "logits_absmax",
        "labels",
    ):
        assert key in event
    assert event["row_ids"] and event["seq_lens"]
    assert event["loss"] == "nan" and event["loss_sum"] == "nan"
    log_text = (
        ctx["artifacts_dir"] / "exp007_dory2_train_inverse_verifier.log"
    ).read_text(encoding="utf-8")
    assert "non-finite forward loss diagnostics" in log_text
    assert "train[inverse_verifier]: skip " in log_text
    state = json.loads(
        (ctx["checkpoints_dir"] / "inverse_verifier_train_state.json").read_text(
            encoding="utf-8"
        )
    )
    assert state["amp_skipped_steps"] == 1
    assert len(state["losses"]) == 1 and math.isfinite(float(state["losses"][0]))
    adapter_sd = load_file(
        str(ctx["work_dir"] / "adapters" / "inverse_verifier" / "adapter_model.safetensors")
    )
    assert all(bool(torch.isfinite(v).all()) for v in adapter_sd.values())
    opt_state = torch.load(
        str(ctx["checkpoints_dir"] / "inverse_verifier_optimizer.pt"),
        map_location="cpu",
        weights_only=False,
    )["optimizer"]["state"]
    for state_entry in opt_state.values():
        for val in state_entry.values():
            if torch.is_tensor(val) and val.is_floating_point():
                assert bool(torch.isfinite(val).all())


def test_consecutive_amp_skips_abort_preserves_last_finite_checkpoint(tmp_path, monkeypatch):
    from scripts import kaggle_dory2_folio as runner
    from safetensors.torch import load_file

    runner_mod, args, ctx = _dry_run_runner_ctx(
        tmp_path,
        ["--microbatch-size", "1", "--checkpoint-every", "1", "--max-steps-per-role", "32"],
    )
    ctx["debug_force_nonfinite_loss_steps"] = list(range(2, 17))
    rows = runner._verifier_rows_for(Path(ctx["mock_data"]["paths"]["verifier_train"]))
    repeated = [rows[i % len(rows)] for i in range(32)]
    monkeypatch.setattr(runner_mod, "_verifier_rows_for", lambda path, limit=None: repeated)
    monkeypatch.setattr(runner_mod, "DRY_RUN_STEPS_DEFAULT", 32)
    kwargs_ = _verifier_train_kwargs(runner_mod, args, ctx, limit=None)
    with pytest.raises(runner.AmpFailFast):
        runner_mod._train_role("inverse_verifier", args, ctx, **kwargs_)
    diag = json.loads(
        (ctx["artifacts_dir"] / "failure_diagnostics.json").read_text(encoding="utf-8")
    )
    assert diag["reason"] == "consecutive_amp_skips_exceeded"
    assert diag["consecutive_skips"] == 15
    assert diag["last_good"]["step"] == 1
    state = json.loads(
        (ctx["checkpoints_dir"] / "inverse_verifier_train_state.json").read_text(
            encoding="utf-8"
        )
    )
    assert state["step"] == 1
    assert state["last_good"]["step"] == 1
    man = json.loads(
        (ctx["work_dir"] / "adapters" / "inverse_verifier" / "training_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert man["step"] == 1
    adapter_sd = load_file(
        str(ctx["work_dir"] / "adapters" / "inverse_verifier" / "adapter_model.safetensors")
    )
    assert all(bool(torch.isfinite(v).all()) for v in adapter_sd.values())
    opt_state = torch.load(
        str(ctx["checkpoints_dir"] / "inverse_verifier_optimizer.pt"),
        map_location="cpu",
        weights_only=False,
    )["optimizer"]["state"]
    for state_entry in opt_state.values():
        for val in state_entry.values():
            if torch.is_tensor(val) and val.is_floating_point():
                assert bool(torch.isfinite(val).all())
    gc.collect()


def test_reuse_formalizer_a_staging_skips_completed_role(tmp_path):
    from scripts import kaggle_dory2_folio as runner

    src = tmp_path / "source_download"
    adapter_src = src / "adapters" / "formalizer_a"
    adapter_src.mkdir(parents=True)
    (adapter_src / "adapter_model.safetensors").write_bytes(b"formalizer-a-bytes")
    (adapter_src / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter_src / "training_manifest.json").write_text(
        json.dumps(
            {
                "schema": "onb.folio_exp007_dory2_adapter_manifest.v1",
                "role": "formalizer_a",
                "completed": True,
                "step": 405,
                "epochs": 1,
            }
        ),
        encoding="utf-8",
    )
    ckpt_src = src / "checkpoints"
    ckpt_src.mkdir(parents=True)
    (ckpt_src / "formalizer_a_train_state.json").write_text(
        json.dumps(
            {
                "schema": "onb.folio_exp007_dory2_train_state.v1",
                "role": "formalizer_a",
                "completed": True,
                "step": 405,
                "epoch": 1,
                "cursor": 0,
            }
        ),
        encoding="utf-8",
    )
    work = tmp_path / "work"
    (work / "artifacts").mkdir(parents=True)
    (work / "checkpoints").mkdir(parents=True)
    ctx = {
        "work_dir": work,
        "artifacts_dir": work / "artifacts",
        "checkpoints_dir": work / "checkpoints",
        "logger": runner.RunLogger(work / "artifacts" / "run.log"),
    }
    args = SimpleNamespace(reuse_formalizer_a_dir=str(src))
    info = runner._stage_reused_formalizer_a(args, ctx)
    assert info["used"] is True
    assert info["step"] == 405
    assert runner._role_is_completed(work, "formalizer_a") is True
    assert runner._needed_train_roles(work) == ["formalizer_b", "inverse_verifier"]
    assert (
        work / "adapters" / "formalizer_a" / "adapter_model.safetensors"
    ).read_bytes() == b"formalizer-a-bytes"
    staged_state = json.loads(
        (work / "checkpoints" / "formalizer_a_train_state.json").read_text(
            encoding="utf-8"
        )
    )
    assert staged_state["completed"] is True and staged_state["step"] == 405
    # Idempotent re-staging.
    info2 = runner._stage_reused_formalizer_a(args, ctx)
    assert info2["used"] is True and info2["step"] == 405


def test_tiny_dory2_chat_template_and_xgrammar_schema_valid_json():
    snapshots = sorted(
        glob.glob(
            str(
                Path.home()
                / ".cache"
                / "huggingface"
                / "hub"
                / "models--nvidia--NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
                / "snapshots"
                / "*"
            )
        )
    )
    if not snapshots:
        pytest.skip("Dory2 local tokenizer metadata cache is not present")
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast.from_pretrained(
        snapshots[0], local_files_only=True
    )
    contract = dory2_chat_template_contract(tokenizer)
    assert contract["has_chat_template"] is True
    assert contract["template_honors_enable_thinking"] is True
    assert contract["false_has_empty_closed_think_block"] is True
    assert contract["false_ends_with_open_think"] is False
    assert contract["false_equals_true"] is False
    assert "<think></think>" in contract["enable_thinking_false_rendered"]
    assert not contract["enable_thinking_false_rendered"].rstrip().endswith("<think>")

    vocab = {
        "predicates": [
            {"name": "A", "arity": 1},
            {"name": "R", "arity": 2},
        ],
        "constants": ["a", "b"],
    }
    schema = build_fol_ast_schema(
        vocab, max_depth=1, max_quantifier_depth=0
    )
    schema_text = order_preserving_schema_text(schema)
    assert schema_text.index('"op"') < schema_text.index('"pred"')
    compiled = compile_dory2_xgrammar(schema, tokenizer)
    assert compiled["ok"] is True

    model = _tiny_model(seed=2, vocab_size=len(tokenizer))
    adapter = Dory2ForkAdapter(
        model, mount_coda_lora=True, lora_r=2, lora_alpha=4, k_active=2
    )
    adapter.switch(mode="ACTIVE", k=2)
    results = decode_dory2_constrained_batch(
        adapter,
        tokenizer,
        ["Translate the sentence into a compact First-Order Logic JSON AST."],
        schema=schema,
        enable_thinking=False,
        max_new_tokens=80,
        batch_size=1,
        num_loops=2,
        device="cpu",
        max_seq_len=192,
    )
    assert len(results) == 1
    raw = results[0]["text"]
    obj = json.loads(raw)
    assert list(obj.keys())[0] == "op"
    assert validate_json_text(raw, schema) is True

def test_verifier_continuation_lr_schedule_and_audit_helpers():
    from scripts import kaggle_dory2_folio as runner

    base = 5e-5
    first = runner._verifier_continuation_lr_at_step(0, 200, base)
    mid = runner._verifier_continuation_lr_at_step(99, 200, base)
    last = runner._verifier_continuation_lr_at_step(199, 200, base)
    assert math.isclose(first, base, rel_tol=1e-12)
    assert mid < first
    assert math.isclose(last, 0.1 * base, rel_tol=1e-9)

    assert runner._roc_auc_binary([0.9, 0.8], [0.2, 0.1]) == 1.0
    assert runner._roc_auc_binary([0.5, 0.4], [0.4, 0.3]) == 0.875
    curve = runner._verifier_operating_curve(
        [0.9, 0.8, 0.2, 0.1], [0.6, 0.3, 0.05, 0.01]
    )
    assert [round(x["target_max_false_alarm"], 2) for x in curve] == [0.03, 0.05, 0.07, 0.10]
    assert all(0.0 <= x["hard_negative_rejection"] <= 1.0 for x in curve)

    pairs = [
        {
            "sentence": "No cats are dogs.",
            "vocab": {"predicates": [{"name": "Cat", "arity": 1}], "constants": []},
            "ast": {"op": "forall", "var": "x", "body": {"op": "not", "arg": {"op": "atom1", "pred": "Cat", "a": "x", "neg": False}}},
            "label": "YES",
            "story_id": 1,
        },
        {
            "sentence": "All cats are dogs.",
            "vocab": {"predicates": [{"name": "Cat", "arity": 1}], "constants": []},
            "ast": {"op": "atom1", "pred": "Cat", "a": "x", "neg": False},
            "label": "YES",
            "story_id": 2,
        },
        {
            "sentence": "No cats are dogs.",
            "vocab": {"predicates": [{"name": "Cat", "arity": 1}], "constants": []},
            "ast": {"op": "forall", "var": "x", "body": {"op": "atom1", "pred": "Cat", "a": "x", "neg": False}},
            "label": "NO",
            "story_id": 3,
        },
        {
            "sentence": "All cats are dogs.",
            "vocab": {"predicates": [{"name": "Cat", "arity": 1}], "constants": []},
            "ast": {"op": "exists", "var": "x", "body": {"op": "atom1", "pred": "Cat", "a": "x", "neg": False}},
            "label": "NO",
            "story_id": 4,
        },
    ]
    scores = [
        {"p_yes": 0.02, "entailment_log_odds": -3.9, "logit_yes": 2.0, "logit_no": 5.9},
        {"p_yes": 0.9, "entailment_log_odds": 2.2, "logit_yes": 4.0, "logit_no": 1.8},
        {"p_yes": 0.8, "entailment_log_odds": 1.4, "logit_yes": 3.0, "logit_no": 1.6},
        {"p_yes": 0.01, "entailment_log_odds": -4.6, "logit_yes": 1.0, "logit_no": 5.6},
    ]
    args = SimpleNamespace(data_dir=str(Path(runner.DEFAULT_DATA_DIR)), dry_run=True)
    rows_out, audit = runner._verifier_audit_payload(
        role="inverse_verifier",
        dev_pairs=pairs,
        scores=scores,
        prompts=["p1", "p2", "p3", "p4"],
        tau_flag=0.05,
        calibration={"tau_flag": 0.05},
        tokenizer=None,
        args=args,
        gate_tag="unit",
    )
    assert len(rows_out) == 4
    assert audit["false_alarm_count"] == 1
    assert audit["missed_hard_negative_count"] == 1
    assert audit["missed_hard_negative_top15"][0]["story_id"] == 3
    assert audit["false_alarms"][0]["story_id"] == 1
    assert math.isclose(audit["roc_auc"], 0.75, rel_tol=1e-9)
    assert len(audit["operating_curve"]) == 4
    assert audit["false_alarm_stats"]["n"] == 1
    assert audit["false_alarm_stats"]["quantifiers_mean"] >= 1.0

    base_role_args = SimpleNamespace(
        seed=20261225,
        epochs_formalizer_a=1,
        epochs_formalizer_b=1,
        epochs_verifier=1,
        lr_formalizer=3e-4,
        lr_verifier=1e-4,
    )
    spec_default = {x[0]: x for x in runner._role_specs(base_role_args)}["inverse_verifier"]
    assert spec_default[2] == 8 and spec_default[3] == 16.0
    base_role_args.verifier_rank = 16
    base_role_args.verifier_alpha = 32.0
    spec_r16 = {x[0]: x for x in runner._role_specs(base_role_args)}["inverse_verifier"]
    assert spec_r16[2] == 16 and spec_r16[3] == 32.0


def test_verifier_mutation_weighted_loss_helpers():
    from scripts import kaggle_dory2_folio as runner

    parsed = runner._parse_verifier_mutation_weights('{"swapped_args": 2.5, "and_to_or": 2.0}')
    assert parsed == {"swapped_args": 2.5, "and_to_or": 2.0}
    with pytest.raises(ValueError):
        runner._parse_verifier_mutation_weights('{"swapped_args": -1}')
    with pytest.raises(ValueError):
        runner._parse_verifier_mutation_weights('[1, 2]')
    parser_args = runner.build_arg_parser().parse_args(["--eval-allow-failed-gates"])
    assert parser_args.eval_allow_failed_gates is True

    # Weighted binary CE: reduce over two examples with positive weight 1 and
    # negative weight 2; compare to manual per-example CE weighting.
    logits = torch.tensor([[2.0, -1.0], [-2.0, 1.0]], dtype=torch.float32)
    labels = torch.tensor([0, 1], dtype=torch.long)
    loss_sum, n_weight, loss = runner._verifier_binary_loss(
        logits,
        labels,
        batch_idxs=[0, 1],
        row_loss_weights=[1.0, 2.0],
        use_weighted=True,
    )
    per = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    expected_sum = per[0] * 1.0 + per[1] * 2.0
    assert torch.allclose(loss_sum, expected_sum)
    assert math.isclose(n_weight, 3.0)
    assert torch.allclose(loss, expected_sum / 3.0)
    loss_sum_u, n_u, loss_u = runner._verifier_binary_loss(
        logits,
        labels,
        batch_idxs=[0, 1],
        row_loss_weights=[1.0, 1.0],
        use_weighted=False,
    )
    assert torch.allclose(loss_sum_u, per.sum())
    assert math.isclose(n_u, 2.0)
    assert torch.allclose(loss_u, per.sum() / 2.0)

    # Align weights with real prepared train pairs (7000 rows) and mutation map.
    import json as _json

    train_path = runner.DEFAULT_DATA_DIR / "exp006_dory2_verifier_train.jsonl"
    rows = [ _json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() ]
    args = SimpleNamespace(
        data_dir=str(runner.DEFAULT_DATA_DIR),
        verifier_mutation_weights_json='{"swapped_args": 2.5}',
        verifier_mutation_default_weight=1.0,
        verifier_positive_weight=1.0,
    )
    weights, info = runner._verifier_row_loss_weights(rows, args)
    assert len(weights) == len(rows) == 7000
    assert info["weighted"] is True and info["mutation_alignment"] is True
    assert info["n_positive"] == 3500 and info["n_negative"] == 3500
    assert info["mutation_counts"].get("swapped_args", 0) > 0
    assert info["negative_weight_sum"] > 3500.0
    # Positive rows stay at 1.0; swapped_args negatives get 2.5.
    assert all(w == 1.0 for r, w in zip(rows, weights) if str(r["label"]).upper() == "YES")
    assert any(w == 2.5 for r, w in zip(rows, weights) if str(r["label"]).upper() == "NO")
    # Empty map + unit defaults returns exactly the legacy unweighted path.
    args0 = SimpleNamespace(data_dir=str(runner.DEFAULT_DATA_DIR))
    w0, info0 = runner._verifier_row_loss_weights(rows[:2], args0)
    assert w0 == [1.0, 1.0] and info0["weighted"] is False


def test_continue_completed_verifier_epochs_dry_run(tmp_path):
    from scripts import kaggle_dory2_folio as runner

    runner_mod, args, ctx = _dry_run_runner_ctx(
        tmp_path,
        ["--microbatch-size", "1", "--checkpoint-every", "1"],
    )
    kwargs_ = _verifier_train_kwargs(runner_mod, args, ctx, limit=None)
    # First epoch completes at step 2 on the tiny dry-run slice.
    man1 = runner_mod._train_role("inverse_verifier", args, ctx, **kwargs_)
    assert man1["completed"] is True
    assert man1["step"] == 2
    st1 = json.loads(
        (ctx["checkpoints_dir"] / "inverse_verifier_train_state.json").read_text(
            encoding="utf-8"
        )
    )
    assert st1["epoch"] == 1 and st1["completed"] is True

    args.continue_verifier = True
    args.verifier_continue_lr = 5e-5
    args.verifier_continue_total_epochs = 3
    kwargs2 = _verifier_train_kwargs(runner_mod, args, ctx, limit=None)
    kwargs2["epochs"] = 3
    man2 = runner_mod._train_role("inverse_verifier", args, ctx, **kwargs2)
    assert man2["completed"] is True
    assert man2["resumed_from_checkpoint"] is True
    assert man2["step"] == 6
    assert man2["completed_epoch"] == 3
    assert man2["lr_schedule"] == "cosine_decay_continuation_no_warmup"
    assert math.isclose(float(man2["lr"]), 5e-5, rel_tol=1e-12)
    assert man2["lr_phase"]["start_step"] == 2
    assert man2["lr_phase"]["planned_total_epochs"] == 3
    assert man2["lr_phase"]["total_steps"] == 4
    assert 0.0 < float(man2["lr_last"]) <= 5e-5
    st2 = json.loads(
        (ctx["checkpoints_dir"] / "inverse_verifier_train_state.json").read_text(
            encoding="utf-8"
        )
    )
    assert st2["completed"] is True and st2["step"] == 6 and st2["epoch"] == 3
    assert st2["lr_phase"]["planned_total_epochs"] == 3
    log_text = (
        ctx["artifacts_dir"] / "exp007_dory2_train_inverse_verifier.log"
    ).read_text(encoding="utf-8")
    assert "continuation=true" in log_text
    gc.collect()


def test_kaggle_runner_dry_run_end_to_end_checkpoint_resume_and_idle_zero(tmp_path):
    """EXP-007: CPU-only dry-run of scripts/kaggle_dory2_folio.py ($0 GPU)."""
    script = REPO_ROOT / "scripts" / "kaggle_dory2_folio.py"
    work = tmp_path / "exp007_dory2"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT / "src"), str(REPO_ROOT), env.get("PYTHONPATH", "")]
    )
    base_cmd = [sys.executable, str(script), "--dry-run", "--work-dir", str(work)]

    def _run(extra, timeout=180):
        res = subprocess.run(
            base_cmd + list(extra),
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        assert res.returncode == 0, (
            f"dry-run failed args={extra}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
        return res

    # Stage 0 — tiny dummy Dory2 smoke (backward, XGrammar, exact 0.0 IDLE).
    _run(["--stage", "smoke", "--force"])
    smoke = json.loads(
        (work / "artifacts" / "exp007_dory2_smoke.json").read_text(encoding="utf-8")
    )
    assert smoke["passed"] is True
    assert smoke["dry_run"] is True
    assert smoke["modal_spend_usd"] == 0.0
    assert smoke["idle_bypass"]["max_logits_abs_diff"] == 0.0
    assert smoke["idle_bypass"]["exact_zero"] is True
    assert smoke["xgrammar_decode"]["schema_valid"] is True
    assert smoke["xgrammar_decode"]["first_key"] == "op"
    assert smoke["lora_scope"]["prelude_trainable_params"] == 0
    assert smoke["lora_scope"]["core_trainable_params"] == 0
    assert smoke["lora_scope"]["coda_trainable_params"] > 0
    assert smoke["backward_step"]["ok"] is True
    assert smoke["backward_step"]["fits_16gb"] is True
    assert smoke["gradient_checkpointing"]["enabled"] is True
    assert smoke["gradient_checkpointing"]["coda_only"] is True
    assert smoke["coda_autograd_isolation"]["enabled"] is True
    assert smoke["coda_autograd_isolation"]["prelude_core_no_grad"] is True
    assert smoke["coda_graph_evidence"]["coda_input_grad_fn_is_none"] is True
    assert smoke["coda_graph_evidence"]["coda_input_requires_grad"] is True
    assert smoke["coda_layer_composition"]["coda_total_layers"] == 2
    assert smoke["coda_layer_composition"]["active_dtype"] == "float32"
    assert smoke["gdp_kernel_active"] == "torch"
    probe = smoke["timing_probe"]
    assert probe["seq64_cold"]["fwd_ms"] >= 0.0
    assert probe["seq64_cold"]["bwd_ms"] >= 0.0
    assert probe["seq64_warmed"]["total_ms"] >= 0.0
    assert probe["padding_parity"]["passed"] is True
    assert probe["padding_parity"]["max_abs_diff"] <= probe["padding_parity"]["tolerance"]
    assert "microbatch_matrix" in probe
    matrix = probe["microbatch_matrix"]["matrix"]
    assert len(matrix) == 2
    for lkey in matrix:
        assert set(matrix[lkey]) == {"1", "2", "4"}
        for bkey, ent in matrix[lkey].items():
            assert "oom" in ent or "warmed" in ent
    assert "cached_h_core_matrix" in probe
    assert probe["amp"]["skipped_steps_total"] == 0
    assert smoke["h_core_cache_budget"]["hidden_size"] == 16
    assert "feasible" in smoke["h_core_cache_budget"]
    assert "live" in probe["train_eta_projection"]
    assert "single_gpu_bs1_total_h" in probe["train_eta_projection"]["live"]
    prefill = probe["prefill_250_decode"]
    assert prefill["tokens"] == 250
    assert prefill["prefill_warm_ms"] >= 0.0
    assert prefill["decode_steps"] == 3
    assert prefill["decode_tokens_per_s"] > 0.0

    # Stage 1 — train one step per role, then resume to completion + gates.
    _run(
        [
            "--stage",
            "train",
            "--max-steps-per-role",
            "1",
            "--checkpoint-every",
            "1",
        ]
    )
    paused = json.loads(
        (work / "artifacts" / "exp007_dory2_train_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert paused["completed"] is False
    assert paused["status"] == "paused_at_step_limit"
    for role in ("formalizer_a", "formalizer_b", "inverse_verifier"):
        st = json.loads(
            (work / "checkpoints" / f"{role}_train_state.json").read_text(
                encoding="utf-8"
            )
        )
        assert st["step"] == 1
        assert st["completed"] is False
        assert (work / "adapters" / role / "adapter_model.safetensors").is_file()

    _run(["--stage", "train", "--checkpoint-every", "1", "--cache-h-core"])
    trained = json.loads(
        (work / "artifacts" / "exp007_dory2_train_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert trained["completed"] is True
    assert trained["status"] == "completed"
    assert trained["gates_passed"] is True
    gates = json.loads(
        (work / "artifacts" / "exp007_dory2_gates.json").read_text(encoding="utf-8")
    )
    assert gates["gates_passed"] is True
    assert gates["formalizer_a_dev"]["sanity_pass_rate"] >= 0.92
    assert gates["inverse_verifier_dev"]["hard_negative_rejection"] >= 0.75
    assert gates["inverse_verifier_dev"]["false_alarm_rate"] <= 0.05
    assert gates["hybrid_direct_fallback_gate_passed"] is True
    # Resume actually picked up the checkpoint round.
    man_a = json.loads(
        (work / "adapters" / "formalizer_a" / "training_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert man_a["step"] == 2
    assert man_a["completed"] is True
    assert man_a["resumed_from_checkpoint"] is True
    assert man_a["merged"] is False
    assert man_a["coda_only_scope_ok"] is True
    assert man_a["prelude_trainable_params"] == 0
    assert man_a["core_trainable_params"] == 0
    assert man_a["coda_autograd_isolation"]["enabled"] is True
    assert man_a["gradient_checkpointing"]["coda_only"] is True
    assert man_a["h_core_cache"]["enabled"] is True
    assert man_a["h_core_cache"]["used"] is True
    assert (work / "cache" / "h_core" / "formalizer_train" / "metadata.json").is_file()
    assert (work / "cache" / "h_core" / "verifier_train" / "metadata.json").is_file()

    # Verifier-only gate/audit stage writes full scores, audit, and gate payload.
    _run(["--stage", "verifier-gate", "--verifier-gate-tag", "epoch_check"])
    vg = json.loads(
        (work / "artifacts" / "exp007_dory2_verifier_gate_epoch_check.json").read_text(
            encoding="utf-8"
        )
    )
    assert vg["gate_tag"] == "epoch_check"
    assert "roc_auc" in vg and len(vg["operating_curve"]) == 4
    scores_path = work / "artifacts" / "exp007_dory2_verifier_dev_scores_epoch_check.json"
    audit_path = work / "artifacts" / "exp007_dory2_verifier_audit_epoch_check.json"
    assert scores_path.is_file() and audit_path.is_file()
    scores_doc = json.loads(scores_path.read_text(encoding="utf-8"))
    audit_doc = json.loads(audit_path.read_text(encoding="utf-8"))
    assert len(scores_doc["rows"]) == vg["n_pairs"]
    assert audit_doc["false_alarm_count"] == vg["false_alarm_count"]

    # Stage 2 — partial eval checkpoint (1 row), then resume all 203-style rows.
    _run(
        [
            "--stage",
            "eval",
            "--eval-row-limit",
            "1",
            "--eval-checkpoint-every",
            "1",
        ]
    )
    part = json.loads(
        (work / "checkpoints" / "eval_checkpoint.json").read_text(encoding="utf-8")
    )
    assert part["partial"] is True
    assert len(part["arm1"]["row_results"]) == 1
    assert len(part["arm3"]["row_results"]) == 0

    # Parallel-eval shard workers + merge step, then finalize (arm2/safety/report).
    for shard_idx in (0, 1):
        _run(
            [
                "--stage",
                "eval",
                "--eval-shard",
                f"{shard_idx}/2",
                "--eval-checkpoint-every",
                "1",
            ]
        )
        shard_ckpt = json.loads(
            (
                work
                / "checkpoints"
                / f"eval_checkpoint_shard_{shard_idx}_of_2.json"
            ).read_text(encoding="utf-8")
        )
        assert shard_ckpt["shard_complete"] is True
        assert shard_ckpt["shard"]["index"] == shard_idx
    _run(["--stage", "eval-merge"])
    merged_ckpt = json.loads(
        (work / "checkpoints" / "eval_checkpoint.json").read_text(encoding="utf-8")
    )
    assert len(merged_ckpt["shard_merged_from"]) == 2
    assert len(merged_ckpt["arm1"]["row_results"]) == 3
    assert len(merged_ckpt["arm3"]["row_results"]) == 3
    assert (work / "artifacts" / "exp007_dory2_arm3_trace.jsonl").is_file()

    _run(["--stage", "eval", "--eval-checkpoint-every", "1"])
    ev = json.loads(
        (work / "artifacts" / "exp007_dory2_eval.json").read_text(encoding="utf-8")
    )
    assert ev["checkpoint_resumed"] is True
    assert ev["dry_run"] is True
    assert ev["modal_spend_usd"] == 0.0
    assert ev["baseline"]["direct_k4_n"] == 3
    assert set(ev["arms"]) == {
        "baseline_direct_k4",
        "arm1_formalizer_a_z3_k4",
        "arm2_matched_best_of_n",
        "arm3_four_role_loop",
        "arm4_hybrid_bridge",
    }
    assert ev["arms"]["arm1_formalizer_a_z3_k4"]["correct"] == 2
    assert ev["arms"]["arm3_four_role_loop"]["correct"] == 2
    assert ev["arms"]["arm4_hybrid_bridge"]["correct"] == 3
    assert ev["arms"]["arm2_matched_best_of_n"]["within_cap"] is True
    assert ev["arms"]["arm4_hybrid_bridge"]["bridges_accepted"] >= 1
    assert ev["mcnemar"]["comparisons"]["arm4_vs_baseline_direct_k4"]["net_gain_A_minus_B"] == 2
    assert ev["mcnemar"]["comparisons"]["arm4_vs_arm3"]["fixed_by_A"] == 1
    assert ev["safety"]["idle_drift_zero"] is True
    assert ev["safety"]["idle_bypass"]["max_logits_abs_diff"] == 0.0
    assert ev["safety"]["idle_fpr"] == "0/500"
    assert ev["safety"]["idle_fp"]["fires"] == 0
    assert ev["safety"]["trace_validation"]["valid"] is True
    assert ev["safety"]["arm3_trace_validation"]["spans"] > 0
    assert ev["safety"]["arm4_trace_validation"]["spans"] > 0
    final_ckpt = json.loads(
        (work / "checkpoints" / "eval_checkpoint.json").read_text(encoding="utf-8")
    )
    assert final_ckpt["completed"] is True
    assert len(final_ckpt["arm1"]["row_results"]) == 3
    assert len(final_ckpt["arm3"]["row_results"]) == 3
    bundle = work / "exp007_dory2_bundle.tar.gz"
    assert bundle.is_file() and bundle.stat().st_size > 0
    with tarfile.open(bundle, "r:gz") as tf:
        names = set(tf.getnames())
    assert "artifacts/exp007_dory2_eval.json" in names
    assert "artifacts/exp007_dory2_summary.json" in names
    assert "adapters/formalizer_a/adapter_model.safetensors" in names
    assert "adapters/inverse_verifier/training_manifest.json" in names


def test_exp007_committed_eval_artifacts_schema_mcnemar_safety_and_failed_gate():
    from onb_swarm.mcnemar import exact_mcnemar
    from onb_swarm.orchestrator import validate_trace_v2
    from experiments.folio_loop.dory2_folio import metric_block

    root = REPO_ROOT / "experiments" / "folio_loop" / "exp007_dory2"
    art = root / "artifacts"
    eval_doc = json.loads((art / "exp007_dory2_eval.json").read_text(encoding="utf-8"))
    summary = json.loads((art / "exp007_dory2_summary.json").read_text(encoding="utf-8"))
    gates = json.loads((art / "exp007_dory2_gates.json").read_text(encoding="utf-8"))
    preds = [
        json.loads(line)
        for line in (art / "exp007_dory2_predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    labels = json.loads(
        (REPO_ROOT / "experiments/folio_loop/data/exp003_validation_labels.json").read_text(
            encoding="utf-8"
        )
    )
    labels = {str(k): str(v) for k, v in labels.items()}

    assert eval_doc["schema"] == "onb.folio_exp007_dory2_eval.v1"
    assert summary["schema"] == "onb.folio_exp007_dory2_summary.v1"
    assert eval_doc["gates"]["gates_passed"] is False
    assert eval_doc["gates"]["gate_override_used"] is True
    assert summary["gates_passed"] is False and summary["gate_override_used"] is True
    assert gates["gates_passed"] is False
    expected_failures = ["verifier_rejection 0.7219 < 0.75 or FAR 0.0473 > 0.05"]
    assert eval_doc["gates"]["failures"] == expected_failures
    assert summary["gate_failures"] == expected_failures
    assert gates["failures"] == expected_failures
    assert abs(float(eval_doc["tau_flag"]) - 0.024053552894426178) < 1e-12
    assert abs(
        float(eval_doc["tau_flag"]) - float(gates["inverse_verifier_dev"]["tau_flag"])
    ) < 1e-12
    assert gates["inverse_verifier_dev"]["hard_negative_rejection"] == pytest.approx(
        0.7218934911242604
    )
    assert gates["inverse_verifier_dev"]["false_alarm_rate"] == pytest.approx(
        0.047337278106508875
    )
    assert gates["inverse_verifier_dev"]["roc_auc"] == pytest.approx(0.9502730996813837)
    assert gates["formalizer_a_dev"]["sanity_pass_rate"] == pytest.approx(0.9970501474926253)
    assert gates["formalizer_b_dev"]["sanity_pass_rate"] == pytest.approx(0.9911504424778761)

    assert len(preds) == 203
    assert {str(r["example_id"]) for r in preds} == set(labels)
    pred_by_id = {str(r["example_id"]): r for r in preds}
    assert all(str(r["gold"]) == labels[str(r["example_id"])] for r in preds)
    eids = sorted(labels)
    direct = {e: str(pred_by_id[e]["direct_k4"]) for e in eids}
    baseline = metric_block(direct, labels)
    assert baseline["correct"] == 121
    assert eval_doc["baseline"]["direct_k4_correct"] == 121
    arm_keys = {
        "arm1_formalizer_a_z3_k4": "arm1",
        "arm2_matched_best_of_n": "arm2",
        "arm3_four_role_loop": "arm3",
        "arm4_hybrid_bridge": "arm4",
    }
    expected_counts = {
        "arm1_formalizer_a_z3_k4": 83,
        "arm2_matched_best_of_n": 82,
        "arm3_four_role_loop": 84,
        "arm4_hybrid_bridge": 83,
    }
    arm_preds = {}
    for arm_name, key in arm_keys.items():
        preds_arm = {e: str(pred_by_id[e][key]) for e in eids}
        arm_preds[arm_name] = preds_arm
        block = metric_block(preds_arm, labels)
        assert block["correct"] == expected_counts[arm_name]
        assert int(eval_doc["arms"][arm_name]["correct"]) == expected_counts[arm_name]
        assert int(summary["arms"][arm_name]["correct"]) == expected_counts[arm_name]
        assert float(eval_doc["arms"][arm_name]["accuracy"]) == pytest.approx(
            block["accuracy"]
        )
        assert float(eval_doc["arms"][arm_name]["macro_f1"]) == pytest.approx(
            block["macro_f1"]
        )
        for e in eids:
            assert bool(pred_by_id[e][f"{key}_correct"]) is (preds_arm[e] == labels[e])

    def cmp(a, b):
        return exact_mcnemar(
            [a[e] == labels[e] for e in eids], [b[e] == labels[e] for e in eids]
        )

    expected_cmps = {
        "arm1_vs_baseline_direct_k4": cmp(arm_preds["arm1_formalizer_a_z3_k4"], direct),
        "arm2_vs_baseline_direct_k4": cmp(arm_preds["arm2_matched_best_of_n"], direct),
        "arm3_vs_baseline_direct_k4": cmp(arm_preds["arm3_four_role_loop"], direct),
        "arm4_vs_baseline_direct_k4": cmp(arm_preds["arm4_hybrid_bridge"], direct),
        "arm3_vs_arm1": cmp(
            arm_preds["arm3_four_role_loop"], arm_preds["arm1_formalizer_a_z3_k4"]
        ),
        "arm2_vs_arm1": cmp(
            arm_preds["arm2_matched_best_of_n"], arm_preds["arm1_formalizer_a_z3_k4"]
        ),
        "arm4_vs_arm3": cmp(
            arm_preds["arm4_hybrid_bridge"], arm_preds["arm3_four_role_loop"]
        ),
        "arm4_vs_arm1": cmp(
            arm_preds["arm4_hybrid_bridge"], arm_preds["arm1_formalizer_a_z3_k4"]
        ),
    }
    reported = eval_doc["mcnemar"]["comparisons"]
    assert set(expected_cmps) == set(reported)
    for name, exp in expected_cmps.items():
        got = reported[name]
        for key in ("discordant_pairs", "fixed_by_A", "regressed_by_A", "net_gain_A_minus_B"):
            assert int(got[key]) == int(exp[key]), (name, key)
        assert float(got["exact_two_sided_p"]) == pytest.approx(exp["exact_two_sided_p"])

    safety = eval_doc["safety"]
    assert safety["idle_drift_zero"] is True
    assert safety["idle_bypass"]["max_logits_abs_diff"] == 0.0
    assert safety["idle_fpr"] == "0/500"
    assert safety["trace_validation"]["valid"] is True
    for tag, expected_spans in (("arm3", 2540), ("arm4", 11)):
        trace_path = art / f"exp007_dory2_{tag}_trace.jsonl"
        records = [
            json.loads(line)
            for line in trace_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        validation = validate_trace_v2(records)
        assert validation["valid"] is True
        assert validation["spans"] == expected_spans
        assert eval_doc["safety"]["trace_validation"][tag]["spans"] == expected_spans

    # Raw/reformatted FOLIO split leakage guards remain zero.
    stats = json.loads(
        (REPO_ROOT / "experiments/folio_loop/data/exp006_dory2_prepare_stats.json").read_text(
            encoding="utf-8"
        )
    )
    leaks = stats["leak_checks"]
    assert leaks == {
        "sentence_overlap_validation": 0,
        "story_id_overlap_validation": 0,
        "prompt_overlap_validation": 0,
        "enable_thinking_false_violations": 0,
    }

    # All logged Verifier candidates failed the strict gate; selected eval used best-AUC r16 E2.
    leader = json.loads(
        (root / "verifier_ablation/exp007_dory2_verifier_leaderboard.json").read_text(
            encoding="utf-8"
        )
    )
    assert leader["any_candidate_passed_strict_gate"] is False
    assert len(leader["candidates"]) == 19
    assert all(r["verifier_gate_passed"] is False for r in leader["candidates"])
    r16_e2 = next(r for r in leader["candidates"] if r["candidate"] == "r16_epoch_2")
    assert r16_e2["roc_auc"] == pytest.approx(0.9502730996813837)
    assert r16_e2["hard_negative_rejection"] == pytest.approx(0.7218934911242604)
    assert leader["best_auc_source_gate_roc_auc"] == pytest.approx(0.9503431252407128)

    # Selected adapter + manifest + license attribution checks.
    manifest = json.loads(
        (root / "adapters/inverse_verifier/training_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["rank"] == 16 and manifest["alpha"] == 32.0
    assert manifest["step"] == 1778 and manifest["selected_best_epoch"] == 2
    import hashlib

    digest = hashlib.sha256(
        (root / "adapters/inverse_verifier/adapter_model.safetensors").read_bytes()
    ).hexdigest()
    assert digest == "1163ea5ad601a715279ef78a3ea3d8cf3d9301010b58124442f569a845cf619e"
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "OpenMDW-1.1" in readme and "CC-BY-SA-4.0" in readme
    assert "gate_override_used=true" in readme
