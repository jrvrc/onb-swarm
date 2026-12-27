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
