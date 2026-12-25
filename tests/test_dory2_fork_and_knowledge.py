"""CPU-only tests for EXP-006: WordNet bridge tool + Dory2 coda LoRA/GDP fork."""

from __future__ import annotations

import copy
import glob
import json
import os
import subprocess
import sys
import tarfile
import time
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
    assert "seq256_skipped" in probe or "seq256_warmed" in probe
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

    _run(["--stage", "train", "--checkpoint-every", "1"])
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
