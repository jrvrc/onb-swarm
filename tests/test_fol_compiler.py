"""CPU contract tests for the safe FOL compiler and 4-role FOLIO loop."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onb.trace import TraceRecorder
from onb.backends.constrained_json import JSONSchemaPrefixGrammar, validate_json_text
from onb_swarm import fol_compiler as fc
from experiments.folio_loop.folio_data import VocabNoRepeatGuard, scan_vocab_prefix
from onb_swarm.fol_loop import (
    ROLE_BLACKBOARD,
    ROLE_FORMALIZER_B,
    ROLE_REWRITER,
    fol_consistency_validator,
    fol_facts_from_state,
    run_fol_swarm_corpus,
)
from onb_swarm.orchestrator import validate_trace_v2
from onb_swarm.pheromone import CluePheromoneBoard


VOCAB = {
    "predicates": [{"name": "A", "arity": 1}, {"name": "R", "arity": 2}],
    "constants": ["a", "b"],
}


def _atom(pred: str, args, neg=False):
    args = list(args)
    if len(args) == 1:
        return {"op": "atom1", "pred": pred, "a": args[0], "neg": bool(neg)}
    if len(args) == 2:
        return {"op": "atom2", "pred": pred, "a": args[0], "b": args[1], "neg": bool(neg)}
    return {"op": "atom", "pred": pred, "args": args, "neg": bool(neg)}


def test_fol_compiler_has_no_exec_on_model_output():
    import ast

    src = (Path(fc.__file__)).read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("exec", "eval", "compile")
    }
    assert not forbidden, forbidden


def test_schema_is_op_first_and_order_preserving():
    schema = fc.build_fol_ast_schema(VOCAB)
    order = fc.schema_property_order(schema)
    assert order["$.$defs.atom1_q0"] == ["op", "pred", "a", "neg"]
    assert order["$.$defs.atom2_q0"] == ["op", "pred", "a", "b", "neg"]
    assert order["$.$defs.atom1_q1"] == ["op", "pred", "a", "neg"]
    assert order["$.$defs.atom2_q2"] == ["op", "pred", "a", "b", "neg"]
    # Every object schema variant keeps op as its first property key.
    for path, keys in order.items():
        assert keys[0] == "op", (path, keys)
    text = json.dumps(schema, sort_keys=False, separators=(",", ":"))
    assert text.index('"properties":{"op"') >= 0
    ast = {"op": "atom1", "pred": "A", "a": "a", "neg": False}
    assert fc.ast_to_json(ast).startswith('{"op":"atom1"')
    # Scoped term enums: root has constants only; q1 adds x; q2 adds x,y.
    assert schema["$defs"]["atom1_q0"]["properties"]["a"]["enum"] == ["a", "b"]
    assert schema["$defs"]["atom1_q1"]["properties"]["a"]["enum"] == ["a", "b", "x"]
    assert schema["$defs"]["atom2_q2"]["properties"]["b"]["enum"] == ["a", "b", "x", "y"]
    # Predicate enums are strictly split by arity.
    assert schema["$defs"]["atom1_q0"]["properties"]["pred"]["enum"] == ["A"]
    assert schema["$defs"]["atom2_q0"]["properties"]["pred"]["enum"] == ["R"]


def test_parser_handles_connectives_quantifiers_equality_and_canonical_order():
    p = "∀x (A(x) → (R(x, a) ⊕ R(x, b)))"
    ast = fc.parse_fol_formula(p)
    assert ast["op"] == "forall"
    assert ast["body"]["op"] == "implies"
    assert ast["body"]["left"] == {"op": "atom1", "pred": "A", "a": "x", "neg": False}
    assert ast["body"]["right"]["op"] == "xor"
    assert ast["body"]["right"]["left"] == {
        "op": "atom2", "pred": "R", "a": "x", "b": "a", "neg": False
    }
    assert fc.ast_to_json(ast).startswith('{"op":"forall","var":"x","body"')
    eq = fc.parse_fol_formula("¬(a = b) ∧ A(a)")
    assert eq["op"] == "and"
    assert eq["left"]["op"] == "not"
    assert eq["left"]["arg"]["pred"] == fc.EQ_PRED
    assert eq["left"]["arg"]["op"] == "atom2"
    assert eq["right"] == {"op": "atom1", "pred": "A", "a": "a", "neg": False}
    # Only/unless/neither are represented via standard connectives by the
    # parser when annotations contain the Unicode operators.
    iffs = fc.parse_fol_formula("A(a) ↔ ¬A(b)")
    assert iffs["op"] == "iff"
    with pytest.raises(fc.FolParseError) as exc:
        fc.parse_fol_formula("∀x A(y)")
    assert exc.value.code == "free_variable"


def test_sanity_gate_and_z3_three_way_entailment():
    assert fc.sanity_gate(_atom("A", ["a"]), VOCAB)["ok"] is True
    bad_arity = fc.sanity_gate(_atom("R", ["a"]), VOCAB)
    assert not bad_arity["ok"]
    assert any(e["code"] == "arity_mismatch" for e in bad_arity["errors"])
    bad_vocab = fc.sanity_gate(_atom("Unknown", ["a"]), VOCAB)
    assert any(e["code"] == "unknown_predicate" for e in bad_vocab["errors"])
    bad_var = fc.sanity_gate(_atom("A", ["x"]), VOCAB)
    assert any(e["code"] == "unbound_variable" for e in bad_var["errors"])

    premise = _atom("A", ["a"])
    res_true = fc.solve_fol([premise], _atom("A", ["a"]), VOCAB)
    assert res_true["status"] == fc.STATUS_CONSISTENT
    assert res_true["label"] == "True"
    res_false = fc.solve_fol([premise], _atom("A", ["a"], neg=True), VOCAB)
    assert res_false["label"] == "False"
    res_unc = fc.solve_fol([premise], _atom("A", ["b"]), VOCAB)
    assert res_unc["label"] == "Uncertain"
    # Universal entailment over an uninterpreted sort.
    univ = {
        "op": "forall",
        "var": "x",
        "body": {
            "op": "implies",
            "left": _atom("A", ["x"]),
            "right": _atom("A", ["x"]),
        },
    }
    assert fc.solve_fol([univ], _atom("A", ["a"]), VOCAB)["label"] == "Uncertain"
    # Inconsistent premises return distinct status + minimal unsat core.
    inconsistent = fc.solve_fol(
        [premise, _atom("A", ["a"], neg=True)], _atom("A", ["a"]), VOCAB
    )
    assert inconsistent["status"] == fc.STATUS_INCONSISTENT_PREMISES
    assert inconsistent["label"] is None
    assert inconsistent["unsat_core_ids"] == [1, 2]
    # Solver unknown is a distinct status constant, never conflated with Uncertain.
    assert fc.STATUS_SOLVER_UNKNOWN != "Uncertain"


def test_policy_caps_sqlite_and_tool_contract(tmp_path):
    db = fc.ensure_policy_db(tmp_path / "policy.db")
    pol = fc.load_policy_db(db)
    assert pol.max_solver_timeout_ms == 500
    assert pol.max_formulas == 40
    assert pol.max_quantifier_depth == 3
    # Over-permissive DB values are clamped to hard ceilings.
    import sqlite3

    conn = sqlite3.connect(str(db))
    conn.execute("UPDATE policy_caps SET value = 9999 WHERE key = 'max_formulas'")
    conn.commit()
    conn.close()
    assert fc.load_policy_db(db).max_formulas == 40

    # Formula count cap.
    many = [_atom("A", ["a"])] * 41
    too_many = fc.solve_fol(many, _atom("A", ["a"]), VOCAB, policy_path=db)
    assert too_many["status"] == fc.STATUS_SANITY_REJECTED
    assert any(e["code"] == "max_formulas_exceeded" for e in too_many["errors"])
    # Quantifier depth cap (>3 nested quantifiers rejected).
    q = _atom("A", ["z"])
    for _ in range(4):
        q = {"op": "forall", "var": "x", "body": q}  # shadowing also rejected
    deep = fc.solve_fol([q], _atom("A", ["a"]), VOCAB, policy_path=db)
    assert deep["status"] == fc.STATUS_SANITY_REJECTED

    tool = fc.FolZ3Tool(policy_path=db)
    outcome = tool.invoke(
        {"premises": [_atom("A", ["a"])], "conclusion": _atom("A", ["a"]), "vocab": VOCAB}
    )
    assert outcome.schema == "onb.tool.v1"
    assert outcome.status == fc.STATUS_CONSISTENT
    assert outcome.facts_json["label"] == "True"




def test_scoped_grammar_rejects_arity_and_unbound_before_sanity_gate():
    schema = fc.build_fol_ast_schema(VOCAB, max_depth=6, max_quantifier_depth=3)
    grammar = JSONSchemaPrefixGrammar(schema)

    def complete(obj):
        return grammar.is_complete(json.dumps(obj, separators=(",", ":")))

    valid_u = {"op": "atom1", "pred": "A", "a": "a", "neg": False}
    valid_b = {"op": "atom2", "pred": "R", "a": "a", "b": "b", "neg": False}
    assert complete(valid_u) and validate_json_text(json.dumps(valid_u), schema)
    assert complete(valid_b) and validate_json_text(json.dumps(valid_b), schema)
    # Arity mismatch is rejected by the grammar itself.
    bad_arity = {"op": "atom2", "pred": "A", "a": "a", "b": "b", "neg": False}
    assert not complete(bad_arity)
    assert not validate_json_text(json.dumps(bad_arity), schema)
    # Unbound variable at root rejected by grammar itself.
    unbound = {"op": "atom1", "pred": "A", "a": "x", "neg": False}
    assert not complete(unbound)
    assert not validate_json_text(json.dumps(unbound), schema)
    # Bound x accepted; nested exists y accepts x/y but rejects z binder.
    bound_x = {
        "op": "forall",
        "var": "x",
        "body": {"op": "atom1", "pred": "A", "a": "x", "neg": False},
    }
    assert complete(bound_x)
    nested = {
        "op": "forall",
        "var": "x",
        "body": {
            "op": "exists",
            "var": "y",
            "body": {"op": "atom2", "pred": "R", "a": "x", "b": "y", "neg": False},
        },
    }
    assert complete(nested)
    wrong_binder = {
        "op": "forall",
        "var": "x",
        "body": {
            "op": "exists",
            "var": "z",
            "body": {"op": "atom1", "pred": "A", "a": "x", "neg": False},
        },
    }
    assert not complete(wrong_binder)
    escaped_y = {
        "op": "forall",
        "var": "x",
        "body": {"op": "atom1", "pred": "A", "a": "y", "neg": False},
    }
    assert not complete(escaped_y)
    # Quantifier depth cap: 3 nested binders accepted, 4th is not in grammar.
    q3 = {
        "op": "forall",
        "var": "x",
        "body": {
            "op": "forall",
            "var": "y",
            "body": {
                "op": "forall",
                "var": "z",
                "body": {"op": "atom1", "pred": "A", "a": "z", "neg": False},
            },
        },
    }
    assert complete(q3)


def test_vocab_no_repeat_guard_prevents_duplicate_predicate_loops():
    dup_prefix = '{"predicates":[{"name":"city","arity":1},{"name":"city'
    info = scan_vocab_prefix(dup_prefix)
    assert info["seen_predicates"] == ["city"]
    assert info["current_open_predicate"] == "city"
    assert info["duplicate_predicate_open"] is True
    distinct_prefix = '{"predicates":[{"name":"city","arity":1},{"name":"country'
    assert scan_vocab_prefix(distinct_prefix)["duplicate_open"] is False
    dup_const = '{"predicates":[{"name":"P","arity":1}],"constants":["a","a'
    assert scan_vocab_prefix(dup_const)["duplicate_constant_open"] is True

    class FakeTokenizer:
        def get_vocab(self):
            return {'"': 1, '",': 2, '}': 3, 'a': 4, 'city': 5}

    guard = VocabNoRepeatGuard(FakeTokenizer())
    assert guard.quote_token_ids == [1, 2]
    import torch

    logits = torch.zeros((2, 5))
    masked = guard.mask_logits(logits, [dup_prefix, distinct_prefix])
    assert torch.isneginf(masked[0, 1]) and torch.isneginf(masked[0, 2])
    assert float(masked[0, 3]) == 0.0 and float(masked[0, 4]) == 0.0
    assert torch.equal(masked[1], logits[1])


def test_fol_loop_validator_consistency_preservation():
    consistent = {"status": fc.STATUS_CONSISTENT, "mean_entailment_log_odds": 1.0}
    inconsistent = {
        "status": fc.STATUS_INCONSISTENT_PREMISES,
        "mean_entailment_log_odds": 50.0,
    }
    # Never replace consistent with inconsistent even with huge log-odds.
    assert not fol_consistency_validator(inconsistent, consistent)
    assert fol_consistency_validator(
        {"status": fc.STATUS_CONSISTENT, "mean_entailment_log_odds": 2.0},
        consistent,
    )
    assert not fol_consistency_validator(
        {"status": fc.STATUS_CONSISTENT, "mean_entailment_log_odds": 0.5},
        consistent,
    )
    # Repairing a non-consistent state is accepted.
    assert fol_consistency_validator(consistent, inconsistent)
    assert fol_consistency_validator(
        {"status": fc.STATUS_CONSISTENT, "mean_entailment_log_odds": 0.0},
        {"status": fc.STATUS_SOLVER_UNKNOWN, "mean_entailment_log_odds": 9.0},
    )


def test_fol_loop_round_rollback_and_trace_v2():
    # One premise + conclusion item; initial consistent True.  Rewriter + B
    # propose a contradictory premise with higher verifier log-odds.  The
    # consistency guard must roll it back and preserve the initial solution.
    row = {
        "row_id": "row-1",
        "story_id": "story-1",
        "vocab": VOCAB,
        "cids": [1, 2],
        "premise_cids": [1],
        "conclusion_cid": 2,
        "texts": {1: "a is A.", 2: "a is A."},
        "original_texts": {1: "a is A.", 2: "a is A."},
        "asts": {1: _atom("A", ["a"]), 2: _atom("A", ["a"])},
        "initial_verifier_scores": {
            1: {"p_yes": 0.1, "entailment_log_odds": 1.0},
            2: {"p_yes": 0.9, "entailment_log_odds": 1.0},
        },
        "tau_flag": 0.5,
    }

    def rewrite_batch(items):
        return [
            {"text": f"rewritten {it['cid']}", "generated_tokens": 5, "used": True}
            for it in items
        ]

    def formalizer_b_batch(items):
        return [
            {
                "text": "A(a) and not A(a)",
                "generated_tokens": 7,
                # Unsatisfiable premise -> inconsistent_premises candidate.
                "ast": {
                    "op": "and",
                    "left": _atom("A", ["a"]),
                    "right": _atom("A", ["a"], neg=True),
                },
            }
            for _ in items
        ]

    def verify_batch(items):
        return [
            {"p_yes": 0.99, "entailment_log_odds": 5.0, "logit_yes": 5.0, "logit_no": 0.0}
            for _ in items
        ]

    board = CluePheromoneBoard(max_hops=2)
    trace = TraceRecorder(schema="onb.trace.v2")
    out = run_fol_swarm_corpus(
        rows=[row],
        solve_fn=lambda prem, conc, vocab: fc.solve_fol(prem, conc, vocab),
        verify_batch_fn=verify_batch,
        rewriter_batch_fn=rewrite_batch,
        formalizer_b_batch_fn=formalizer_b_batch,
        tau_flag=0.5,
        board=board,
        trace=trace,
        max_rounds=2,
    )
    res = out["results"]["row-1"]
    assert res["initial_status"] == fc.STATUS_CONSISTENT
    assert res["initial_label"] == "True"
    # Candidate would have been inconsistent (premise ¬A(a), conclusion A(a)),
    # so rollback preserves the original consistent state and True label.
    assert res["status"] == fc.STATUS_CONSISTENT
    assert res["label"] == "True"
    assert res["role_events"]["rollback_rounds"] == 1
    assert res["role_events"]["accepted_rounds"] == 0
    assert res["history"][0]["rollback"] is True
    assert res["history"][0]["status"] == fc.STATUS_INCONSISTENT_PREMISES
    assert res["extra_decode_tokens"] == 5 + 7
    assert validate_trace_v2(trace.dump())["valid"] is True
    spans = res["trace_spans"]
    assert any(s["span"]["name"] == "rollback" for s in spans)
    assert all(
        {"role", "round", "pheromone_delta", "rollback"} <= set(s["span"]["data"])
        for s in spans
    )
    assert board.governor.current_facts("row-1")["status"] == fc.STATUS_CONSISTENT


def test_ast_to_linear_fol_deterministic_compact_and_roundtrip_symbols():
    ast = fc.parse_fol_formula(
        "∀x (DrinksCoffee(x) → CaffeineDependent(x))"
    )
    text = fc.ast_to_linear_fol(ast)
    assert text == "∀x (DrinksCoffee(x) → CaffeineDependent(x))"
    assert fc.ast_to_linear_fol(ast) == text  # deterministic
    assert "{" not in text and '"op"' not in text
    # All connectives, negation, equality and quantifiers are linearized.
    eq = fc.parse_fol_formula("¬(a = b) ∧ A(a)")
    assert fc.ast_to_linear_fol(eq) == "¬(a = b) ∧ A(a)"
    full = fc.parse_fol_formula(
        "∃x (A(x) ∨ (R(x, a) ⊕ (B(x) ↔ ¬C(x))))"
    )
    lin = fc.ast_to_linear_fol(full)
    assert lin.startswith("∃x (")
    for sym in ("∨", "⊕", "↔", "¬"):
        assert sym in lin
    # Nested binary children keep unambiguous parentheses.
    nested = fc.parse_fol_formula("(A(a) ∧ B(a)) → C(a)")
    assert fc.ast_to_linear_fol(nested) == "A(a) ∧ B(a) → C(a)"
    grouped = fc.parse_fol_formula("A(a) ∧ (B(a) → C(a))")
    assert fc.ast_to_linear_fol(grouped) == "A(a) ∧ (B(a) → C(a))"
    # Legacy atom nodes serialize identically to atom1/atom2.
    legacy = {"op": "atom", "pred": "R", "args": ["a", "b"], "neg": True}
    assert fc.ast_to_linear_fol(legacy) == "¬R(a, b)"


def test_fork_v2_active_upper_prefill_lower_16_frozen_and_idle_zero_drift(monkeypatch):
    import types
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from onb.backends.lora import LoRABackend
    from onb.backends.composition import layer_l_scope
    import experiments.folio_loop.folio_runtime as fr

    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=28,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    scope = layer_l_scope(total_layers=28, freeze_through=16)
    lora = LoRABackend(
        model=model,
        suffixes=("q_proj", "v_proj"),
        layer_indices=scope.layer_indices,
        upper_layer_start=scope.upper_layer_start,
        kv_cache_policy=scope.kv_cache_policy,
    )
    assert lora.layer_indices() == list(range(17, 28))
    # Register a deterministic non-zero adapter on upper layers only.
    weights = []
    for w in lora.wrappers:
        in_f = w.base.in_features
        out_f = w.base.out_features
        a = torch.randn(4, in_f) * 0.05
        b = torch.randn(out_f, 4) * 0.05
        weights.append((a, b))
    lora.register_adapter("inverse_verifier", rank=4, alpha=8.0, weights=weights)

    ids = torch.tensor([[5, 6, 7, 8]], dtype=torch.long)
    # Idle bypass: all adapters off path must be bit-identical (0.0 drift).
    lora.disable_all()
    with torch.inference_mode():
        base_out = model(input_ids=ids, use_cache=False)
        pref_out = lora.prefill(model, input_ids=ids, use_cache=False)
    assert float((base_out.logits - pref_out.logits).abs().max().item()) == 0.0

    # Lower 0..16 outputs are frozen/identical with adapters ON vs OFF; upper
    # 17..27 layers are active and change the final logits.
    with torch.inference_mode():
        lora.disable_all()
        off_h = model(input_ids=ids, use_cache=False, output_hidden_states=True)
        lora.activate("inverse_verifier", has_prefill_cache=False)
        on_h = model(input_ids=ids, use_cache=False, output_hidden_states=True)
        lora.deactivate()
    # hidden_states[0] is embedding; [1..17] are outputs of layers 0..16.
    for idx in range(0, 18):
        assert torch.equal(on_h.hidden_states[idx], off_h.hidden_states[idx]), idx
    assert float((on_h.logits - off_h.logits).abs().max().item()) > 0.0

    # Active verifier scoring helper matches the exact full-active forward
    # (prompt continuation + YES/NO prediction all with 17..27 LoRA ON).
    fake_tok = types.SimpleNamespace(
        pad_token_id=0,
        eos_token_id=0,
        decode=lambda ids, **kw: "YES",
    )
    monkeypatch.setattr(fr, "render_ids", lambda tok, prompt: [5, 6, 7, 8])
    lora.disable_all()
    # Ensure helper has a valid pad id and runs the active path without
    # invoking the all-disabled lora.prefill() method.
    lora.prefill_calls = 0
    res = fr.score_verifier_active_prefill_batch(
        model,
        fake_tok,
        lora,
        ["verify"],
        yes_id=9,
        no_id=10,
        device="cpu",
        adapter_name="inverse_verifier",
        batch_size=1,
    )
    assert res[0]["verifier_path"] == "onb_fork_v2_active_upper_prefill_17_27_lora"
    assert lora.prefill_calls == 0
    assert lora.prefill_disabled_verified is True
    with torch.inference_mode():
        lora.activate("inverse_verifier", has_prefill_cache=False)
        ref = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1, :]
        lora.deactivate()
    assert abs(res[0]["logit_yes"] - float(ref[0, 9].item())) < 1e-5
    assert abs(res[0]["logit_no"] - float(ref[0, 10].item())) < 1e-5
