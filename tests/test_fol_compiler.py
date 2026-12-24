"""CPU contract tests for the safe FOL compiler and 4-role FOLIO loop."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from onb.trace import TraceRecorder
from onb_swarm import fol_compiler as fc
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
    return {"op": "atom", "pred": pred, "args": list(args), "neg": bool(neg)}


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
    assert order["$.$defs.atom"] == ["op", "pred", "args", "neg"]
    assert order["$.$defs.not"] == ["op", "arg"]
    assert order["$.$defs.and"] == ["op", "left", "right"]
    assert order["$.$defs.forall"] == ["op", "var", "body"]
    text = json.dumps(schema, sort_keys=False, separators=(",", ":"))
    assert text.index('"properties":{"op"') >= 0
    ast = {"op": "atom", "pred": "A", "args": ["a"], "neg": False}
    assert fc.ast_to_json(ast).startswith('{"op":"atom"')


def test_parser_handles_connectives_quantifiers_equality_and_canonical_order():
    p = "∀x (A(x) → (R(x, a) ⊕ R(x, b)))"
    ast = fc.parse_fol_formula(p)
    assert ast["op"] == "forall"
    assert ast["body"]["op"] == "implies"
    assert ast["body"]["right"]["op"] == "xor"
    assert fc.ast_to_json(ast).startswith('{"op":"forall","var":"x","body"')
    eq = fc.parse_fol_formula("¬(a = b) ∧ A(a)")
    assert eq["op"] == "and"
    assert eq["left"]["op"] == "not"
    assert eq["left"]["arg"]["pred"] == fc.EQ_PRED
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
