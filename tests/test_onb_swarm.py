"""Standalone CPU contract tests for onb-swarm against installed open-neural-bus."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import onb_swarm
from onb_swarm import (
    CallableSolverTool,
    ClueGroundingAdapter,
    CluePheromoneBoard,
    IdlePassthroughBackend,
    PuzzleSpec,
    ROLE_BLACKBOARD,
    STATUS_MULTI_SAT,
    STATUS_UNIQUE_SAT,
    STATUS_UNSAT,
    analyze_cases,
    assert_idle_zero_drift,
    calibrate_verifier_threshold,
    emit_role_span,
    exact_mcnemar,
    exact_mcnemar_counts,
    export_board_packet,
    idle_backend_decision,
    import_board_packet,
    p_yes_from_logits,
    run_swarm_puzzle,
    sanitize_rewriter_output,
    strict_entailment_validator,
    validate_swarm_fork_contract,
    validate_trace_v2,
)
from onb.trace import TraceRecorder


def _puzzle() -> PuzzleSpec:
    return PuzzleSpec(
        puzzle_id="unit",
        clues=(
            "A is in house 1.",
            "B is in house 2.",
            "A is red.",
            "B is green.",
        ),
        num_positions=3,
    )


def _initial() -> dict[int, list[dict]]:
    return {
        1: [{"op": "at_house_1_based", "a": "A", "k": 1}],
        2: [{"op": "at_house_1_based", "a": "B", "k": 2}],
        3: [{"op": "same_entity", "a": "A", "b": "red"}],
        4: [{"op": "same_entity", "a": "B", "b": "green"}],
    }


def _scores(*, flagged: int | None = None) -> dict[int, dict]:
    out = {}
    for cid in range(1, 5):
        p = 0.1 if cid == flagged else 0.9
        out[cid] = {
            "p_yes": p,
            "entailment_log_odds": 1.0,
            "logit_yes": 1.0 if p >= 0.5 else -1.0,
            "logit_no": -1.0 if p >= 0.5 else 1.0,
        }
    return out


def _solver(_header: PuzzleSpec, by_cid):
    """Toy deterministic solver: detects two conflicting house positions."""
    positions: dict[str, set[int]] = {}
    for nodes in by_cid.values():
        for node in nodes:
            if node.get("op") == "at_house_1_based":
                positions.setdefault(str(node.get("a")), set()).add(int(node["k"]))
    if any(len(v) > 1 for v in positions.values()):
        return {
            "status": STATUS_UNSAT,
            "solution_table": None,
            "unsat_core_clues": ["A is in house 1."],
        }
    # A unique_sat marker whenever all four clues share one consistent assignment.
    if len(by_cid.get(3, [])) and by_cid[3][0].get("b") == "red":
        solution = [
            {"position": 0, "name": "A", "color": "red"},
            {"position": 1, "name": "B", "color": "blue"},
            {"position": 2, "name": "C", "color": "green"},
        ]
        if by_cid.get(4) and by_cid[4][0].get("b") == "green":
            solution = [
                {"position": 0, "name": "A", "color": "red"},
                {"position": 1, "name": "B", "color": "green"},
                {"position": 2, "name": "C", "color": "blue"},
            ]
        return {"status": STATUS_UNIQUE_SAT, "solution_table": solution}
    return {"status": STATUS_MULTI_SAT, "solution_table": None}


def test_pheromone_board_decay_deposit_clamp_and_validator():
    board = CluePheromoneBoard(rho=0.25, tau_pheromone=0.6, max_hops=3)
    board.begin_puzzle("p", [1, 2, 3], initial_values={1: 1.0, 2: 0.5, 3: 0.0})
    assert board.get("p") == {1: 1.0, 2: 0.5, 3: 0.0}
    evaporated = board.evaporate("p", round_index=1)
    assert evaporated[1] == pytest.approx(0.75)
    assert evaporated[2] == pytest.approx(0.375)
    assert evaporated[3] == pytest.approx(0.0)
    assert board.deposit("p", 1, -0.25, round_index=1) == pytest.approx(0.5)
    assert board.deposit("p", 2, 5.0, round_index=1) == 1.0
    assert board.deposit("p", 3, -5.0, round_index=1) == 0.0
    assert board.low_pheromone_cids("p") == [1, 3]
    with pytest.raises(ValueError):
        board.evaporate("p", rho=1.5)

    # Strict entailment log-odds.
    assert strict_entailment_validator(
        {"mean_entailment_log_odds": 1.1}, {"mean_entailment_log_odds": 1.0}
    )
    assert not strict_entailment_validator(
        {"mean_entailment_log_odds": 1.0}, {"mean_entailment_log_odds": 1.0}
    )
    assert not strict_entailment_validator(
        {"mean_entailment_log_odds": 0.9}, {"mean_entailment_log_odds": 1.0}
    )
    assert strict_entailment_validator({}, {})

    # Post-certification unique_sat-only replacement guard: even dramatically
    # higher log-odds cannot replace unique_sat with unsat/multi_sat.
    assert not strict_entailment_validator(
        {"status": STATUS_UNSAT, "mean_entailment_log_odds": 9.0},
        {"status": STATUS_UNIQUE_SAT, "mean_entailment_log_odds": 1.0},
    )
    assert not strict_entailment_validator(
        {"status": STATUS_MULTI_SAT, "mean_entailment_log_odds": 9.0},
        {"status": STATUS_UNIQUE_SAT, "mean_entailment_log_odds": 1.0},
    )
    assert strict_entailment_validator(
        {"status": STATUS_UNIQUE_SAT, "mean_entailment_log_odds": 9.0},
        {"status": STATUS_UNIQUE_SAT, "mean_entailment_log_odds": 1.0},
    )
    assert not strict_entailment_validator(
        {"status": STATUS_UNIQUE_SAT, "mean_entailment_log_odds": 0.5},
        {"status": STATUS_UNIQUE_SAT, "mean_entailment_log_odds": 1.0},
    )
    assert strict_entailment_validator(
        {"status": STATUS_UNIQUE_SAT, "mean_entailment_log_odds": 10.0},
        {"status": STATUS_MULTI_SAT, "mean_entailment_log_odds": 9.0},
    )


def test_skip_unique_sat_when_all_clues_clear_verifier_and_trace_v2():
    header = _puzzle()
    init = _initial()
    board = CluePheromoneBoard(max_hops=3)
    calls = {"r": 0, "p": 0, "v": 0}

    def boom(*_a, **_k):
        calls["r"] += 1
        raise AssertionError("GPU role must not run on clean unique_sat")

    trace = TraceRecorder(schema="onb.trace.v2")
    res = run_swarm_puzzle(
        puzzle_id="skip",
        header=header,
        initial_by_cid=init,
        initial_verifier_scores=_scores(flagged=None),
        solve_fn=_solver,
        verifier_batch_fn=boom,
        rewriter_batch_fn=boom,
        parser_b_batch_fn=boom,
        board=board,
        tau_flag=0.5,
        trace=trace,
    )
    assert calls == {"r": 0, "p": 0, "v": 0}
    assert res["skipped"] is True
    assert res["skip_reason"] == "unique_sat_all_clues_clear_verifier"
    assert res["rounds"] == 0
    assert res["extra_decode_tokens"] == 0
    assert res["status"] == STATUS_UNIQUE_SAT
    assert res["solution_table"] is not None

    validation = validate_trace_v2(trace.dump())
    assert validation["valid"] is True, validation["problems"]
    assert validation["spans"] >= 3
    assert all(
        {"role", "round", "pheromone_delta", "rollback"} <= set(s["span"]["data"])
        for s in res["trace_spans"]
    )
    assert all(r["schema"] == "onb.trace.v2" for r in trace.dump())


def test_trace_v2_validator_flags_missing_swarm_metadata():
    trace = TraceRecorder(schema="onb.trace.v2")
    trace.emit_span("fork", turn_id="t", data={"role": "parser_a"})
    report = validate_trace_v2(trace.dump())
    assert report["valid"] is False
    assert any("missing keys" in p for p in report["problems"])
    assert any("missing top-level" in p for p in report["problems"])


def test_unique_sat_replacement_guard_rejects_unsat_with_higher_logodds():
    """Regression for lgp-test-2x5-9: unique_sat -> unsat must roll back."""
    header = _puzzle()
    init = _initial()
    initial_result = _solver(header, init)
    assert initial_result["status"] == STATUS_UNIQUE_SAT
    board = CluePheromoneBoard(max_hops=3)

    def rewriter(_h, cids):
        return [
            {"text": f"rewritten {c}", "generated_tokens": 6, "used": True}
            for c in cids
        ]

    def parser_b(_h, items):
        return [
            {
                "constraints": [{"op": "at_house_1_based", "a": "A", "k": 2}],
                "generated_tokens": 9,
            }
            for _cid, _text in items
        ]

    def verifier(_h, items):
        return [
            {
                "p_yes": 0.99,
                "entailment_log_odds": 5.0,
                "logit_yes": 5.0,
                "logit_no": 0.0,
            }
            for _cid, _nodes in items
        ]

    trace = TraceRecorder(schema="onb.trace.v2")
    res = run_swarm_puzzle(
        puzzle_id="unique-sat-guard",
        header=header,
        initial_by_cid=init,
        initial_verifier_scores=_scores(flagged=4),
        solve_fn=_solver,
        verifier_batch_fn=verifier,
        rewriter_batch_fn=rewriter,
        parser_b_batch_fn=parser_b,
        board=board,
        tau_flag=0.5,
        trace=trace,
    )
    assert res["status"] == STATUS_UNIQUE_SAT
    assert res["solution_table"] == initial_result["solution_table"]
    assert res["history"][0]["accepted"] is False
    assert res["history"][0]["rollback"] is True
    assert res["history"][0]["reason"] == "rollback_on_regress"
    assert res["history"][0]["status"] == STATUS_UNSAT
    assert res["final_constraints"][4] == init[4]
    assert res["role_events"]["accepted_rounds"] == 0
    assert res["role_events"]["rollback_rounds"] == 1
    assert board.governor.current_facts("unique-sat-guard")["status"] == STATUS_UNIQUE_SAT
    rollback_spans = [
        s for s in res["trace_spans"] if s["span"]["name"] == "rollback"
    ]
    assert rollback_spans
    assert rollback_spans[0]["span"]["data"]["candidate_status"] == STATUS_UNSAT
    assert validate_trace_v2(trace.dump())["valid"] is True


def test_accept_alternative_unique_sat_on_strict_logodds_and_pheromone():
    header = _puzzle()
    init = _initial()
    initial_result = _solver(header, init)
    board = CluePheromoneBoard(max_hops=3)

    def rewriter(_h, cids):
        return [
            {"text": f"rewritten {c}", "generated_tokens": 6, "used": True}
            for c in cids
        ]

    def parser_b(_h, items):
        return [
            {
                "constraints": [{"op": "same_entity", "a": "B", "b": "blue"}],
                "generated_tokens": 9,
            }
            for _cid, _text in items
        ]

    def verifier(_h, items):
        return [
            {
                "p_yes": 0.99,
                "entailment_log_odds": 5.0,
                "logit_yes": 5.0,
                "logit_no": 0.0,
            }
            for _cid, _nodes in items
        ]

    trace = TraceRecorder(schema="onb.trace.v2")
    res = run_swarm_puzzle(
        puzzle_id="accept",
        header=header,
        initial_by_cid=init,
        initial_verifier_scores=_scores(flagged=4),
        solve_fn=_solver,
        verifier_batch_fn=verifier,
        rewriter_batch_fn=rewriter,
        parser_b_batch_fn=parser_b,
        board=board,
        tau_flag=0.5,
        trace=trace,
    )
    assert res["history"][0]["accepted"] is True
    assert res["history"][0]["rollback"] is False
    assert res["role_events"]["accepted_rounds"] == 1
    assert res["final_constraints"][4] == [{"op": "same_entity", "a": "B", "b": "blue"}]
    assert res["solution_table"] != initial_result["solution_table"]
    assert res["extra_decode_tokens"] == 6 + 9
    assert res["pheromone_final"][4] > 0.0
    sync_spans = [
        s for s in res["trace_spans"] if s["span"]["name"] == "sync"
    ]
    assert any(
        s["span"]["data"].get("role") == ROLE_BLACKBOARD
        and s["span"]["pheromone_delta"] == pytest.approx(0.25)
        for s in sync_spans
    )
    assert validate_trace_v2(trace.dump())["valid"] is True


def test_rollback_on_regress_keeps_previous_committed_facts_and_attempts():
    header = _puzzle()
    init = _initial()
    board = CluePheromoneBoard(max_hops=3)

    def rewriter(_h, cids):
        return [
            {"text": header.clues[c - 1], "generated_tokens": 4, "used": False}
            for c in cids
        ]

    def parser_b(_h, items):
        return [
            {
                "constraints": [{"op": "same_entity", "a": "B", "b": "blue"}],
                "generated_tokens": 7,
            }
            for _cid, _text in items
        ]

    def verifier(_h, items):
        return [
            {
                "p_yes": 0.1,
                "entailment_log_odds": 0.2,
                "logit_yes": -1.0,
                "logit_no": 1.0,
            }
            for _cid, _nodes in items
        ]

    trace = TraceRecorder(schema="onb.trace.v2")
    res = run_swarm_puzzle(
        puzzle_id="regress",
        header=header,
        initial_by_cid=init,
        initial_verifier_scores=_scores(flagged=4),
        solve_fn=_solver,
        verifier_batch_fn=verifier,
        rewriter_batch_fn=rewriter,
        parser_b_batch_fn=parser_b,
        board=board,
        tau_flag=0.5,
        trace=trace,
    )
    assert res["status"] == STATUS_UNIQUE_SAT
    assert res["rounds"] == 1
    assert res["final_constraints"][4] == init[4]
    assert res["history"][0]["accepted"] is False
    assert res["history"][0]["rollback"] is True
    assert res["role_events"]["rollback_rounds"] == 1
    assert res["attempts"] and res["attempts"][0]["status"] == "rolled_back"
    assert board.governor.current_facts("regress")["constraints"] == res["final_facts"]["constraints"]


def test_rewriter_sanitize_has_zero_regex_and_token_cap():
    src = (
        Path(onb_swarm.__file__).resolve().parent / "orchestrator.py"
    ).read_text(encoding="utf-8")
    assert "\nimport re\n" not in src
    assert "\nfrom re import" not in src
    assert onb_swarm.DEFAULT_REWRITER_MAX_TOKENS == 40
    assert sanitize_rewriter_output("", "orig clue") == ("orig clue", False)
    assert sanitize_rewriter_output("  A is next to B.\nExplanation", "orig") == (
        "A is next to B.",
        True,
    )
    long_text = " ".join(["word"] * 200)
    assert sanitize_rewriter_output(long_text, "orig") == ("orig", False)


def test_verifier_threshold_calibration_and_probability():
    cal = calibrate_verifier_threshold(
        [0.9, 0.95, 0.75, 0.99],
        [0.1, 0.2, 0.3, 0.8],
        max_false_alarm=0.05,
    )
    assert cal["false_alarm_rate"] <= 0.05
    assert cal["hard_negative_rejection"] == pytest.approx(0.75)
    assert cal["tau_flag"] == pytest.approx(0.75)
    assert p_yes_from_logits(0.0, 0.0) == pytest.approx(0.5)


def test_exact_mcnemar_known_values_and_artifact_table():
    s = exact_mcnemar_counts(36, 5)
    assert s["discordant_pairs"] == 41
    assert s["net_gain_A_minus_B"] == 31
    assert s["exact_two_sided_p"] == pytest.approx(7.84157236921601e-07)
    assert s["chi2_continuity_corrected"] == pytest.approx(21.951219512195124)
    assert exact_mcnemar_counts(17, 1)["exact_two_sided_p"] == pytest.approx(
        0.00014495849609375
    )
    assert exact_mcnemar_counts(14, 0)["exact_two_sided_p"] == pytest.approx(
        0.0001220703125
    )
    assert exact_mcnemar_counts(3, 1)["exact_two_sided_p"] == pytest.approx(0.625)

    paired = exact_mcnemar(
        [True, True, True, False, False],
        [True, False, False, True, False],
    )
    assert paired["discordant_pairs"] == 3
    assert paired["fixed_by_A"] == 2
    assert paired["regressed_by_A"] == 1
    assert paired["both_correct"] == 1
    assert paired["both_wrong"] == 1

    cases_path = (
        Path(__file__).resolve().parents[1]
        / "experiments"
        / "zebralogic_swarm"
        / "artifacts"
        / "swarm_zebralogic1000_modal.cases.jsonl"
    )
    rows = [
        json.loads(line)
        for line in cases_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    report = analyze_cases(rows, source_cases=str(cases_path))
    assert report["n_puzzles"] == 1000
    c31 = report["comparisons"]["arm3_vs_arm1"]["overall"]
    assert (c31["fixed_by_A"], c31["regressed_by_A"]) == (36, 5)
    assert c31["exact_two_sided_p"] == pytest.approx(7.84157236921601e-07)
    c31x = report["comparisons"]["arm3_vs_arm1"]["X-Large"]
    assert (c31x["fixed_by_A"], c31x["regressed_by_A"]) == (17, 1)
    assert c31x["exact_two_sided_p"] == pytest.approx(0.00014495849609375)
    c32 = report["comparisons"]["arm3_vs_arm2"]["overall"]
    assert (c32["fixed_by_A"], c32["regressed_by_A"]) == (27, 8)
    assert c32["exact_two_sided_p"] == pytest.approx(0.001878225477412343)
    c32x = report["comparisons"]["arm3_vs_arm2"]["X-Large"]
    assert (c32x["fixed_by_A"], c32x["regressed_by_A"]) == (14, 0)
    c21 = report["comparisons"]["arm2_vs_arm1"]["overall"]
    assert (c21["fixed_by_A"], c21["regressed_by_A"]) == (13, 1)
    assert c21["exact_two_sided_p"] == pytest.approx(0.0018310546875)
    c21x = report["comparisons"]["arm2_vs_arm1"]["X-Large"]
    assert (c21x["fixed_by_A"], c21x["regressed_by_A"]) == (3, 1)
    assert c21x["exact_two_sided_p"] == pytest.approx(0.625)


def test_zero_idle_drift_contract_and_fork_scope():
    logits = [[0.125, -2.5, 3.75], [0.0, 1.0, -1.0]]
    report = assert_idle_zero_drift(logits)
    assert report["idle_drift_zero"] is True
    assert report["drift_pct"] == 0.0
    assert report["max_abs_diff"] == 0.0
    assert report["bit_identical"] is True

    backend = IdlePassthroughBackend()
    out = backend.filter_logits(logits)
    assert out is logits
    with pytest.raises(RuntimeError):
        backend.activate()
        backend.filter_logits(logits)

    decision = idle_backend_decision("lora")
    assert decision.backend == "native"
    assert decision.downgraded is True
    fork = validate_swarm_fork_contract()
    assert fork["schema"] == "onb.fork.v2"
    assert fork["L_fork"] == 16
    assert fork["adapter_start_layer"] == 17
    assert fork["upper_layers_only"] is True


def test_onb_tool_grounding_and_sync_public_surface():
    header = _puzzle()
    init = _initial()
    tool = CallableSolverTool(_solver)
    outcome = tool.invoke({"header": header, "constraints_by_cid": init})
    assert outcome.schema == "onb.tool.v1"
    assert outcome.status == STATUS_UNIQUE_SAT
    assert outcome.ok is True
    assert outcome.blame_ids == ()
    assert outcome.facts_json["solution_table"]

    bad = tool.invoke(
        {
            "header": header,
            "constraints_by_cid": {
                **init,
                4: [{"op": "at_house_1_based", "a": "A", "k": 2}],
            },
        }
    )
    assert bad.status == STATUS_UNSAT
    assert bad.blame_ids == ("A is in house 1.",)

    grounding = ClueGroundingAdapter()
    batch = grounding.scatter(header.clues)
    assert batch.schema == "onb.grounding.v1"
    gate = grounding.sanity_gate(["rewritten"], header.clues, batch)
    assert gate.ok is True
    assert grounding.describe()["pass_through"] is True

    board = CluePheromoneBoard(max_hops=3)
    emit_role_span(
        TraceRecorder(schema="onb.trace.v2"),
        "fork",
        turn_id="sync-job",
        role="parser_a",
        round_index=0,
    )
    board.begin_puzzle("sync-job", [1, 2], initial_values={1: 1.0, 2: 0.0})
    board.deposit("sync-job", 1, -0.25)
    packet = export_board_packet(board, job_id="sync-job")
    assert packet["schema"] == "onb.sync.v1"
    assert len(packet["jobs"]) == 1
    target = CluePheromoneBoard(max_hops=3)
    result = import_board_packet(target, packet, require_signature=False)
    assert result["imported"]
    assert result["verification"]["signed"] is False
    assert target.governor.get_job("sync-job")["job_id"] == "sync-job"
