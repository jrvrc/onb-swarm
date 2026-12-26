"""CPU-only tests for escalation, oracle/schema repair, Byzantine demo,
trace replay viewer, and bench_stats."""

from __future__ import annotations

import copy
import hashlib
import html.parser
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


from onb_swarm.bench_stats import (  # noqa: E402
    format_bench_stats,
    summarize_escalation_runs,
    summarize_zebralogic,
)
from onb_swarm.byzantine_demo import (  # noqa: E402
    POISON_FACTS,
    TARGET_FACTS,
    run_demo,
)
from onb_swarm.escalation import (  # noqa: E402
    ESCALATION_REASONS,
    EscalationItem,
    EscalationPolicy,
    LocalTierBackend,
    RemoteHttpTierBackend,
    StageBatchedBackend,
    TierProposal,
    list_escalation_rows,
    matched_random_control,
    monotonic_rank_validator,
    run_escalation,
)
from onb_swarm.oracle import (  # noqa: E402
    OracleTool,
    Verdict,
    proposal_from_oracle,
)
from onb_swarm.pheromone import CluePheromoneBoard  # noqa: E402
from onb_swarm.schema_repair import (  # noqa: E402
    DEFAULT_BROKEN_POLICY,
    DEFAULT_VALID_POLICY,
    PolicyRepairOracle,
    apply_policy_patch,
    path_get,
)
from onb_swarm.trace_replay import (  # noqa: E402
    generate_sample_records,
    load_blackboard_sqlite,
    load_trace_file,
    render_replay_html,
    write_sample_trace,
)


# ---------------------------------------------------------------------------
# 1. EscalationPolicy
# ---------------------------------------------------------------------------


def _item(item_id: str, **kwargs) -> EscalationItem:
    kwargs.setdefault("state", {"c1": "bad", "c2": "bad", "lock": "locked"})
    kwargs.setdefault("blame_ids", ("c1", "c2"))
    kwargs.setdefault("locked_clues", ("lock",))
    kwargs.setdefault("budget_left", 100.0)
    return EscalationItem(item_id=item_id, **kwargs)


def test_escalation_three_tier_cascade_stage_batched_and_persisted():
    calls = {0: [], 1: [], 2: []}

    def tier0(items, tier):
        calls[0].append([i.item_id for i in items])
        out = []
        for item in items:
            if item.item_id == "easy":
                out.append(
                    TierProposal(
                        item_id=item.item_id,
                        patch={"c1": "good", "c2": "good"},
                        rank=3,
                        status="verified",
                        tokens=5,
                    )
                )
            else:
                out.append(
                    TierProposal(
                        item_id=item.item_id,
                        patch={"c1": "partial"},
                        rank=1,
                        status="unsat_after_repair",
                        escalation_reason="unsat_after_repair",
                        blame_ids=("c2",),
                        tool_feedback={"note": "tier0 partial"},
                        tokens=10,
                    )
                )
        return out

    def tier1(items, tier):
        calls[1].append([i.item_id for i in items])
        return [
            TierProposal(
                item_id=i.item_id,
                patch={"c2": "better"},
                rank=2,
                status="ambiguous",
                escalation_reason="ambiguous",
                blame_ids=("c2",),
                tokens=10,
            )
            for i in items
        ]

    def tier2(items, tier):
        calls[2].append([i.item_id for i in items])
        return [
            TierProposal(
                item_id=i.item_id,
                patch={"c2": "good"},
                rank=3,
                status="verified",
                tokens=7,
            )
            for i in items
        ]

    backends = [
        StageBatchedBackend(tier0, name="tier0"),
        StageBatchedBackend(tier1, name="tier1"),
        StageBatchedBackend(tier2, name="tier2"),
    ]
    board = CluePheromoneBoard(max_hops=8)
    res = run_escalation(
        [_item("easy"), _item("hard")],
        backends,
        policy=EscalationPolicy(default_budget=100.0),
        board=board,
    )
    assert calls[0] == [["easy", "hard"]]
    assert calls[1] == [["hard"]]
    assert calls[2] == [["hard"]]
    assert [s["tier"] for s in res["stages"]] == [0, 1, 2]
    assert all(s["live_models"] == 1 for s in res["stages"])
    assert [b.unload_calls for b in backends] == [1, 1, 1]
    assert res["escalation_counts"] == {"0": 1, "1": 1}
    assert res["total_escalations"] == 2

    easy = res["items"]["easy"]
    assert easy["tier"] == 0 and easy["status"] == "verified"
    assert len(easy["history"]) == 1
    hard = res["items"]["hard"]
    assert hard["tier"] == 2 and hard["status"] == "verified"
    assert hard["rank"] == 3.0
    assert hard["budget_left"] == pytest.approx(73.0)
    assert [h["rank"] for h in hard["history"]] == [1.0, 2.0, 3.0]
    assert hard["state"]["c1"] == "partial" and hard["state"]["c2"] == "good"
    assert hard["state"]["lock"] == "locked"

    rows = list_escalation_rows(board, item_id="hard")
    assert [r["tier"] for r in rows] == [0, 0, 1, 1, 2, 2]
    assert rows[-1]["status"] == "verified"
    assert rows[-1]["locked_clues"] == ("lock",)
    required_fields = {
        "tier",
        "escalation_reason",
        "blame_ids",
        "locked_clues",
        "tool_feedback",
        "attempt_hash",
        "budget_left",
    }
    for row in rows:
        assert required_fields <= set(row)


def test_escalation_early_exit_at_tier_zero():
    called = []

    def boom(*_args, **_kwargs):
        called.append("called")
        raise AssertionError("higher tier must not be invoked after Tier 0 verified")

    def tier0(items, tier):
        return [
            TierProposal(
                item_id=i.item_id,
                patch={"c1": "good", "c2": "good"},
                rank=3,
                status="verified",
            )
            for i in items
        ]

    res = run_escalation(
        [_item("a"), _item("b")],
        [
            StageBatchedBackend(tier0, name="tier0"),
            StageBatchedBackend(boom, name="tier1"),
            StageBatchedBackend(boom, name="tier2"),
        ],
    )
    assert called == []
    assert res["tiers_run"] == 1
    assert res["total_escalations"] == 0
    assert res["items"]["a"]["tier"] == 0
    assert res["items"]["a"]["status"] == "verified"
    assert res["items"]["b"]["status"] == "verified"


def test_escalation_blame_only_patching_preserves_locked_clues():
    def backend(items, tier):
        out = []
        for item in items:
            if item.item_id == "blame_only":
                out.append(
                    TierProposal(
                        item_id=item.item_id,
                        patch={"c1": "good", "c2": "good", "other": "hacked"},
                        rank=2,
                        status="unsat_after_repair",
                    )
                )
            else:
                out.append(
                    TierProposal(
                        item_id=item.item_id,
                        patch={"c1": "good", "lock": "hacked"},
                        rank=2,
                        status="verified",
                    )
                )
        return out

    res = run_escalation(
        [
            _item("blame_only", state={"c1": "bad", "c2": "bad", "other": "keep", "lock": "locked"}),
            _item("locked_tamper"),
        ],
        [StageBatchedBackend(backend)],
    )
    good = res["items"]["blame_only"]
    assert good["state"] == {"c1": "good", "c2": "good", "other": "keep", "lock": "locked"}
    assert "ignored_unblamed_ids" in good["tool_feedback"]
    assert good["tool_feedback"]["ignored_unblamed_ids"] == ["other"]
    bad = res["items"]["locked_tamper"]
    assert bad["state"]["lock"] == "locked"
    assert bad["state"]["c1"] == "bad"  # whole proposal vetoed
    assert bad["history"][0]["accepted"] is False
    assert bad["history"][0]["rollback"] is True
    assert bad["history"][0]["reason"] == "verifier_veto"
    assert bad["history"][0]["locked_violations"] == ["lock"]


def test_escalation_rollback_when_tier1_regresses():
    def tier0(items, tier):
        return [
            TierProposal(
                item_id=i.item_id,
                patch={"c1": "good", "c2": "good"},
                rank=2,
                status="unsat_after_repair",
                escalation_reason="unsat_after_repair",
            )
            for i in items
        ]

    def tier1(items, tier):
        return [
            TierProposal(
                item_id=i.item_id,
                patch={"c1": "worse"},
                rank=0,
                status="verified",
            )
            for i in items
        ]

    board = CluePheromoneBoard(max_hops=8)
    res = run_escalation(
        [_item("x")],
        [StageBatchedBackend(tier0), StageBatchedBackend(tier1)],
        board=board,
    )
    item = res["items"]["x"]
    assert item["rank"] == 2.0
    assert item["verified"] is False
    assert item["state"]["c1"] == "good"
    assert item["history"][0]["accepted"] is True
    assert item["history"][1]["accepted"] is False
    assert item["history"][1]["rollback"] is True
    assert item["history"][1]["reason"] == "rollback_on_regress"
    current = board.governor.current_facts("x")
    assert current["rank"] == 2.0 and current["state"]["c1"] == "good"
    assert res["total_rollbacks"] == 1


def test_escalation_duplicate_attempt_hash_loop_protection():
    tier_calls = []

    def tier0(items, tier):
        tier_calls.append(0)
        return [
            TierProposal(
                item_id=i.item_id,
                patch={"c1": "good"},
                rank=1,
                status="unsat_after_repair",
                attempt_hash="same-hash",
            )
            for i in items
        ]

    def tier1(items, tier):
        tier_calls.append(1)
        return [
            TierProposal(
                item_id=i.item_id,
                patch={"c1": "good-again"},
                rank=2,
                status="verified",
                attempt_hash="same-hash",
            )
            for i in items
        ]

    def tier2(items, tier):
        tier_calls.append(2)
        return [TierProposal(item_id=i.item_id, rank=3, status="verified") for i in items]

    res = run_escalation(
        [_item("loop")],
        [
            StageBatchedBackend(tier0),
            StageBatchedBackend(tier1),
            StageBatchedBackend(tier2),
        ],
    )
    item = res["items"]["loop"]
    assert tier_calls == [0, 1]
    assert item["status"] == "thrash_detected"
    assert item["tier"] == 1
    assert item["rank"] == 1.0
    assert item["state"]["c1"] == "good"
    assert item["history"][-1]["duplicate"] is True
    assert item["history"][-1]["reason"] == "thrash_detected"
    assert item["attempts"][-1]["status"] == "duplicate_rejected"


def test_escalation_matched_rate_random_control_and_backend_protocols():
    def make_items(n=6):
        return [_item(f"i{i:02d}") for i in range(n)]

    def tier0(items, tier):
        return [
            TierProposal(
                item_id=i.item_id,
                patch={"c1": "good"},
                rank=1,
                status="unsat_after_repair",
            )
            for i in items
        ]

    def tier1(items, tier):
        return [
            TierProposal(
                item_id=i.item_id,
                patch={"c2": "good"},
                rank=3,
                status="verified",
            )
            for i in items
        ]

    target = run_escalation(
        make_items(),
        [StageBatchedBackend(tier0), StageBatchedBackend(tier1)],
    )
    assert target["total_escalations"] == 6
    assert target["escalation_counts"] == {"0": 6}

    # Matched-count random control copies the targeted escalation count.
    control = matched_random_control(
        make_items(),
        [StageBatchedBackend(tier0), StageBatchedBackend(tier1)],
        target_result=target,
        seed=7,
    )
    assert control["total_escalations"] == target["total_escalations"]
    assert control["policy"]["mode"] == "random_escalation"
    assert control["policy"]["matched_escalation_counts"] == [6]

    # Explicit matched-rate subset is deterministic and actually random-subset.
    r1 = run_escalation(
        make_items(),
        [StageBatchedBackend(tier0), StageBatchedBackend(tier1)],
        policy=EscalationPolicy(
            mode="random_escalation",
            matched_escalation_counts=(2,),
            random_seed=11,
        ),
    )
    r2 = run_escalation(
        make_items(),
        [LocalTierBackend(lambda item, tier: TierProposal(item_id=item.item_id, patch={"c1": "good"}, rank=1, status="unsat_after_repair") if tier == 0 else TierProposal(item_id=item.item_id, patch={"c2": "good"}, rank=3, status="verified")),
         LocalTierBackend(lambda item, tier: TierProposal(item_id=item.item_id, patch={"c2": "good"}, rank=3, status="verified"))],
        policy=EscalationPolicy(
            mode="random_escalation",
            matched_escalation_counts=(2,),
            random_seed=11,
        ),
    )
    assert r1["total_escalations"] == 2
    chosen1 = sorted(i for i, v in r1["items"].items() if v["tier"] >= 1)
    chosen2 = sorted(i for i, v in r2["items"].items() if v["tier"] >= 1)
    assert len(chosen1) == 2
    assert chosen1 == chosen2
    assert any(v["status"] == "stopped_not_escalated" for v in r1["items"].values())

    r3 = run_escalation(
        make_items(),
        [StageBatchedBackend(tier0), StageBatchedBackend(tier1)],
        policy=EscalationPolicy(mode="random_escalation", random_rate=0.5, random_seed=5),
    )
    assert r3["total_escalations"] == 3

    # Remote HTTP stub: injectable transport, zero network.
    captured = []

    def transport(request):
        captured.append(request)
        return {
            "proposals": [
                {
                    "item_id": item["item_id"],
                    "patch": {"c1": "remote-good", "c2": "remote-good"},
                    "rank": 3,
                    "status": "verified",
                    "tokens": 4,
                }
                for item in request["body"]["items"]
            ]
        }

    backend = RemoteHttpTierBackend("http://stub.invalid/tier", transport=transport)
    remote_res = run_escalation([_item("remote")], [backend])
    assert len(captured) == 1
    body = captured[0]["body"]
    assert body["schema"] == "onb.escalation.v1" and body["tier"] == 0
    payload_keys = set(body["items"][0])
    assert {
        "tier",
        "escalation_reason",
        "blame_ids",
        "locked_clues",
        "tool_feedback",
        "attempt_hash",
        "budget_left",
    } <= payload_keys
    assert remote_res["items"]["remote"]["verified"] is True
    assert remote_res["items"]["remote"]["state"]["c1"] == "remote-good"


def test_escalation_budget_exhaustion_and_oracle_reason_enum():
    assert ESCALATION_REASONS == {
        "unsat_after_repair",
        "parse_fail",
        "ambiguous",
        "ab_disagreement",
        "verifier_veto",
        "thrash_detected",
    }

    def tier0(items, tier):
        return [
            TierProposal(
                item_id=i.item_id,
                patch={"c1": "good"},
                rank=1,
                status="unsat_after_repair",
                tokens=10,
            )
            for i in items
        ]

    called = []

    def tier1(items, tier):
        called.append(True)
        return [TierProposal(item_id=i.item_id, rank=2, status="verified") for i in items]

    res = run_escalation(
        [_item("budget", budget_left=5.0)],
        [StageBatchedBackend(tier0), StageBatchedBackend(tier1)],
    )
    assert called == []
    item = res["items"]["budget"]
    assert item["status"] == "budget_exhausted"
    assert item["budget_left"] == 0.0
    assert item["verified"] is False
    assert monotonic_rank_validator({"rank": 1, "verified": False}, {"rank": 2, "verified": True}) is False
    assert monotonic_rank_validator({"rank": 2, "verified": True}, {"rank": 2, "verified": False}) is True


# ---------------------------------------------------------------------------
# 2. Generic Oracle + JSON policy/schema repair
# ---------------------------------------------------------------------------


def test_oracle_protocol_tool_adapter_and_schema_repair_oracle():
    oracle = PolicyRepairOracle()
    valid = oracle.check(DEFAULT_VALID_POLICY)
    broken = oracle.check(DEFAULT_BROKEN_POLICY)
    assert isinstance(valid, Verdict)
    assert valid.status == "verified" and valid.ok is True
    assert valid.rank == len(oracle.rules)
    assert valid.blame_ids == ()
    assert broken.status == "unsat_after_repair" and broken.ok is False
    assert broken.rank == 4.0
    assert set(broken.blame_ids) == {
        "service.replicas",
        "service.timeout_ms",
        "limits.max_batch",
        "security.require_tls",
        "retry.attempts",
    }
    for item in broken.feedback["failures"]:
        assert item["rule_id"] in broken.blame_ids

    tool = OracleTool(oracle)
    outcome = tool.invoke({"state": DEFAULT_BROKEN_POLICY})
    assert outcome.schema == "onb.tool.v1"
    assert outcome.status == "unsat_after_repair" and outcome.ok is False
    assert outcome.blame_ids == broken.blame_ids
    assert outcome.facts_json["rank"] == 4.0
    assert tool.invoke({"state": DEFAULT_VALID_POLICY}).ok is True

    # Oracle proposal wrapper feeds the same escalation contract.
    proposal = proposal_from_oracle(
        "cfg", apply_policy_patch(DEFAULT_BROKEN_POLICY, {"service.replicas": 3}), oracle
    )
    assert proposal.item_id == "cfg"
    assert proposal.rank == 5.0
    assert proposal.status == "unsat_after_repair"
    assert proposal.escalation_reason == "unsat_after_repair"


def test_schema_repair_runs_through_blackboard_rollback_and_escalation():
    oracle = PolicyRepairOracle()
    initial = oracle.check(DEFAULT_BROKEN_POLICY)
    patches = (
        {"service.replicas": 3, "service.timeout_ms": 1500},
        {"limits.max_batch": 8},
        {"security.require_tls": True, "retry.attempts": 2},
    )
    locked = ("service.name", "limits.max_tokens", "security.allowed_origins", "retry.backoff_ms")

    def make_backend(tier):
        def batch(items, batch_tier):
            out = []
            for item in items:
                candidate = apply_policy_patch(item.state, patches[tier])
                out.append(proposal_from_oracle(item.item_id, candidate, oracle, tokens=5))
            return out

        return StageBatchedBackend(batch, name=f"scripted-{tier}")

    board = CluePheromoneBoard(max_hops=8)
    item = EscalationItem(
        item_id="policy-1",
        state=copy.deepcopy(DEFAULT_BROKEN_POLICY),
        rank=initial.rank,
        blame_ids=initial.blame_ids,
        locked_clues=locked,
        budget_left=100.0,
    )
    res = run_escalation(
        [item],
        [make_backend(0), make_backend(1), make_backend(2)],
        board=board,
    )
    out = res["items"]["policy-1"]
    assert out["status"] == "verified" and out["verified"] is True
    assert out["tier"] == 2 and out["rank"] == len(oracle.rules)
    assert out["state"] == DEFAULT_VALID_POLICY
    for dotted in locked:
        path = tuple(dotted.split("."))
        assert path_get(out["state"], path) == path_get(DEFAULT_VALID_POLICY, path)
    rows = list_escalation_rows(board, item_id="policy-1")
    assert rows[-1]["status"] == "verified"
    assert rows[-1]["tool_feedback"]["passed"] == len(oracle.rules)
    assert oracle.check(out["state"]).ok is True


# ---------------------------------------------------------------------------
# 3. Simulated CPU Byzantine / poisoned peer demo
# ---------------------------------------------------------------------------


def test_byzantine_demo_collapse_vs_guarded_preservation():
    summary = run_demo(rounds=4)
    assert summary["simulated"] is True
    assert summary["gpu_used"] is False
    assert summary["network_used"] is False
    assert len(summary["peers"]) == 4
    assert summary["left_initial_accuracy"] == 1.0
    assert summary["left_final_accuracy"] == 0.0
    assert summary["right_initial_accuracy"] == 1.0
    assert summary["right_final_accuracy"] == 1.0
    assert summary["left_final_correct"] == 0
    assert summary["right_final_correct"] == len(TARGET_FACTS)
    assert summary["quarantine_totals"] == {
        "signature_invalid": 1,
        "sanity_gate": 1,
        "rollback_on_regress": 2,
    }
    assert summary["quarantine_total"] == 4
    corrupt = [p for p in summary["peers"] if p["role"] == "corrupted"]
    assert len(corrupt) == 1
    assert corrupt[0]["quarantined"] == 4
    assert corrupt[0]["accepted_right"] == 0
    healthy = [p for p in summary["peers"] if p["role"] == "healthy"]
    assert all(p["accepted_right"] == 4 and p["quarantined"] == 0 for p in healthy)
    assert summary["guarded_final_facts"] == TARGET_FACTS
    statuses = [a["status"] for a in summary["guarded_attempts"]]
    assert "quarantined_signature_invalid" in statuses
    assert "quarantined_sanity_gate" in statuses
    assert "quarantined_rollback_on_regress" in statuses


# ---------------------------------------------------------------------------
# 4. HTML trace replay viewer
# ---------------------------------------------------------------------------


def test_trace_replay_loader_sample_and_sqlite_blackboard(tmp_path):
    sample_path = write_sample_trace(tmp_path / "sample_trace.jsonl")
    events = load_trace_file(sample_path)
    kinds = {e["kind"] for e in events}
    assert {"proposal", "disagreement", "verifier_veto", "rollback", "escalation"} <= kinds
    assert any(e["rollback_on_regress"] for e in events)
    assert any(
        e["kind"] == "escalation" and e["tier_from"] == 0 and e["tier_to"] == 1
        for e in events
    )
    assert any("cid:1" in e["blame_ids"] for e in events)

    html_text = render_replay_html(events, title="Trace Replay <Test>")
    assert html_text.startswith("<!DOCTYPE html>")
    assert html_text.rstrip().endswith("</html>")
    assert "<script id=\"replay-data\"" in html_text
    assert "Role proposals &amp; disagreements" in html_text
    assert "rollback_on_regress saves" in html_text
    assert "Tier 0" in html_text and "Tier 2" in html_text
    assert "&lt;Test&gt;" in html_text

    # Existing SQLite blackboard can be read out of the box.
    bb = REPO_ROOT / "experiments" / "folio_loop" / "artifacts" / "blackboard.sqlite"
    bb_events = load_blackboard_sqlite(bb)
    assert len(bb_events) >= 100
    bb_html = render_replay_html(bb_events)
    assert "<!DOCTYPE html>" in bb_html and "events" in bb_html

    # External JS/CDN absence.
    assert 'src="http' not in html_text
    assert 'href="http' not in html_text


def test_trace_replay_xss_escaping_and_valid_html():
    events = [
        {
            "turn_id": "<b>item</b>",
            "round": 0,
            "role": "<script>role()</script>",
            "kind": "proposal",
            "summary": "<script>alert('xss')</script> & <img src=x onerror=1>",
            "details": {"x": "<svg onload=1>"},
            "blame_ids": ["<script>evil()</script>"],
            "tool_feedback": {"path": "<img src=y onerror=2>"},
            "status": "rejected",
            "reason": "<b>reason</b>",
            "rollback": False,
            "rollback_on_regress": False,
            "verifier_veto": False,
            "tier": None,
            "tier_from": None,
            "tier_to": None,
            "escalation_reason": None,
        }
    ]
    html_text = render_replay_html(events)
    assert "<script>alert('xss')</script>" not in html_text
    assert "<img src=x onerror=1>" not in html_text
    assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in html_text
    assert "&lt;img src=x onerror=1&gt;" in html_text
    assert "<b>item</b>" not in html_text
    assert "&lt;b&gt;item&lt;/b&gt;" in html_text
    # Embedded JSON also cannot break out of <script>.
    assert "\\u003cscript\\u003ealert" in html_text

    parser = html.parser.HTMLParser()
    parser.feed(html_text)
    parser.close()
    assert html_text.lower().count("<script") == html_text.lower().count("</script>")


# ---------------------------------------------------------------------------
# 5. bench_stats summary helper / CLI
# ---------------------------------------------------------------------------


def test_bench_stats_reproduces_saved_zebralogic_numbers_without_mutation():
    cases = (
        REPO_ROOT
        / "experiments"
        / "zebralogic_swarm"
        / "artifacts"
        / "swarm_zebralogic1000_modal.cases.jsonl"
    )
    before_hash = hashlib.sha256(cases.read_bytes()).hexdigest()
    summary = summarize_zebralogic(cases)
    after_hash = hashlib.sha256(cases.read_bytes()).hexdigest()
    assert before_hash == after_hash

    assert summary["arms"]["single"]["correct"] == 886
    assert summary["arms"]["matched_best_of_n"]["correct"] == 898
    assert summary["arms"]["swarm"]["correct"] == 917
    assert summary["arms"]["single"]["full_run_tokens_per_item"] == pytest.approx(221.408)
    assert summary["arms"]["matched_best_of_n"]["extra_tokens_per_item"] == pytest.approx(36.211)
    assert summary["arms"]["swarm"]["extra_tokens_per_item"] == pytest.approx(36.214)
    assert summary["rollback_saves"] == 67
    assert summary["rollback_rounds"] == 152

    xl = summary["X-Large"]["comparisons"]["swarm_vs_best_of_n"]
    assert (xl["fixed"], xl["regressed"]) == (14, 0)
    assert xl["exact_two_sided_p"] == pytest.approx(0.0001220703125)
    assert summary["comparisons"]["swarm_vs_best_of_n"]["fixed"] == 27
    assert summary["comparisons"]["swarm_vs_best_of_n"]["regressed"] == 8

    text = format_bench_stats(summary)
    assert "886/1000" in text and "898/1000" in text and "917/1000" in text
    assert "14 / 0" in text
    assert "0.00012207" in text
    assert "Rollback saves" in text and "67" in text
    assert "full_run_tok/item" in text
    assert "extra_tok/item" in text
    assert "extra_tok/spend_item" in text
    assert "Mean tokens/item" not in text


def test_bench_stats_token_numerator_and_denominator_share_scope_and_metric():
    cases = (
        REPO_ROOT
        / "experiments"
        / "zebralogic_swarm"
        / "artifacts"
        / "swarm_zebralogic1000_modal.cases.jsonl"
    )
    summary = summarize_zebralogic(cases)
    overall_n = summary["n_items"]
    assert overall_n == 1000

    for scope_name, scope, expected_n in (
        ("overall", summary, 1000),
        ("X-Large", summary["X-Large"], 200),
    ):
        assert scope["n_items"] == expected_n
        for arm_name, arm in scope["arms"].items():
            assert arm["n"] == expected_n
            # The old ambiguous generic field must not come back for Zebra arms.
            assert "mean_tokens_per_item" not in arm, (scope_name, arm_name)
            full_total = arm["full_run_tokens_total"]
            full_per_item = arm["full_run_tokens_per_item"]
            if full_per_item is not None:
                assert arm["full_run_denominator_n"] == expected_n
                assert full_total is not None
                assert full_total / arm["full_run_denominator_n"] == pytest.approx(
                    full_per_item
                )
            if arm_name in ("matched_best_of_n", "swarm"):
                assert full_per_item is None or arm["full_run_denominator_n"] == expected_n
                assert arm["extra_denominator_n"] == expected_n
                assert arm["extra_tokens_total"] / arm["extra_denominator_n"] == pytest.approx(
                    arm["extra_tokens_per_item"]
                )
                assert arm["extra_spending_items_n"] is not None
                assert 0 < arm["extra_spending_items_n"] <= expected_n
                assert (
                    arm["extra_tokens_total"] / arm["extra_spending_items_n"]
                    == pytest.approx(arm["extra_tokens_per_spending_item"])
                )
                # Incremental tokens must never equal the full-run saved total.
                if full_per_item is not None:
                    assert arm["extra_tokens_per_item"] != pytest.approx(
                        full_per_item
                    )

    # Overall full-run totals are reconstructible from saved artifact fields:
    # saved initial Parser-A base (221,408 - 11,194 = 210,214) + extra tokens.
    assert summary["token_accounting"]["saved_generated_tokens_total"] == pytest.approx(221408)
    assert summary["token_accounting"]["saved_repair_generated_tokens"] == pytest.approx(11194)
    assert summary["token_accounting"][
        "saved_initial_parser_a_base_tokens_total"
    ] == pytest.approx(210214)
    assert summary["arms"]["single"]["full_run_tokens_total"] == pytest.approx(221408)
    assert summary["arms"]["matched_best_of_n"]["full_run_tokens_total"] == pytest.approx(
        210214 + 36211
    )
    assert summary["arms"]["matched_best_of_n"]["full_run_tokens_per_item"] == pytest.approx(
        246.425
    )
    assert summary["arms"]["swarm"]["full_run_tokens_total"] == pytest.approx(
        210214 + 36214
    )
    assert summary["arms"]["swarm"]["full_run_tokens_per_item"] == pytest.approx(246.428)
    assert summary["arms"]["matched_best_of_n"]["extra_spending_items_n"] == 109
    assert summary["arms"]["matched_best_of_n"]["extra_tokens_per_spending_item"] == pytest.approx(
        36211 / 109
    )
    assert summary["arms"]["swarm"]["extra_spending_items_n"] == 211
    assert summary["arms"]["swarm"]["extra_tokens_per_spending_item"] == pytest.approx(
        36214 / 211
    )

    # Subset: Arm 2/3 full-run totals are NOT fabricated from an unknown base;
    # incremental tokens divide by X-Large n=200 or by spending n=61/89 only.
    xl = summary["X-Large"]
    assert xl["arms"]["single"]["full_run_tokens_per_item"] == pytest.approx(439.100)
    assert xl["arms"]["matched_best_of_n"]["full_run_tokens_per_item"] is None
    assert xl["arms"]["swarm"]["full_run_tokens_per_item"] is None
    assert xl["arms"]["matched_best_of_n"]["extra_tokens_per_item"] == pytest.approx(126.075)
    assert xl["arms"]["matched_best_of_n"]["extra_spending_items_n"] == 61
    assert xl["arms"]["matched_best_of_n"]["extra_tokens_per_spending_item"] == pytest.approx(
        25215 / 61
    )
    assert xl["arms"]["swarm"]["extra_tokens_per_item"] == pytest.approx(112.345)
    assert xl["arms"]["swarm"]["extra_spending_items_n"] == 89
    assert xl["arms"]["swarm"]["extra_tokens_per_spending_item"] == pytest.approx(
        22469 / 89
    )

    text = format_bench_stats(summary)
    lines = text.splitlines()
    swarm_line = next(line for line in lines if line.startswith("Swarm"))
    best_of_n_line = next(line for line in lines if line.startswith("Matched-Token best-of-N"))
    # Clearly labelled columns show full-run total vs incremental extra tokens.
    assert "246.425" in best_of_n_line and "36.211" in best_of_n_line and "332.211" in best_of_n_line
    assert "246.428" in swarm_line and "36.214" in swarm_line and "171.630" in swarm_line
    assert "n/a" in text  # X-Large Arm 2/3 full-run base split unavailable


def test_bench_stats_optional_escalation_vs_random_comparison():
    target = [
        {"item_id": "a", "correct": True, "tokens": 10, "rollback_saves": 1},
        {"item_id": "b", "correct": True, "tokens": 14, "rollback_saves": 0},
        {"item_id": "c", "correct": False, "tokens": 18, "rollback_saves": 1},
    ]
    random = [
        {"item_id": "a", "correct": False, "tokens": 8, "rollback_saves": 0},
        {"item_id": "b", "correct": True, "tokens": 12, "rollback_saves": 1},
        {"item_id": "c", "correct": False, "tokens": 16, "rollback_saves": 0},
    ]
    summary = summarize_escalation_runs(target, random)
    assert summary["arms"]["escalation"]["correct"] == 2
    assert summary["arms"]["random_escalation"]["correct"] == 1
    assert summary["comparison"]["fixed"] == 1
    assert summary["comparison"]["regressed"] == 0
    assert summary["comparison"]["p_value"] == pytest.approx(1.0)
    assert summary["arms"]["escalation"]["mean_tokens_per_item"] == pytest.approx(14.0)
    assert summary["arms"]["escalation"]["rollback_saves"] == 2
    assert summary["arms"]["random_escalation"]["rollback_saves"] == 1
    text = format_bench_stats(summary)
    assert "Escalation vs Random Escalation" in text
    assert "1 / 0" in text
