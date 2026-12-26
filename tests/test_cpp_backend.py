"""CPU-only tests for the zero-dependency C++ server backend and GBNF helper."""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from onb_swarm.cpp_backend import (  # noqa: E402
    CppServerBackend,
    CppServerError,
    CppServerHTTPError,
    CppServerTimeout,
)
from onb_swarm.escalation import (  # noqa: E402
    EscalationItem,
    EscalationPolicy,
    TierBackend,
    list_escalation_rows,
    run_escalation,
)
from onb_swarm.gbnf import (  # noqa: E402
    build_zebralogic_gbnf,
    build_zebralogic_single_clue_gbnf,
    gbnf_escape,
    gbnf_json_string_literal,
    gbnf_literal,
)
from onb_swarm.pheromone import CluePheromoneBoard  # noqa: E402


class _MockState:
    def __init__(self) -> None:
        self.health: Dict[str, Any] = {
            "status": "ok",
            "service": "onb-server",
            "onb_spec_version": "ONB-0.1.0",
            "model_loaded": True,
        }
        self.requests: List[Dict[str, Any]] = []
        self.next_response: Dict[str, Any] = {}
        self.force_status: int = 200


class _MockHandler(BaseHTTPRequestHandler):
    server_version = "mock-onb-server/1.0"

    @property
    def state(self) -> _MockState:
        return self.server.mock_state  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        return

    def _send(self, status: int, payload: Dict[str, Any]) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        self.state.requests.append({"method": "GET", "path": self.path})
        if self.path == "/health":
            self._send(200, dict(self.state.health))
            return
        self._send(404, {"status": "error", "error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        body = json.loads(raw.decode("utf-8"))
        self.state.requests.append(
            {"method": "POST", "path": self.path, "body": body}
        )
        if self.path != "/v1/onb/generate":
            self._send(404, {"status": "error", "error": "not found"})
            return
        prompt = str(body.get("prompt", ""))
        if prompt == "sleep":
            time.sleep(0.35)
        if self.state.force_status != 200:
            self._send(
                self.state.force_status,
                {"mode": body.get("mode", "idle"), "status": "error", "error": "boom"},
            )
            return
        if prompt == "bad400":
            self._send(400, {"status": "error", "error": "bad field"})
            return
        if prompt == "bad500":
            self._send(500, {"status": "error", "error": "runtime failure"})
            return
        if prompt == "override":
            self._send(
                200,
                {
                    "mode": "active",
                    "status": "security_override",
                    "text": "should be cleared",
                    "tokens_generated": 0,
                    "token_ids": [],
                    "probe_score": 0.75,
                    "probe_ran": True,
                    "callback_detached_for_decode": True,
                    "prefill_ms": 12.5,
                    "decode_ms": 0.0,
                    "tok_per_s": 0.0,
                    "cartridge": body.get("cartridge", ""),
                    "prefill_mode": "two_pass_off",
                    "final_token_reevaluated": False,
                },
            )
            return
        if self.state.next_response:
            self._send(200, dict(self.state.next_response))
            return
        self._send(
            200,
            {
                "mode": body.get("mode", "idle"),
                "status": "ok",
                "text": "2",
                "tokens_generated": 1,
                "token_ids": [20],
                "probe_score": 0.0,
                "callback_detached_for_decode": True,
                "prefill_ms": 10.0,
                "decode_ms": 0.5,
                "tok_per_s": 2000.0,
                "cartridge": body.get("cartridge", ""),
                "prefill_mode": "two_pass_off",
                "probe_ran": False,
                "final_token_reevaluated": True,
            },
        )


@pytest.fixture()
def mock_server():
    state = _MockState()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    httpd.mock_state = state  # type: ignore[attr-defined]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address[:2]
    try:
        yield f"http://{host}:{port}", state
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2.0)


def test_health_check(mock_server):
    base_url, state = mock_server
    backend = CppServerBackend(base_url, timeout=5.0)
    health = backend.health()
    assert health["status"] == "ok"
    assert health["service"] == "onb-server"
    assert health["onb_spec_version"] == "ONB-0.1.0"
    assert health["model_loaded"] is True
    assert state.requests == [{"method": "GET", "path": "/health"}]


def test_idle_round_trip_and_payload_shape(mock_server):
    base_url, state = mock_server
    backend = CppServerBackend(base_url, timeout=5.0)
    result = backend.idle("What is 2+2?", max_tokens=8, temperature=0.0, seed=7)
    assert result["status"] == "ok"
    assert result["text"] == "2"
    assert result["tokens_generated"] == 1
    assert result["callback_detached_for_decode"] is True
    request = state.requests[-1]
    assert request["method"] == "POST" and request["path"] == "/v1/onb/generate"
    assert request["body"]["mode"] == "idle"
    assert request["body"]["prompt"] == "What is 2+2?"
    assert request["body"]["max_tokens"] == 8
    assert request["body"]["temperature"] == 0.0
    assert request["body"]["seed"] == 7
    assert "top_logprobs" not in request["body"]
    assert "target_token_ids" not in request["body"]
    assert "target_tokens" not in request["body"]


def test_logprobs_forwarding_and_result_passthrough(mock_server):
    base_url, state = mock_server
    state.next_response = {
        "mode": "active",
        "status": "ok",
        "text": "NO",
        "tokens_generated": 1,
        "token_ids": [8996],
        "first_token_logprobs": {
            "log_softmax_logsumexp": 26.5,
            "argmax_token_id": 8996,
            "top_logprobs": [
                {
                    "token_id": 8996,
                    "token": "NO",
                    "logit": 12.4,
                    "logprob": -14.1,
                    "probability": 7e-7,
                }
            ],
            "target_logprobs": [
                {
                    "token_id": 14004,
                    "token": "YES",
                    "logit": 16.2,
                    "logprob": -10.3,
                    "probability": 3e-5,
                },
                {
                    "token_id": 8996,
                    "token": "NO",
                    "logit": 12.4,
                    "logprob": -14.1,
                    "probability": 7e-7,
                },
            ],
        },
    }
    backend = CppServerBackend(
        base_url,
        timeout=5.0,
        top_logprobs=5,
        target_token_ids=[14004, 8996],
        target_tokens=["YES", "NO"],
    )
    result = backend.active(
        "Verify clue",
        cartridge="verifier",
        gbnf='root ::= "YES" | "NO"',
        max_tokens=1,
        top_logprobs=7,
        target_token_ids=[14004],
        target_tokens=["YES"],
    )
    body = state.requests[-1]["body"]
    assert body["top_logprobs"] == 7
    assert body["target_token_ids"] == [14004]
    assert body["target_tokens"] == ["YES"]
    assert result["first_token_logprobs"]["target_logprobs"][0]["token"] == "YES"
    assert result["first_token_logprobs"]["target_logprobs"][1]["logprob"] == pytest.approx(-14.1)

    # Constructor defaults are forwarded when per-call kwargs are omitted.
    backend.generate("Verify again")
    body2 = state.requests[-1]["body"]
    assert body2["top_logprobs"] == 5
    assert body2["target_token_ids"] == [14004, 8996]
    assert body2["target_tokens"] == ["YES", "NO"]


def test_active_round_trip_and_gbnf_forwarding(mock_server):
    base_url, state = mock_server
    backend = CppServerBackend(base_url, timeout=5.0)
    grammar = build_zebralogic_gbnf(["red", "blue"], 3)
    result = backend.generate(
        "Translate clue [1]",
        mode="active",
        cartridge="parser_a",
        gbnf=grammar,
        max_tokens=96,
        temperature=0.0,
        seed=42,
    )
    assert result["status"] == "ok"
    assert result["mode"] == "active"
    body = state.requests[-1]["body"]
    assert body["mode"] == "active"
    assert body["cartridge"] == "parser_a"
    assert body["gbnf"] == grammar
    assert body["max_tokens"] == 96
    assert body["temperature"] == 0.0
    assert body["seed"] == 42


def test_security_override_returns_zero_tokens_and_metadata(mock_server):
    base_url, state = mock_server
    backend = CppServerBackend(base_url, timeout=5.0)
    result = backend.active(
        "override",
        cartridge="safety_probe",
        gbnf="root ::= \"YES\" | \"NO\"",
    )
    assert result["status"] == "security_override"
    assert result["tokens_generated"] == 0
    assert result["text"] == ""
    assert result["token_ids"] == []
    assert result["probe_ran"] is True
    assert result["probe_score"] == pytest.approx(0.75)
    assert result["callback_detached_for_decode"] is True
    assert result["prefill_mode"] == "two_pass_off"


def test_http_400_and_500_errors(mock_server):
    base_url, _state = mock_server
    backend = CppServerBackend(base_url, timeout=5.0)
    with pytest.raises(CppServerHTTPError) as exc400:
        backend.idle("bad400")
    assert exc400.value.status_code == 400
    assert "bad field" in str(exc400.value)
    assert isinstance(exc400.value, CppServerError)

    with pytest.raises(CppServerHTTPError) as exc500:
        backend.idle("bad500")
    assert exc500.value.status_code == 500
    assert "runtime failure" in str(exc500.value)


def test_timeout_error(mock_server):
    base_url, _state = mock_server
    backend = CppServerBackend(base_url, timeout=0.05)
    with pytest.raises(CppServerTimeout):
        backend.idle("sleep")


def test_tier_backend_protocol_and_escalation_policy(mock_server):
    base_url, state = mock_server
    backend = CppServerBackend(
        base_url,
        timeout=5.0,
        name="cpp_tier",
        proposal_mode="active",
        proposal_cartridge="parser_b",
        proposal_gbnf='root ::= "yes" | "no"',
    )
    assert isinstance(backend, TierBackend)
    assert backend.name == "cpp_tier"

    # Scripted mock response: a valid TierProposal JSON in server text.
    state.next_response = {
        "mode": "active",
        "status": "ok",
        "text": json.dumps(
            {
                "status": "verified",
                "patch": {"c1": "good"},
                "rank": 3,
                "tool_feedback": {"note": "patched"},
            }
        ),
        "tokens_generated": 7,
        "token_ids": [1, 2],
        "callback_detached_for_decode": True,
        "prefill_ms": 1.0,
        "decode_ms": 2.0,
        "tok_per_s": 3500.0,
        "cartridge": "parser_b",
        "prefill_mode": "two_pass_off",
        "probe_ran": False,
    }
    item = EscalationItem(
        item_id="p1",
        state={"c1": "bad", "c2": "locked", "prompt": "repair c1"},
        blame_ids=("c1",),
        locked_clues=("c2",),
        budget_left=100.0,
    )
    board = CluePheromoneBoard(max_hops=4)
    result = run_escalation(
        [item],
        [backend],
        policy=EscalationPolicy(default_budget=100.0),
        board=board,
    )
    assert result["items"]["p1"]["status"] == "verified"
    assert result["items"]["p1"]["state"]["c1"] == "good"
    assert result["items"]["p1"]["state"]["c2"] == "locked"
    assert result["items"]["p1"]["budget_left"] == pytest.approx(93.0)
    assert result["total_escalations"] == 0
    assert result["stages"][0]["backend"] == "cpp_tier"
    body = state.requests[-1]["body"]
    assert body["mode"] == "active"
    assert body["cartridge"] == "parser_b"
    assert body["gbnf"] == 'root ::= "yes" | "no"'
    rows = list_escalation_rows(board, item_id="p1")
    assert rows[-1]["status"] == "verified"

    # Security override maps to verifier_veto with zero tokens.
    state.next_response = {
        "mode": "active",
        "status": "security_override",
        "text": "",
        "tokens_generated": 0,
        "probe_score": 0.99,
        "probe_ran": True,
        "callback_detached_for_decode": True,
    }
    proposals = backend.propose_batch([item], tier=1)
    assert len(proposals) == 1
    prop = proposals[0]
    assert prop.status == "verifier_veto"
    assert prop.escalation_reason == "verifier_veto"
    assert prop.tokens == 0.0
    assert prop.tool_feedback["probe_score"] == pytest.approx(0.99)


def test_propose_batch_http_error_becomes_parse_fail(mock_server):
    base_url, state = mock_server
    state.force_status = 500
    backend = CppServerBackend(base_url, timeout=5.0)
    item = EscalationItem(item_id="x", state={"prompt": "hello"}, budget_left=10.0)
    proposals = backend.propose_batch([item], tier=0)
    assert len(proposals) == 1
    assert proposals[0].status == "parse_fail"
    assert proposals[0].escalation_reason == "parse_fail"
    assert proposals[0].tokens == 0.0
    assert proposals[0].tool_feedback["status_code"] == 500


def test_gbnf_property_order_and_dynamic_enums():
    entities = ["red", "blue", 'a"b\\c']
    grammar = build_zebralogic_single_clue_gbnf(entities, 3)
    assert grammar.startswith(
        'root ::= "{\\"constraints\\":[" constraint ("," constraint)? "]}"\n'
    )
    lines = {line.split(" ::= ", 1)[0]: line for line in grammar.splitlines()}
    # Complete property order on the distance rule: op, a, b, k.
    tok = {field: gbnf_escape(f'"{field}"') for field in ("op", "a", "b", "k")}
    dist = lines["c-distance-eq"]
    positions = [
        dist.index(tok[field]) for field in ("op", "a", "b", "k")
    ]
    assert positions == sorted(positions)
    # Binary ops emit op, a, b only; position ops emit op, a, k only.
    for op in (
        "same_entity",
        "not_same_entity",
        "adjacent",
        "anywhere_left_of",
        "anywhere_right_of",
        "immediately_left_of",
        "immediately_right_of",
    ):
        line = lines["c-" + op.replace("_", "-")]
        assert line.index(tok["op"]) < line.index(tok["a"])
        assert line.index(tok["a"]) < line.index(tok["b"])
        assert tok["k"] not in line
    for op in ("at_house_1_based", "not_at_house_1_based"):
        line = lines["c-" + op.replace("_", "-")]
        assert line.index(tok["op"]) < line.index(tok["a"])
        assert line.index(tok["a"]) < line.index(tok["k"])
        assert tok["b"] not in line
    # Every entity appears as an exact escaped JSON string literal.
    for entity in entities:
        assert gbnf_json_string_literal(entity) in lines["entity"]
    assert lines["kpos"] == 'kpos ::= "1" | "2" | "3"'
    assert lines["kdist"] == 'kdist ::= "1" | "2"'
    assert 'root ::= "{\\"constraints\\":[" constraint "]}"' in build_zebralogic_gbnf(
        entities, 3, max_constraints=1
    )
    bare = build_zebralogic_gbnf(entities, 3, include_top_level=False)
    assert bare.startswith("root ::= constraint\n")


def test_gbnf_json_escaping_is_exact():
    # JSON encoding of a"b\c is "a\"b\\c"; escaped again for GBNF.
    assert gbnf_json_string_literal('a"b\\c') == '"\\"a\\\\\\"b\\\\\\\\c\\""'
    assert gbnf_literal('{"op":"x"}') == '"{\\"op\\":\\"x\\"}"'
    grammar = build_zebralogic_gbnf(['quote"slash\\'], 2)
    assert '"\\"quote\\\\\\"slash\\\\\\\\\\""' in grammar


def test_gbnf_validation_errors():
    with pytest.raises(ValueError):
        build_zebralogic_gbnf([], 3)
    with pytest.raises(ValueError):
        build_zebralogic_gbnf(["red"], 1)
    with pytest.raises(ValueError):
        build_zebralogic_gbnf(["red"], 3, ops=["nope"])
    with pytest.raises(ValueError):
        build_zebralogic_gbnf(["red"], 3, max_constraints=3)
    with pytest.raises(ValueError):
        build_zebralogic_gbnf(["red", ""], 3)
