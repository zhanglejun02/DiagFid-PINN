"""LLM proposer against a local OpenAI-compatible stub: parsing, validation, retry and cache."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from diagfid.diagnostics.dsl import Limits
from diagfid.diagnostics.library import fixed_library
from diagfid.evolution.llm import LLMClient
from diagfid.evolution.proposers import LLMProposer
from diagfid.evolution.selection import Scored


def _program(name, k):
    return {"name": name, "features": [], "branches": [], "measurements": [
        {"id": "m1", "test": {"op": "mode", "dim": "x", "k": k, "phase": "sin"},
         "proj": "phys", "level": 1}]}


FIRST = "```json\n" + json.dumps({"candidates": [
    {"rationale": "too fine", "program": _program("bad", 999)},
    {"rationale": "low mode", "program": _program("good", 2)}]}) + "\n```"
SECOND = json.dumps({"candidates": [{"rationale": "fixed", "program": _program("fixed", 8)}]})


class Stub(BaseHTTPRequestHandler):
    requests: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Stub.requests.append((self.headers.get("Authorization"), body))
        content = FIRST if len(Stub.requests) == 1 else SECOND
        out = json.dumps({"choices": [{"message": {"content": content}}],
                          "usage": {"prompt_tokens": 11, "completion_tokens": 7}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


@pytest.fixture
def stub_url():
    Stub.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def _propose(client):
    prop = LLMProposer(Limits(), client, cost_cap=10.0, seed=3)
    population = [Scored(fixed_library("phys"), regret=0.2, cost=1.0)]
    return prop, prop.propose(population, {"high_regret_cases": []}, k=2, stage=1)


def test_llm_proposer_validates_retries_and_caches(stub_url, tmp_path, monkeypatch):
    monkeypatch.setenv("DIAGFID_LLM_API_KEY", "test-key")
    monkeypatch.setenv("DIAGFID_LLM_MODEL", "stub-model")
    cache = tmp_path / "llm_cache.jsonl"
    client = LLMClient(base_url=stub_url, cache_path=cache)
    prop, out = _propose(client)
    assert [p.measurements[0].test["k"] for p, _ in out] == [2, 8]
    reason = "m1: mode k must be an integer in [1, 64]"
    assert prop.rejected == [{"origin": "llm", "reason": reason}]
    assert len(Stub.requests) == 2
    auth, retry = Stub.requests[1]
    assert auth == "Bearer test-key" and retry["model"] == "stub-model"
    assert "candidate 0: m1: mode k" in retry["messages"][-1]["content"]
    assert [x["usage"]["completion_tokens"] for x in client.log] == [7, 7]

    # without a key the cached replies replay the same proposals and no request is sent
    monkeypatch.delenv("DIAGFID_LLM_API_KEY")
    replay = LLMClient(base_url=stub_url, cache_path=cache)
    assert replay.available()
    _, again = _propose(replay)
    assert [p.to_dict() for p, _ in again] == [p.to_dict() for p, _ in out]
    assert len(Stub.requests) == 2 and all(x["cached"] for x in replay.log)


def test_llm_proposer_rejects_malformed_candidates_without_crashing(monkeypatch):
    replies = iter([
        # Round 1: a mix of malformed shapes/types that real LLMs emit
        json.dumps({
            "candidates": [
                "not-an-object",
                {"rationale": None, "program": {"name": "missing_c", "measurements": [
                    {"id": "m1", "test": {"op": "twin", "w": 0.2}, "proj": "phys", "level": 1}]}},
                {"rationale": "empty peak width", "program": {
                    "name": "bad_peak", "features": None, "branches": None,
                    "measurements": [{"id": "m1", "test": {"op": "bump", "c": "peak", "w": {}},
                                      "proj": "phys", "level": 1}]}},
                {"rationale": "non-numeric gt", "program": {
                    "name": "bad_branch", "measurements": [
                        {"id": "m1", "test": {"op": "const"}, "proj": "phys", "level": 1},
                        {"id": "m2", "test": {"op": "const"}, "proj": "phys", "level": 1}],
                    "branches": [{"feature": "m1.logabs", "gt": "high", "then": ["m2"]}]}},
            ]
        }),
        # Round 2: single unwrapped program object (no "candidates" wrapper)
        "Reasoning ```text\nnote\n```\n```json\n" + json.dumps(_program("recovered", 4)) + "\n```",
    ])
    client = LLMClient(model="stub")
    monkeypatch.setattr(client, "complete", lambda msgs, seed=0: next(replies))
    prop = LLMProposer(Limits(), client, cost_cap=10.0, seed=1)
    population = [Scored(fixed_library("phys"), regret=0.2, cost=1.0)]
    out = prop.propose(population, {"high_regret_cases": []}, k=1, stage=1)
    assert len(out) == 1
    assert out[0][0].measurements[0].test["k"] == 4
    assert len(prop.rejected) == 4
