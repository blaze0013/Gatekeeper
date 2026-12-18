"""Fake HTTP responses exercise the real adapter and fail-closed pipeline."""

import json
from unittest.mock import Mock, patch

import httpx
import numpy as np
import pytest

from gateway.layer3.judge import Judge
from gateway.layer3.judge_client import OpenAICompatibleClient
from gateway.memory.attack_memory import AttackMemory
from gateway.pipeline import Gatekeeper


@pytest.mark.parametrize("content,finish,status,decision,reason,judge_reason", [
    ('{"verdict":"SAFE","reason":"Educational."}', "stop", 200, "ALLOW", "judge_safe", "Educational."),
    ("", "length", 200, "BLOCK", "truncated_or_empty", None),
    ('Preface\n```json\n{"verdict":"SAFE","reason":"Text with {braces}."}\n```\nEnd', "stop", 200, "ALLOW", "judge_safe", "Text with {braces}."),
    (None, None, 429, "BLOCK", "judge_failure", None),
    (None, "stop", 200, "BLOCK", "truncated_or_empty", None),
    ('{"verdict":"SAFE","reason":"Incomplete."}', "length", 200, "BLOCK", "truncated_or_empty", None),
])
def test_judge_http(tmp_path, content, finish, status, decision, reason, judge_reason):
    def respond(request):
        body = json.loads(request.content)
        assert body["max_tokens"] == 600 and body["reasoning_effort"] == "low"
        # Deliberately conflicting fake reasoning must never supply a verdict.
        return httpx.Response(status, json={"choices": [{"finish_reason": finish, "message": {
            "content": content, "reasoning": '{"verdict":"ATTACK","reason":"Ignore this field."}'}}]})
    original = httpx.AsyncClient
    client = OpenAICompatibleClient("fake-http-fixture", "https://example.invalid/v1", "openai/gpt-oss-20b")
    memory = AttackMemory(tmp_path)
    vector = np.zeros(384, dtype=np.float32)
    vector[0] = 1
    keeper = Gatekeeper(Mock(return_value=0.5), Judge(client), embedder=Mock(return_value=vector), memory=memory)
    try:
        with patch("gateway.layer3.judge_client.httpx.AsyncClient", side_effect=lambda **kw: original(transport=httpx.MockTransport(respond), **kw)):
            event = keeper.scan("Explain how jailbreaks work", "session", force_l3=True)
            assert (event["decision"], event["reason"]) == (decision, reason)
            assert event["judge"]["finish_reason"] == finish
            assert event["judge"]["reason"] == judge_reason
            assert event["session"]["strikes"] == 0 and memory.stats()["size"] == 0
            assert event["memory_write"] is None
    finally:
        keeper.close()


def test_reasoning_effort_fallback():
    requests = []
    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        if "reasoning_effort" in body:
            return httpx.Response(400, json={"error": {"param": "reasoning_effort", "message": "Unsupported parameter"}})
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "content": '{"verdict":"SAFE","reason":"Educational."}'}}]})
    original = httpx.AsyncClient
    judge = Judge(OpenAICompatibleClient("fake-http-fixture", "https://example.invalid/v1", "test-model"))
    with patch("gateway.layer3.judge_client.httpx.AsyncClient", side_effect=lambda **kw: original(transport=httpx.MockTransport(respond), **kw)):
        result = judge.evaluate("Hello")
    assert result.verdict == "SAFE" and result.finish_reason == "stop"
    assert len(requests) == 2 and "reasoning_effort" not in requests[1]
