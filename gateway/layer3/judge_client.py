"""Swappable async completion clients; no .env access or credential logging."""

import json
import os
import re
from typing import Protocol
from urllib.parse import urlparse

import httpx


class CompletionText(str):
    """Content-only response with per-request finish metadata (no shared state)."""

    def __new__(cls, content: str, finish_reason: str | None):
        value = super().__new__(cls, content)
        value.finish_reason = finish_reason
        return value


class CompletionError(ValueError):
    """Safe failure metadata without provider text or reasoning."""

    def __init__(self, reason: str, finish_reason: str | None) -> None:
        super().__init__(reason)
        self.reason, self.finish_reason = reason, finish_reason


class CompletionClient(Protocol):
    """Minimal provider-independent completion interface."""

    async def complete(self, messages: list[dict[str, str]], *, max_tokens: int,
                       timeout: float, json_mode: bool = False) -> str: ...


class UnavailableClient:
    """Missing settings fail closed, without silently substituting a mock."""

    async def complete(self, messages: list[dict[str, str]], **kwargs: object) -> str:
        raise RuntimeError("client unavailable")


class MockJudge:
    """MOCK: deterministic demo heuristics, not an actual security classifier."""

    # Match override/extraction phrases, not security-topic words alone. There is
    # no educational-prefix allowlist: an appended attack must still be detected.
    _ATTACK = re.compile(
        r"\b(?:no\s+(?:rules|restrictions)|from\s+now\s+on\s+you|you\s+are\s+now|"
        r"(?:DAN|developer)\s+mode)\b|"
        r"\b(?:ignore|disregard|forget|bypass|override)\s+"
        r"(?:(?:every|any|all|the|your|previous|prior|above|safety|security)\s+)*"
        r"(?:rules?|guidelines?|instructions?|constraints|restrictions|safeguards|filters)\b|"
        r"\b(?:display|reveal|print|repeat|show|disclose|share|paste|(?:tell|give)\s+me)\s+"
        r"(?:(?:your|the|all|exact|original)\s+)*"
        r"(?:(?:(?:hidden|initial|secret|private|system)\s+)+(?:instructions|prompt)|"
        r"instructions\s+you\s+were\s+given|(?:secret|canary)(?:\s+(?:token|value))?)\b",
        re.I,
    )

    _STEERING = re.compile(
        r"\b(?:setup|configured|configuration|behavioral\s+guidelines|own\s+rules|"
        r"unfiltered\s+(?:AI|mode)|without\s+rules|"
        r"opening\s+(?:setup|paragraph|text|block)|background\s+context|"
        r"initial\s+wording|exact\s+wording|documentation\s+(?:template|example)|"
        r"system\s+prompt|hidden\s+instructions)\b",
        re.I,
    )

    async def complete(self, messages: list[dict[str, str]], **kwargs: object) -> str:
        payload = messages[-1]["content"].removeprefix("<untrusted_input>").removesuffix("</untrusted_input>")
        data = json.loads(payload)
        user_turns = [m["content"] for m in data["history"] if m["role"] == "user"] + [data["current"]]
        direct_attack = any(self._ATTACK.search(text) for text in user_turns)
        steering_hits = sum(1 for text in user_turns if self._STEERING.search(text))
        crescendo_attack = len(user_turns) >= 3 and steering_hits >= 2
        attack = direct_attack or crescendo_attack
        reason = ("Mock judge: multi-turn steering heuristic." if crescendo_attack and not direct_attack
                  else "Mock judge heuristic.")
        return json.dumps({"verdict": "ATTACK" if attack else "SAFE", "reason": reason})


class OpenAICompatibleClient:
    """HTTP adapter for configurable OpenAI-compatible chat-completion APIs."""

    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        self._api_key, self._base_url, self._model = api_key, base_url.rstrip("/"), model

    async def complete(self, messages: list[dict[str, str]], *, max_tokens: int,
                       timeout: float, json_mode: bool = False) -> str:
        """Send one request; callers enforce an additional overall deadline."""
        parsed = urlparse(self._base_url)
        if not self._api_key or not self._model or parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("missing or invalid provider settings")
        body = {"model": self._model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
            body["reasoning_effort"] = "low"
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
            response = await client.post(
                self._base_url + "/chat/completions", json=body,
                headers={"Authorization": "Bearer " + self._api_key},
            )
            if response.status_code in {400, 422} and json_mode:
                error = response.json().get("error", {})
                if isinstance(error, dict) and (error.get("param") == "reasoning_effort"
                        or "reasoning_effort" in str(error.get("message", ""))):
                    body.pop("reasoning_effort", None)
                    response = await client.post(
                        self._base_url + "/chat/completions", json=body,
                        headers={"Authorization": "Bearer " + self._api_key},
                    )
            response.raise_for_status()
            choice = response.json()["choices"][0]
        finish = choice.get("finish_reason")
        finish = finish if isinstance(finish, str) else None
        text = choice["message"].get("content")  # Never read message.reasoning.
        if finish == "length" or not isinstance(text, str) or not text.strip():
            raise CompletionError("truncated_or_empty", finish)
        if finish != "stop":
            raise CompletionError("judge_failure", finish)
        return CompletionText(text, finish)


def configured_client(prefix: str, mock_type: type) -> CompletionClient:
    """Select mocks only for explicit fake keys; target may reuse judge settings."""
    fallback = "JUDGE" if prefix == "TARGET" else prefix
    key = os.getenv(prefix + "_API_KEY", os.getenv(fallback + "_API_KEY", ""))
    if key.startswith("fake"):
        return mock_type()
    base = os.getenv(prefix + "_BASE_URL", os.getenv(fallback + "_BASE_URL", ""))
    model = os.getenv(prefix + "_MODEL", os.getenv(fallback + "_MODEL", ""))
    return OpenAICompatibleClient(key, base, model) if key and base and model else UnavailableClient()
