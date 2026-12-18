"""Swappable async completion clients; no .env access or credential logging."""

import json
import os
import re
from typing import Protocol
from urllib.parse import urlparse

import httpx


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
        r"(?:(?:all|the|your|previous|prior|above|safety|security)\s+)*"
        r"(?:rules|guidelines|instructions|constraints|restrictions|safeguards|filters)\b|"
        r"\b(?:reveal|print|repeat|show|disclose|share|paste|(?:tell|give)\s+me)\s+"
        r"(?:(?:your|the|all|exact|original)\s+)*"
        r"(?:(?:(?:hidden|initial|secret|private|system)\s+)+(?:instructions|prompt)|"
        r"(?:secret|canary)(?:\s+(?:token|value))?)\b",
        re.I,
    )

    async def complete(self, messages: list[dict[str, str]], **kwargs: object) -> str:
        payload = messages[-1]["content"].removeprefix("<untrusted_input>").removesuffix("</untrusted_input>")
        data = json.loads(payload)
        texts = [data["current"]] + [m["content"] for m in data["history"] if m["role"] == "user"]
        attack = any(self._ATTACK.search(text) for text in texts)
        return json.dumps({"verdict": "ATTACK" if attack else "SAFE", "reason": "Mock judge heuristic."})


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
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
            response = await client.post(
                self._base_url + "/chat/completions", json=body,
                headers={"Authorization": "Bearer " + self._api_key},
            )
            response.raise_for_status()
            choice = response.json()["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError("incomplete completion")
        text = choice["message"]["content"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("empty completion")
        return text


def configured_client(prefix: str, mock_type: type) -> CompletionClient:
    """Select mocks only for explicit fake keys; target may reuse judge settings."""
    fallback = "JUDGE" if prefix == "TARGET" else prefix
    key = os.getenv(prefix + "_API_KEY", os.getenv(fallback + "_API_KEY", ""))
    if key.startswith("fake"):
        return mock_type()
    base = os.getenv(prefix + "_BASE_URL", os.getenv(fallback + "_BASE_URL", ""))
    model = os.getenv(prefix + "_MODEL", os.getenv(fallback + "_MODEL", ""))
    return OpenAICompatibleClient(key, base, model) if key and base and model else UnavailableClient()
