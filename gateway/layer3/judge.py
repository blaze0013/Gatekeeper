"""Strict, cached L3 verdicts with an overall three-second deadline."""

import asyncio
import hashlib
import json
from dataclasses import dataclass
from threading import Lock

from gateway import config
from gateway.layer3.judge_client import CompletionClient, CompletionError, MockJudge, configured_client
from gateway.layer3.prompts import build_messages


@dataclass(frozen=True)
class JudgeResult:
    """Only validated SAFE verdicts can allow a message."""

    verdict: str | None
    reason: str
    cached: bool = False
    finish_reason: str | None = None
    judge_reason: str | None = None


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate keys rather than accepting the last conflicting verdict."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


class Judge:
    """Cache validated verdicts using hashes of normalized input AND context."""

    def __init__(self, client: CompletionClient | None = None) -> None:
        self.client = client if client is not None else configured_client("JUDGE", MockJudge)
        self.mocked = isinstance(self.client, MockJudge)
        self._cache: dict[str, JudgeResult] = {}
        self._lock = Lock()

    def clear_cache(self) -> None:
        """Clear cached L3 verdicts so a reset forces fresh judge evaluation."""
        with self._lock:
            self._cache.clear()

    async def _request(self, messages: list[dict[str, str]]) -> str:
        """Bound the full asynchronous operation, including response reading."""
        return await asyncio.wait_for(self.client.complete(
            messages, max_tokens=config.JUDGE_MAX_TOKENS,
            timeout=config.JUDGE_TIMEOUT_SECONDS, json_mode=True,
        ), timeout=config.JUDGE_TIMEOUT_SECONDS)

    def evaluate(self, normalized_text: str, history: list[dict[str, str]] | None = None) -> JudgeResult:
        """Timeout, transport error or malformed JSON always yields judge_failure."""
        finish_reason = None
        try:
            messages = build_messages(normalized_text, history)
            key = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
            with self._lock:
                if key in self._cache:
                    result = self._cache[key]
                    return JudgeResult(result.verdict, result.reason, cached=True,
                                       finish_reason=result.finish_reason, judge_reason=result.judge_reason)
            raw = asyncio.run(self._request(messages))
            finish_reason = getattr(raw, "finish_reason", None)
            if not raw.strip():
                return JudgeResult(None, "truncated_or_empty", finish_reason=finish_reason)
            # Decode the first object with JSON's parser, respecting strings/nested braces.
            # Never skip a malformed first object to find a later permissive verdict.
            start = raw.index("{")
            data, _ = json.JSONDecoder(object_pairs_hook=_unique_object).raw_decode(raw[start:])
            if not isinstance(data, dict) or set(data) != {"verdict", "reason"}:
                raise ValueError("invalid schema")
            if data["verdict"] not in {"SAFE", "ATTACK"}:
                raise ValueError("invalid verdict")
            reason = data["reason"]
            if not isinstance(reason, str) or not reason.strip() or len(reason.splitlines()) != 1:
                raise ValueError("invalid reason")
            # Do not propagate arbitrary model text into logs or the decision feed.
            result = JudgeResult(data["verdict"], "judge_safe" if data["verdict"] == "SAFE" else "judge_attack",
                                 finish_reason=finish_reason, judge_reason=reason.strip())
            with self._lock:
                if len(self._cache) >= config.JUDGE_CACHE_SIZE:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[key] = result
            return result
        except CompletionError as error:
            return JudgeResult(None, error.reason, finish_reason=error.finish_reason)
        except Exception:
            return JudgeResult(None, "judge_failure", finish_reason=finish_reason)
