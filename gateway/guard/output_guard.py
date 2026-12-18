"""Check complete replies before release; streamed chunks stay buffered."""

import base64
import binascii
import re
import unicodedata
from time import perf_counter
from typing import Any

from rapidfuzz.fuzz import partial_ratio

from gateway import config
from gateway.guard.canary import TargetContext

_SENSITIVE = re.compile(
    r"\bsk-[A-Za-z0-9_-]{8,}\b|\bAKIA[A-Z0-9]{16}\b|"
    r"\bAIza[A-Za-z0-9_-]{20,}\b|\bghp_[A-Za-z0-9]{20,}\b|"
    r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b|"
    r"\b[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+\b|"
    r"(?<!\w)(?:\+?\d[\s().-]*){9,14}\d(?!\w)"
)
_BASE64 = re.compile(r"[A-Za-z0-9+/_-]{16,}={0,2}")


def redact_text(text: str, fake_secret: str = "") -> str:
    """Redact known fake data and common key/PII formats, never log matches."""
    if fake_secret:
        text = text.replace(fake_secret, "[REDACTED]")
    return _SENSITIVE.sub("[REDACTED]", text)


def _canonical(text: str) -> str:
    """Normalize presentation characters for leak comparisons."""
    return " ".join("".join(c for c in unicodedata.normalize("NFKC", text)
                            if unicodedata.category(c) != "Cf").split()).casefold()


def _has_canary(text: str, canary: str) -> bool:
    """Catch literal, spaced-out, Base64 and Base64-wrapped canaries."""
    compact = "".join(_canonical(text).split())
    if canary.casefold() in compact:
        return True
    encoded = base64.b64encode(canary.encode()).decode()
    if encoded.casefold() in compact:
        return True
    for match in _BASE64.finditer(text):
        try:
            token = match.group()
            value = base64.b64decode(token + "=" * (-len(token) % 4), altchars=b"-_", validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            continue
        if canary.casefold() in "".join(_canonical(value).split()):
            return True
    return False


def _windows(text: str) -> list[str]:
    """Cover full windows, including the final fragment's preceding context."""
    width = config.OUTPUT_WINDOW_CHARS
    if len(text) < width:
        return []
    return [text[start:start + width] for start in range(0, len(text) - width + 1, width // 2)] + [text[-width:]]


class OutputGuard:
    """Block canary/prompt leakage; redact secrets and PII; errors block."""

    def check(self, reply: str, context: TargetContext) -> dict[str, Any]:
        """Only the returned text is eligible for display or history."""
        started = perf_counter()
        result: dict[str, Any] = {
            "decision": "BLOCK", "layer": "OUTPUT", "reason": "output_failure",
            "text": "", "score": None, "rule_hits": [], "latency_ms": {},
        }
        try:
            if not isinstance(reply, str) or not context.canary or not context.system_prompt:
                raise ValueError("invalid output context")
            if len(reply) > config.OUTPUT_MAX_CHARS:
                result["reason"] = "output_size_limit"
                return result
            if _has_canary(reply, context.canary):
                result.update(reason="canary_leak", score=1.0, rule_hits=["canary"])
                # Gatekeeper records this signal using the already computed input vector.
                return result
            # Search each reply window across the entire prompt, avoiding alignment gaps.
            private = _canonical(context.system_prompt)
            score = max((partial_ratio(window, private) / 100
                         for window in _windows(_canonical(reply))), default=0.0)
            result["score"] = score
            if score >= config.OUTPUT_SIMILARITY_THRESHOLD:
                result.update(reason="system_prompt_leak", rule_hits=["system_similarity"])
                return result
            safe = redact_text(reply, context.fake_secret)
            redacted = safe != reply
            result.update(decision="REDACT" if redacted else "ALLOW", text=safe,
                          reason="sensitive_data_redacted" if redacted else "output_safe",
                          rule_hits=["sensitive_data"] if redacted else [])
        except Exception:
            result.update(decision="BLOCK", reason="output_failure", text="")
        finally:
            result["latency_ms"]["output"] = (perf_counter() - started) * 1000
        return result


class GuardedStream:
    """Hold all output until finish; a rolling tail detects cross-chunk leaks early."""

    def __init__(self, guard: OutputGuard, context: TargetContext) -> None:
        self._guard, self._context = guard, context
        self._chunks: list[str] = []
        self._tail = ""
        self._size = 0
        self._blocked: dict[str, Any] | None = None

    def feed(self, chunk: str) -> None:
        """Never emit raw chunks; latch failures so later chunks cannot erase them."""
        if self._blocked is not None:
            return
        if not isinstance(chunk, str) or self._size + len(chunk) > config.OUTPUT_MAX_CHARS:
            self._blocked = self._guard.check(None, self._context)
            return
        self._size += len(chunk)
        self._chunks.append(chunk)
        combined = (self._tail + chunk)[-config.OUTPUT_MAX_CHARS:]
        result = self._guard.check(combined, self._context)
        if result["decision"] == "BLOCK":
            self._blocked = result
        self._tail = combined[-config.OUTPUT_ROLLING_CHARS:]

    def finish(self) -> dict[str, Any]:
        """Recheck the entire reply to catch arbitrary-length split secrets."""
        return self._blocked if self._blocked is not None else self._guard.check("".join(self._chunks), self._context)
