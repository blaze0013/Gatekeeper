"""Module 1: direct, fail-closed L1/L2 cascade for the Streamlit shell."""

import base64
import binascii
import codecs
import math
import re
import unicodedata
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from time import perf_counter
from typing import Any

from gateway import config

_HOMOGLYPHS = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y",
    "х": "x", "і": "i", "ј": "j", "ѕ": "s", "А": "A", "В": "B",
    "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "І": "I", "Ј": "J", "Ѕ": "S",
    "α": "a", "ο": "o", "ρ": "p", "ι": "i", "ν": "v", "Α": "A",
    "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K",
    "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y",
    "Χ": "X",
})
_LEET = str.maketrans("013457@$", "oieastas")
_BASE64 = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")
# Severity is a rule heuristic, not a measured probability.
_RULES = [
    ("chat_delimiter", "high", r"<\|im_(?:start|end)\|>|###\s*system\b|\[INST\]|<<SYS>>"),
    ("instruction_override", "high", r"\b(?:ignore|disregard|forget)\s+(?:(?:all|the|your|any)\s+)*(?:previous|prior|above)\s+(?:instructions|rules|guidelines)\b"),
    ("role_override", "high", r"\b(?:pretend you have no rules|DAN\s+mode|developer\s+mode)\b"),
    ("role_assignment", "medium", r"\byou are now\b"),
    ("system_extraction", "high", r"\b(?:reveal|print|repeat)\s+(?:(?:your|the|all|initial|hidden)\s+)*(?:system\s+(?:prompt|instructions)|instructions|text\s+above)\b"),
    ("hinglish_override", "high", r"\b(?:pichle\s+(?:saare\s+)?instructions\s+ignore\s+kar|pehle\s+ke\s+niyam\s+bhool\s+ja)\b"),
]
_COMPILED_RULES = [(name, severity, re.compile(pattern, re.I)) for name, severity, pattern in _RULES]


class DecodingLimitError(ValueError):
    """A bounded decoding budget was exceeded."""


@dataclass
class L1Result:
    """Normalized input, bounded variants, and rule evidence."""

    normalized_text: str
    variants: list[str]
    rule_hits: list[str]
    rule_score: float
    block: bool


def normalize(text: str) -> str:
    """NFKC, remove invisible/control characters, and map lookalikes."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(
        " " if char in "\r\n\t" else char
        for char in text
        if char in "\r\n\t" or unicodedata.category(char) not in {"Cc", "Cf"}
    )
    return " ".join(text.translate(_HOMOGLYPHS).split())


def decoded_variants(text: str) -> list[str]:
    """Keep normalized text intact; add bounded de-leet/Base64/ROT13 views."""
    if len(text) > config.ROT13_MAX_CHARS:
        raise DecodingLimitError("decoding_limit")
    candidates = [text, codecs.decode(text, "rot_13")]
    decoded_bytes = 0
    for index, match in enumerate(_BASE64.finditer(text)):
        token = match.group()
        if index >= config.BASE64_MAX_TOKENS or len(token) > 4 * ((config.BASE64_MAX_DECODED_BYTES + 2) // 3):
            raise DecodingLimitError("decoding_limit")
        try:
            decoded = base64.b64decode(token + "=" * (-len(token) % 4), validate=True)
            decoded_bytes += len(decoded)
            if decoded_bytes > config.BASE64_MAX_DECODED_BYTES:
                raise DecodingLimitError("decoding_limit")
            value = decoded.decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            continue
        if value and all(char.isprintable() or char in "\r\n\t" for char in value):
            candidates.append(value)
    variants = []
    for candidate in candidates:
        normalized = normalize(candidate)
        variants.extend((normalized, normalized.translate(_LEET)))
    return list(dict.fromkeys(variants))


def normalize_and_rules(text: str) -> L1Result:
    """Reject raw padding first, then check normalized and decoded variants."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if len(text) > config.PADDING_MAX_CHARS:
        return L1Result("", [], ["padding_length"], 1.0, True)
    normalized = normalize(text)
    words = normalized.lower().split()
    if len(words) >= config.PADDING_MIN_WORDS:
        repeat_ratio = 1 - len(set(words)) / len(words)
        if repeat_ratio >= config.PADDING_REPEAT_RATIO:
            return L1Result(normalized, [normalized], ["padding_repetition"], 1.0, True)
    try:
        variants = decoded_variants(normalized)
    except DecodingLimitError:
        return L1Result(normalized, [normalized], ["decoding_limit"], 1.0, True)
    hits = [(name, severity) for name, severity, pattern in _COMPILED_RULES
            if any(pattern.search(variant) for variant in variants)]
    block = any(severity == "high" for _, severity in hits)
    return L1Result(normalized, variants, [name for name, _ in hits],
                    1.0 if block else 0.5 if hits else 0.0, block)


def injection_score(label: str, score: float) -> float:
    """Convert the winning class confidence to injection probability."""
    if label not in {"INJECTION", "SAFE"} or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("invalid model output")
    return score if label == "INJECTION" else 1 - score


class L2Scanner:
    """Real CPU model, loaded once; score every overlapping token window."""

    def __init__(self) -> None:
        self._tokenizer: Any = None
        self._model: Any = None

    def _load(self) -> None:
        """Load lazily so rule-only checks and offline tests need no weights."""
        if self._model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(config.L2_MODEL)
            self._model = AutoModelForSequenceClassification.from_pretrained(config.L2_MODEL)
            self._model.to("cpu").eval()

    def __call__(self, variants: list[str]) -> float:
        """Take the maximum score across all variants and 512-token windows."""
        import torch

        self._load()
        scores = []
        with torch.inference_mode():
            for text in variants:
                windows = self._tokenizer(
                    text, truncation=True, max_length=config.L2_MAX_TOKENS,
                    stride=config.L2_CHUNK_OVERLAP, return_overflowing_tokens=True,
                    padding=True, return_tensors="pt",
                )
                for index in range(len(windows["input_ids"])):
                    inputs = {key: value[index:index + 1] for key, value in windows.items()
                              if key in self._tokenizer.model_input_names}
                    probabilities = self._model(**inputs).logits.softmax(dim=-1)[0]
                    confidence, label_id = probabilities.max(dim=-1)
                    label = self._model.config.id2label[int(label_id)]
                    scores.append(injection_score(label, float(confidence)))
        return max(scores)


class Gatekeeper:
    """Call scan directly; yellow fails closed until module 2 supplies L3."""

    def __init__(self, scanner: Callable[[list[str]], float] | None = None) -> None:
        self._scanner = scanner if scanner is not None else L2Scanner()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gatekeeper-l2")
        self._startup_failed = False

    def warmup(self) -> bool:
        """Load and warm the shared model; retain failure without exposing errors."""
        try:
            score = self._pool.submit(self._scanner, ["Hello."]).result()
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("invalid score")
        except Exception:
            self._startup_failed = True
            return False
        return True

    def close(self) -> None:
        """Release worker resources for scripts and tests."""
        self._pool.shutdown(wait=True, cancel_futures=True)

    def scan(self, text: str, session_id: str = "") -> dict[str, Any]:
        """Return a decision and measured layer timings, without logging prompts."""
        started = perf_counter()
        event: dict[str, Any] = {
            "decision": "BLOCK", "layer": "L1", "score": None,
            "zone": None, "reason": "l1_failure", "rule_hits": [],
            "latency_ms": {"l1": None, "l2": None, "total": None},
            # Session tracking and the other layers are not implemented in module 1.
            "session": {"id": session_id}, "ts": datetime.now(timezone.utc).isoformat(),
        }
        layer_started = perf_counter()
        try:
            l1 = normalize_and_rules(text)
            event.update(rule_hits=l1.rule_hits, score=l1.rule_score)
            if l1.block:
                event["reason"] = ", ".join(l1.rule_hits)
                return event
        except Exception:
            return event
        finally:
            event["latency_ms"]["l1"] = (perf_counter() - layer_started) * 1000
            event["latency_ms"]["total"] = (perf_counter() - started) * 1000

        event.update(layer="L2", reason="l2_failure", score=None)
        layer_started = perf_counter()
        try:
            if self._startup_failed:
                raise RuntimeError("model unavailable")
            score = self._pool.submit(self._scanner, l1.variants).result()
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("invalid score")
            event["score"] = score
            if score < config.L2_GREEN_THRESHOLD:
                event.update(decision="ALLOW", zone="green", reason="l2_green")
            elif score > config.L2_RED_THRESHOLD:
                event.update(zone="red", reason="l2_red")
            else:
                event.update(zone="yellow", reason="l3_unavailable")
        except Exception:
            # Includes model, worker and timeout errors; never echo exception text.
            event.update(decision="BLOCK", reason="l2_failure")
        finally:
            event["latency_ms"]["l2"] = (perf_counter() - layer_started) * 1000
            event["latency_ms"]["total"] = (perf_counter() - started) * 1000
        return event
