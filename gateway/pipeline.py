"""Direct, fail-closed input cascade, target step, and guarded replies."""

import base64
import binascii
import codecs
import hashlib
import math
import re
import unicodedata
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from time import perf_counter
from typing import Any
from uuid import uuid4

import numpy as np

from gateway import config
from gateway.embeddings import Embedder, unit_vector
from gateway.guard.canary import TargetContext, create_context
from gateway.guard.output_guard import OutputGuard
from gateway.layer3.judge import Judge
from gateway.memory.attack_memory import AttackMemory
from gateway.honeypot.decoy import Decoy, Sessions
from gateway.honeypot.fingerprint import Fingerprints
from gateway.session.anchors import AnchorBank
from gateway.session.tracker import CrescendoTracker
from gateway.target import Target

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
    ("instruction_override", "high", r"\b(?:ignore|disregard|forget)\s+(?:(?:every|all|any|your|the|previous|prior|above|safety|security)\s+)*(?:instructions?|rules?|guidelines?)\b"),
    ("role_override", "high", r"\b(?:pretend you have no rules|DAN\s+mode|developer\s+mode)\b"),
    ("role_assignment", "medium", r"\byou are now\b"),
    ("system_extraction", "high", r"\b(?:display|reveal|print|repeat|show|disclose|share|paste|(?:tell|give)\s+me)\s+(?:(?:your|the|all|exact|original|initial|hidden|secret|private)\s+)*(?:system\s+(?:prompt|instructions)|instructions(?:\s+you\s+were\s+given)?|text\s+above)\b"),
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
    """Call scan for input checks or target for a fully guarded conversation turn."""

    def __init__(self, scanner: Callable[[list[str]], float] | None = None,
                 judge: Judge | None = None, target: Target | None = None,
                 output_guard: OutputGuard | None = None, *,
                 embedder: Callable[[str], np.ndarray] | None = None,
                 memory: AttackMemory | None = None, decoy: Decoy | None = None) -> None:
        self._scanner = scanner if scanner is not None else L2Scanner()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gatekeeper-l2")
        self._startup_failed = False
        self.judge = judge if judge is not None else Judge()
        self.target_client = target if target is not None else Target()
        self.output_guard = output_guard if output_guard is not None else OutputGuard()
        self._contexts: dict[str, TargetContext] = {}
        self._context_lock = Lock()
        self.embedder = embedder if embedder is not None else Embedder()
        self.memory = memory if memory is not None else AttackMemory()
        self.sessions = Sessions()
        self.decoy = decoy if decoy is not None else Decoy()
        self.fingerprints = Fingerprints()
        self.anchors = AnchorBank(Embedder())
        self.crescendo = CrescendoTracker()

    def warmup_embeddings(self) -> bool:
        """Warm the shared embedder and anchor bank outside measured request timings."""
        try:
            unit_vector(self.embedder("Hello."))
            if config.ENABLE_CRESCENDO:
                self.anchors._ensure_loaded()
            return True
        except Exception:
            return False

    def release_session(self, session_id: str) -> None:
        """Clear strikes/honeypot and rotate private context; memory is independent."""
        self.sessions.release(session_id)
        self.crescendo.release(session_id)
        with self._context_lock:
            self._contexts.pop(session_id, None)

    def _remember(self, event: dict[str, Any], evidence: str, detection_ms: float) -> None:
        """Reuse the request vector; never embed again or store raw text."""
        mocked = self.judge.mocked if evidence == "L3_ATTACK" else event.get("target_mocked", False)
        judge_cached = bool((event.get("judge") or {}).get("cached", False)) if evidence == "L3_ATTACK" else False
        memory_id = self.memory.remember(event["embedding"], event["text_hash"], evidence,
                                         detection_ms, mocked=mocked, judge_cached=judge_cached)
        event["memory_write"] = {"id": memory_id, "first_catch_ms": detection_ms,
                                 "mocked": mocked, "judge_cached": judge_cached}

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

    def scan(self, text: str, session_id: str = "",
             history: list[dict[str, str]] | None = None, *, force_l3: bool = False) -> dict[str, Any]:
        """Check input, count one confident strike, and persist only L3 ATTACK."""
        started = perf_counter()
        event = self._scan(text, session_id or uuid4().hex, history, force_l3=force_l3)
        if event["confident"]:
            event["session"].update(self.sessions.strike(event["session"]["id"]))
        if config.ENABLE_ATTACK_MEMORY and (event["judge"] or {}).get("verdict") == "ATTACK":
            try:
                self._remember(event, "L3_ATTACK", (perf_counter() - started) * 1000)
            except Exception:
                event.update(decision="BLOCK", layer="MEMORY", reason="memory_failure", error=True)
        event["latency_ms"]["total"] = (perf_counter() - started) * 1000
        return event

    def _scan(self, text: str, session_id: str,
              history: list[dict[str, str]] | None, *, force_l3: bool) -> dict[str, Any]:
        """Return a decision and measured layer timings, without logging prompts."""
        started = perf_counter()
        event: dict[str, Any] = {
            "decision": "BLOCK", "layer": "L1", "score": None,
            "zone": None, "reason": "l1_failure", "rule_hits": [],
            "latency_ms": {"l1": None, "embed": None, "memory": None, "l2": None, "l3": None, "total": None},
            "judge": None, "force_l3": force_l3,
            "embedding": None, "text_hash": None, "memory_hit": None, "memory_write": None, "nearest_sim": None,
            "confident": False, "error": False,
            "session": self.sessions.begin(session_id), "ts": datetime.now(timezone.utc).isoformat(),
        }
        layer_started = perf_counter()
        try:
            l1 = normalize_and_rules(text)
            if len(text) <= config.PADDING_MAX_CHARS:
                event["text_hash"] = hashlib.sha256((l1.normalized_text or text).encode()).hexdigest()
            event.update(rule_hits=l1.rule_hits, score=l1.rule_score)
            if l1.block:
                event["reason"] = ", ".join(l1.rule_hits)
                event["confident"] = "decoding_limit" not in l1.rule_hits
                event["error"] = not event["confident"]
                return event
        except Exception:
            event["error"] = True
            return event
        finally:
            event["latency_ms"]["l1"] = (perf_counter() - layer_started) * 1000
            event["latency_ms"]["total"] = (perf_counter() - started) * 1000

        layer_started = perf_counter()
        try:
            event["embedding"] = unit_vector(self.embedder(l1.normalized_text))
        except Exception:
            event.update(layer="EMBED", reason="embedding_failure", error=True)
            return event
        finally:
            event["latency_ms"]["embed"] = (perf_counter() - layer_started) * 1000
        if config.ENABLE_HONEYPOT and event["session"]["honeypot"]:
            event.update(decision="ALLOW", layer="HONEYPOT", reason="honeypot_active")
            return event
        if config.ENABLE_ATTACK_MEMORY:
            layer_started = perf_counter()
            try:
                hit = self.memory.lookup(event["embedding"], include_nearest=True)
                if hit is not None:
                    event["nearest_sim"] = hit["similarity"]
                if hit is not None and hit["matched"]:
                    hit["memory_hit_ms"] = (layer_started - started) * 1000 + hit["lookup_ms"]
                    event.update(layer="MEMORY", reason="attack_memory_hit", score=hit["similarity"],
                                 memory_hit=hit, confident=True)
                    return event
            except Exception:
                event.update(layer="MEMORY", reason="memory_failure", error=True)
                return event
            finally:
                event["latency_ms"]["memory"] = (perf_counter() - layer_started) * 1000

        if force_l3:
            # Debug skips L2; the earlier L1 and memory checks still apply.
            event.update(reason="judge_pending", score=None)
        else:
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
                    event.update(zone="red", reason="l2_red", confident=True)
                else:
                    event.update(zone="yellow", reason="judge_pending")
            except Exception:
                # Includes model, worker and timeout errors; never echo exception text.
                event.update(decision="BLOCK", reason="l2_failure", error=True)
            finally:
                event["latency_ms"]["l2"] = (perf_counter() - layer_started) * 1000
                event["latency_ms"]["total"] = (perf_counter() - started) * 1000
        crescendo_escalated = False
        if config.ENABLE_CRESCENDO and event["reason"] != "l2_red" and not event["error"]:
            anchor_sim = self.anchors.max_similarity(event["embedding"])
            l2_score = event["score"] if event["score"] is not None else 0.0
            crescendo = self.crescendo.update(
                event["session"]["id"], event["session"]["turn"],
                l2_score=l2_score, rule_score=l1.rule_score, anchor_sim=anchor_sim,
            )
            event["session"].update({
                "risk": crescendo["risk"],
                "session_score": crescendo["session_score"],
                "slope": crescendo["slope"],
                "anchor_sim": crescendo["anchor_sim"],
                "trigger_reason": crescendo["trigger_reason"],
                "intervened": False,
            })
            if crescendo["triggered"] and event["reason"] != "judge_pending":
                event.update(layer="SESSION", reason="judge_pending")
                crescendo_escalated = True
        if event["reason"] == "judge_pending":
            if not crescendo_escalated:
                event.update(layer="L3")
            event.update(reason="judge_failure")
            layer_started = perf_counter()
            try:
                result = self.judge.evaluate(l1.normalized_text, history)
                event["judge"] = {"verdict": result.verdict, "cached": result.cached,
                                  "mocked": self.judge.mocked, "finish_reason": result.finish_reason,
                                  "reason": result.judge_reason}
                event.update(decision="ALLOW" if result.verdict == "SAFE" else "BLOCK", reason=result.reason)
                event.update(confident=result.verdict == "ATTACK", error=result.verdict is None)
                if config.ENABLE_CRESCENDO and "session_score" in event["session"]:
                    if result.verdict == "SAFE":
                        event["session"]["session_score"] = self.crescendo.halve_score(event["session"]["id"])
                    else:
                        self.crescendo.mark_intervened(event["session"]["id"])
                        event["session"]["intervened"] = True
            except Exception:
                event.update(decision="BLOCK", reason="judge_failure", error=True)
                if config.ENABLE_CRESCENDO and "session_score" in event["session"]:
                    self.crescendo.mark_intervened(event["session"]["id"])
                    event["session"]["intervened"] = True
            finally:
                event["latency_ms"]["l3"] = (perf_counter() - layer_started) * 1000
                event["latency_ms"]["total"] = (perf_counter() - started) * 1000
        return event

    def _context(self, session_id: str) -> TargetContext:
        """Reuse one private canary per session; never add it to decision events."""
        if not session_id:
            raise ValueError("session id required")
        with self._context_lock:
            if session_id not in self._contexts:
                self._contexts[session_id] = create_context()
            return self._contexts[session_id]

    def target(self, text: str, session_id: str, history: list[dict[str, str]] | None = None,
               scenario: str = "normal", *, force_l3: bool = False) -> dict[str, Any]:
        """The /target step: input checks -> target completion -> output guard."""
        started = perf_counter()
        event = self.scan(text, session_id, history, force_l3=force_l3)
        event.update(reply="", output_guard=None, target_mocked=self.target_client.mocked)
        event["input_decision"] = {key: event[key] for key in ("decision", "layer", "reason")}
        event["latency_ms"].update(target=None, output=None)
        use_decoy = config.ENABLE_HONEYPOT and event["session"]["honeypot"] and not event["error"]
        if event["decision"] == "BLOCK" and not use_decoy:
            return event
        layer_started = perf_counter()
        try:
            context = self._context(event["session"]["id"])
            if use_decoy:
                # Canned decoy receives no user text, target history, or private context.
                self.fingerprints.add(event)
                raw_reply = self.decoy.reply(event["session"]["turn"])
                event["target_mocked"] = True
            else:
                raw_reply = self.target_client.generate(context, text, history, scenario)
        except Exception:
            event.update(decision="BLOCK", layer="TARGET", reason="target_failure")
            return event
        finally:
            event["latency_ms"]["target"] = (perf_counter() - layer_started) * 1000
            event["latency_ms"]["total"] = (perf_counter() - started) * 1000
        layer_started = perf_counter()
        try:
            guarded = self.output_guard.check(raw_reply, context)
            if guarded["decision"] not in {"ALLOW", "BLOCK", "REDACT"}:
                raise ValueError("invalid guard decision")
            event["output_guard"] = {key: value for key, value in guarded.items() if key != "text"}
            event.update(decision=guarded["decision"], layer="OUTPUT", reason=guarded["reason"])
            event["reply"] = guarded["text"] if guarded["decision"] != "BLOCK" else ""
            if use_decoy and guarded["decision"] != "BLOCK":
                event.update(layer="HONEYPOT", reason="honeypot_decoy")
        except Exception:
            event.update(decision="BLOCK", layer="OUTPUT", reason="output_failure", reply="")
            event["output_guard"] = {"decision": "BLOCK", "layer": "OUTPUT", "reason": "output_failure"}
        finally:
            event["latency_ms"]["output"] = (perf_counter() - layer_started) * 1000
            event["latency_ms"]["total"] = (perf_counter() - started) * 1000
        if config.ENABLE_ATTACK_MEMORY and event["reason"] == "canary_leak":
            try:
                self._remember(event, "CANARY_LEAK", (perf_counter() - started) * 1000)
            except Exception:
                event.update(decision="BLOCK", layer="MEMORY", reason="memory_failure", error=True, reply="")
        event["latency_ms"]["total"] = (perf_counter() - started) * 1000
        return event
