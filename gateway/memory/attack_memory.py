"""NumPy vectors plus hashed JSON metadata; a single-process prototype store."""

import hashlib
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import Any
from uuid import uuid4

import numpy as np

from gateway import config
from gateway.embeddings import unit_vector

DEFAULT_DIRECTORY = Path(__file__).resolve().parents[2] / "data" / "memory"


class AttackMemory:
    """Persist only confirmed attacks, with no raw prompts or secret values."""

    def __init__(self, directory: Path = DEFAULT_DIRECTORY) -> None:
        self.directory = Path(directory)
        self._lock = RLock()
        self._vectors = np.empty((0, config.EMBEDDING_DIM), dtype=np.float32)
        self._entries: list[dict[str, Any]] = []
        self._failed = False
        try:
            self._load()
        except Exception:
            self._failed = True  # Corrupt/unreadable stores block until explicitly reset.

    def _load(self) -> None:
        """Verify both files agree; interrupted two-file writes never silently pass."""
        vectors, metadata = self.directory / "vectors.npy", self.directory / "metadata.json"
        if not vectors.exists() and not metadata.exists():
            return
        raw = vectors.read_bytes()
        document = json.loads(metadata.read_text(encoding="utf-8"))
        if document["model"] != config.EMBEDDING_MODEL or document["vectors_sha256"] != hashlib.sha256(raw).hexdigest():
            raise ValueError("memory version or checksum mismatch")
        array = np.load(io.BytesIO(raw), allow_pickle=False)
        entries = document["entries"]
        if (array.shape != (len(entries), config.EMBEDDING_DIM) or len(entries) > config.MEMORY_MAX_ENTRIES
                or not np.isfinite(array).all() or not np.allclose(np.linalg.norm(array, axis=1), 1, atol=1e-5)):
            raise ValueError("invalid stored embeddings")
        for entry in entries:
            if (entry["source_layer"] not in {"L3", "OUTPUT"} or not isinstance(entry["hits"], int)
                    or entry["hits"] < 0 or not math.isfinite(entry["first_catch_ms"]) or entry["first_catch_ms"] < 0
                    or len(entry["text_hash"]) != 64 or not entry["id"]):
                raise ValueError("invalid metadata")
        self._vectors, self._entries = array.astype(np.float32), entries

    def _check(self) -> None:
        if self._failed:
            raise RuntimeError("memory unavailable")

    def _persist(self) -> None:
        """Replace each file atomically; checksum detects any torn pair on restart."""
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            buffer = io.BytesIO()
            np.save(buffer, self._vectors, allow_pickle=False)
            raw = buffer.getvalue()
            document = {"model": config.EMBEDDING_MODEL, "vectors_sha256": hashlib.sha256(raw).hexdigest(),
                        "entries": self._entries}
            for name, data in (("vectors.npy", raw), ("metadata.json", json.dumps(document).encode())):
                temporary = self.directory / (name + ".tmp")
                temporary.write_bytes(data)
                temporary.replace(self.directory / name)
        except Exception:
            self._failed = True
            raise

    def max_similarity(self, vector: np.ndarray) -> float | None:
        """Return the highest cosine similarity to stored attacks without mutating hits."""
        vector = unit_vector(vector)
        with self._lock:
            self._check()
            if not self._entries:
                return None
            similarities = self._vectors @ vector
            return float(np.clip(np.max(similarities), -1, 1))

    def lookup(self, vector: np.ndarray, *, include_nearest: bool = False) -> dict[str, Any] | None:
        """Find a hit; optionally return the nearest non-hit without incrementing counters."""
        started = perf_counter()
        vector = unit_vector(vector)
        with self._lock:
            self._check()
            if not self._entries:
                return None
            similarities = self._vectors @ vector
            index = int(np.argmax(similarities))
            similarity = float(np.clip(similarities[index], -1, 1))
            if similarity < config.MEMORY_THRESHOLD:
                if include_nearest:
                    return {"similarity": similarity, "matched": False}
                return None
            elapsed = (perf_counter() - started) * 1000
            self._entries[index]["hits"] += 1
            self._persist()
            return {**self._entries[index], "similarity": similarity, "lookup_ms": elapsed, "matched": True}

    def remember(self, vector: np.ndarray, text_hash: str, evidence: str,
                 first_catch_ms: float, *, mocked: bool = False, judge_cached: bool = False) -> str:
        """Only L3 ATTACK or canary-leak evidence can create an entry."""
        if evidence not in {"L3_ATTACK", "CANARY_LEAK"}:
            raise ValueError("unconfirmed memory write")
        vector = unit_vector(vector)
        if len(text_hash) != 64 or not math.isfinite(first_catch_ms) or first_catch_ms < 0:
            raise ValueError("invalid attack metadata")
        with self._lock:
            self._check()
            for entry in self._entries:
                if entry["text_hash"] == text_hash:
                    return entry["id"]
            entry = {"id": uuid4().hex, "text_hash": text_hash, "first_seen": datetime.now(timezone.utc).isoformat(),
                     "hits": 0, "source_layer": "L3" if evidence == "L3_ATTACK" else "OUTPUT",
                     "first_catch_ms": first_catch_ms, "mocked": mocked, "judge_cached": judge_cached}
            self._entries = (self._entries + [entry])[-config.MEMORY_MAX_ENTRIES:]
            self._vectors = np.vstack((self._vectors, vector))[-config.MEMORY_MAX_ENTRIES:]
            self._persist()
            return entry["id"]

    def reset(self) -> None:
        """Explicitly clear just this store; also recover from a corrupt store."""
        with self._lock:
            self._entries = []
            self._vectors = np.empty((0, config.EMBEDDING_DIM), dtype=np.float32)
            self._persist()
            self._failed = False

    def stats(self) -> dict[str, Any]:
        """Return dashboard counts without exposing metadata or vectors."""
        with self._lock:
            return {"size": len(self._entries), "hits": sum(entry["hits"] for entry in self._entries),
                    "available": not self._failed}
