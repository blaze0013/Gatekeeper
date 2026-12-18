"""Bounded in-memory fingerprints: hashes and vectors, never raw attack text."""

from collections import deque
from threading import Lock
from typing import Any


class Fingerprints:
    """Keep recent decoy requests available for inspection without logging secrets."""

    def __init__(self) -> None:
        self._items: deque[dict[str, Any]] = deque(maxlen=5000)
        self._lock = Lock()

    def add(self, event: dict[str, Any]) -> None:
        with self._lock:
            vector = event["embedding"]
            self._items.append({"text_hash": event["text_hash"], "embedding": vector.tolist() if vector is not None else None,
                                "rule_hits": list(event["rule_hits"]), "strikes": event["session"]["strikes"],
                                "session_id": event["session"]["id"], "ts": event["ts"]})

    def count(self, session_id: str) -> int:
        with self._lock:
            return sum(item["session_id"] == session_id for item in self._items)
