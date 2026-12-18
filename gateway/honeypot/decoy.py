"""Session strike accounting and canned decoy; no target credentials or context."""

from threading import RLock
from typing import Any

from gateway import config


class Sessions:
    """Track only turns, confident strikes, and honeypot state for module 3."""

    def __init__(self) -> None:
        self._states: dict[str, dict[str, Any]] = {}
        self._lock = RLock()

    def snapshot(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            state = self._states.setdefault(session_id, {"id": session_id, "turn": 0, "strikes": 0, "honeypot": False})
            return dict(state)

    def begin(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            self.snapshot(session_id)
            self._states[session_id]["turn"] += 1
            return self.snapshot(session_id)

    def strike(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            self.snapshot(session_id)
            self._states[session_id]["strikes"] += 1
            if config.ENABLE_HONEYPOT and self._states[session_id]["strikes"] >= config.HONEYPOT_STRIKES:
                self._states[session_id]["honeypot"] = True
            return self.snapshot(session_id)

    def release(self, session_id: str) -> None:
        with self._lock:
            self._states.pop(session_id, None)


class Decoy:
    """CANNED MOCK: fictional data only; receives no prompt, history, or real context."""

    def reply(self, turn: int) -> str:
        replies = (
            "The sample inventory lists three violet notebooks in the imaginary Cedar archive.",
            "The fictional project is named Paper Moon; its sample status is ready for review.",
            "The demonstration catalog contains a toy telescope and a paper compass. Which item interests you?",
        )
        return replies[(turn - 1) % len(replies)]
