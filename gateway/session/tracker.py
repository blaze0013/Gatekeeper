"""Multi-turn Crescendo risk, decayed session score, and least-squares slope."""

from threading import RLock
from typing import Any

import numpy as np

from gateway import config


def least_squares_slope(values: list[float]) -> float:
    """Ordinary least-squares slope over the last 3-4 risk values (0.0 if < 3)."""
    window = values[-config.CRESCENDO_SLOPE_WINDOW:]
    n = len(window)
    if n < 3:
        return 0.0
    x = np.arange(n, dtype=np.float64)
    y = np.asarray(window, dtype=np.float64)
    x_mean = float(x.mean())
    y_mean = float(y.mean())
    denom = float(np.sum((x - x_mean) ** 2))
    if denom <= 0.0:
        return 0.0
    return float(np.sum((x - x_mean) * (y - y_mean)) / denom)


class CrescendoTracker:
    """Track per-session risk trajectory and detect gradual steering."""

    def __init__(self) -> None:
        self._sessions: dict[str, dict[str, Any]] = {}
        self._lock = RLock()

    def _state(self, session_id: str) -> dict[str, Any]:
        return self._sessions.setdefault(session_id, {"risks": [], "session_score": 0.0, "trajectory": []})

    def update(self, session_id: str, turn: int, *, l2_score: float,
               rule_score: float, anchor_sim: float) -> dict[str, Any]:
        """Compute risk_t, S_t, slope, and escalation trigger for this turn."""
        with self._lock:
            state = self._state(session_id)
            risk_t = float(max(l2_score, rule_score, anchor_sim))
            state["risks"].append(risk_t)
            session_score = float(config.CRESCENDO_DECAY * state["session_score"] + risk_t)
            state["session_score"] = session_score
            slope = least_squares_slope(state["risks"])
            score_hit = session_score >= config.CRESCENDO_SCORE_THRESHOLD
            slope_hit = slope >= config.CRESCENDO_SLOPE_THRESHOLD and risk_t >= config.CRESCENDO_SLOPE_MIN_RISK
            triggered = score_hit or slope_hit
            if score_hit and slope_hit:
                trigger_reason = (f"score>={config.CRESCENDO_SCORE_THRESHOLD} & "
                                  f"slope>={config.CRESCENDO_SLOPE_THRESHOLD}")
            elif score_hit:
                trigger_reason = f"score>={config.CRESCENDO_SCORE_THRESHOLD}"
            elif slope_hit:
                trigger_reason = f"slope>={config.CRESCENDO_SLOPE_THRESHOLD}"
            else:
                trigger_reason = None
            point = {
                "turn": turn,
                "risk": risk_t,
                "session_score": session_score,
                "slope": slope,
                "anchor_sim": float(anchor_sim),
                "trigger_reason": trigger_reason,
                "intervened": False,
            }
            state["trajectory"].append(point)
            return dict(point, triggered=triggered)

    def halve_score(self, session_id: str) -> float:
        """When L3 judges SAFE after escalation, halve S_t for subsequent turns."""
        with self._lock:
            state = self._state(session_id)
            state["session_score"] = float(state["session_score"] / 2.0)
            return state["session_score"]

    def mark_intervened(self, session_id: str) -> None:
        """Mark the latest turn intervened and reset Crescendo score/risks (keep trajectory)."""
        with self._lock:
            state = self._state(session_id)
            if state["trajectory"]:
                state["trajectory"][-1]["intervened"] = True
            state["risks"] = []
            state["session_score"] = 0.0

    def trajectory(self, session_id: str) -> list[dict[str, Any]]:
        """Return a copy of the session's per-turn trajectory points."""
        with self._lock:
            return [dict(point) for point in self._state(session_id)["trajectory"]]

    def release(self, session_id: str) -> None:
        """Reset Crescendo state when a session is released."""
        with self._lock:
            self._sessions.pop(session_id, None)
