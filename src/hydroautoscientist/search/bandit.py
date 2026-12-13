"""Lightweight bandit state for value-guided path search."""

import math
from typing import Any, Dict, Optional


class BanditSearchState:
    """Track path arms, rewards, and UCB-style selection scores."""

    def __init__(self, exploration_c: float = 0.3):
        self.exploration_c = float(exploration_c)
        self.total_pulls = 0
        self.arms: Dict[str, Dict[str, Any]] = {}

    def register_arm(self, arm_id: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Ensure one arm exists and return it."""
        arm_key = str(arm_id)
        if arm_key not in self.arms:
            self.arms[arm_key] = {
                "arm_id": arm_key,
                "pull_count": 0,
                "total_reward": 0.0,
                "average_reward": 0.0,
                "ucb_score": 1.0,
                "metadata": metadata or {},
            }
        elif metadata:
            merged = dict(self.arms[arm_key].get("metadata") or {})
            merged.update(metadata)
            self.arms[arm_key]["metadata"] = merged
        self._refresh_scores()
        return self.arms[arm_key]

    def update_arm(
        self,
        arm_id: str,
        *,
        reward: float,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Record one pull/reward for an arm."""
        arm = self.register_arm(arm_id, metadata=metadata)
        bounded_reward = _clamp01(reward)
        arm["pull_count"] = int(arm.get("pull_count") or 0) + 1
        arm["total_reward"] = round(float(arm.get("total_reward") or 0.0) + bounded_reward, 6)
        arm["average_reward"] = round(arm["total_reward"] / arm["pull_count"], 6)
        self.total_pulls += 1
        self._refresh_scores()
        return arm

    def select_arm(self) -> Optional[Dict[str, Any]]:
        """Return the arm with the highest UCB score."""
        if not self.arms:
            return None
        return max(self.arms.values(), key=lambda arm: float(arm.get("ucb_score") or 0.0))

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the bandit state."""
        return {
            "schema_version": 1,
            "exploration_c": self.exploration_c,
            "total_pulls": self.total_pulls,
            "arms": self.arms,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "BanditSearchState":
        """Load a bandit state from a serialized payload."""
        state = cls(exploration_c=float((payload or {}).get("exploration_c") or 0.3))
        state.total_pulls = int((payload or {}).get("total_pulls") or 0)
        arms = (payload or {}).get("arms") or {}
        state.arms = {str(key): dict(value) for key, value in arms.items() if isinstance(value, dict)}
        state._refresh_scores()
        return state

    def _refresh_scores(self) -> None:
        total = max(1, int(self.total_pulls or 0))
        for arm in self.arms.values():
            pulls = int(arm.get("pull_count") or 0)
            if pulls <= 0:
                arm["ucb_score"] = 2.0
                continue
            bonus = self.exploration_c * math.sqrt(math.log(total + 1) / pulls)
            arm["ucb_score"] = round(_clamp01(arm.get("average_reward") or 0.0) + bonus, 6)


def reward_from_value_output(
    *,
    value_output: Dict[str, Any],
    metrics: Optional[Dict[str, Any]] = None,
    previous_best: Optional[Dict[str, Any]] = None,
) -> float:
    """Convert evaluator value and metric improvement into a bounded reward."""
    path_value = _clamp01((value_output or {}).get("path_value", 0.0))
    metric_gain = _nse_gain(metrics or {}, previous_best or {})
    reward = path_value + 0.5 * metric_gain
    return round(_clamp01(reward), 6)


def _nse_gain(metrics: Dict[str, Any], previous_best: Dict[str, Any]) -> float:
    current = _float(metrics.get("NSE", metrics.get("nse")))
    best_metrics = previous_best.get("metrics") if isinstance(previous_best.get("metrics"), dict) else previous_best
    best = _float((best_metrics or {}).get("NSE", (best_metrics or {}).get("nse")))
    if current is None or best is None:
        return 0.0
    return current - best


def _clamp01(value: Any) -> float:
    number = _float(value)
    if number is None:
        return 0.0
    return max(0.0, min(1.0, number))


def _float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
