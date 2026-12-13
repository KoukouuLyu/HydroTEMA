"""Priority scoring for value-guided model path search."""

import math


def compute_search_priority(
    value_score: float,
    policy_prior: float,
    path_trials: int,
    total_trials: int,
    c: float = 0.3,
    alpha: float = 0.8,
    beta: float = 0.2,
) -> float:
    """Compute a simple UCB-style priority for the next model path."""
    value = _clamp01(value_score)
    prior = _clamp01(policy_prior)
    trials = max(0, int(path_trials or 0))
    total = max(0, int(total_trials or 0))

    if trials <= 0:
        exploration_bonus = 1.0
    else:
        exploration_bonus = c * math.sqrt(math.log(total + 1) / trials)

    return round(alpha * value + beta * prior + exploration_bonus, 6)


def _clamp01(value: float) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, numeric))
