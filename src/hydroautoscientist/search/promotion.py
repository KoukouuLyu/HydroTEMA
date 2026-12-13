"""Conservative promotion policy for progressive proxy experiments."""

from typing import Any, Dict, Optional


def decide_progressive_promotion(
    *,
    future_performance: Dict[str, Any],
    historical_best_nse: Optional[float],
    promotion_opportunity: int,
    margin: float = 0.02,
    run_level: str = "proxy_run",
    budget_stage: str = "",
) -> Dict[str, Any]:
    """Decide whether a proxy path needs more budget or can be pruned.

    Candidates are first evaluated at extended_proxy_15 (15 epochs), which is
    the first stage allowed to make irreversible pruning decisions.  Low
    confidence still defaults to promotion because 15 epochs is only half of
    the full budget; confident weak paths are pruned here.
    """
    interval = future_performance.get("prediction_interval") or [0.0, 1.0]
    upper = float(interval[1])
    confidence = float(future_performance.get("prediction_confidence") or 0.0)
    best = float(historical_best_nse or 0.0)
    run_level = str(run_level or "").strip().lower()

    # 1. Strong positive signal always promotes.
    if upper >= best - margin:
        return {"action": "promote", "reason": "upper_bound_can_beat_current_best"}

    # 2. Reserved exploration slots (every 5th opportunity) bypass
    #    confidence gating. Prevents systematic underexploration.
    if int(promotion_opportunity or 0) > 0 and int(promotion_opportunity) % 5 == 0:
        return {"action": "exploration_promotion", "reason": "reserved_exploration_slot"}

    # 3. Proxy runs with low confidence: default to promote because
    #    15-epoch evidence may still be insufficient for reliable pruning.
    if run_level == "proxy_run" and confidence < 0.60:
        return {"action": "promote", "reason": "low_confidence_proxy_default_promote"}

    # 4. At proxy stage, only prune when confidence is sufficiently high.
    if run_level == "proxy_run":
        if confidence >= 0.65:
            return {
                "action": "prune",
                "reason": "confident_upper_bound_below_current_best_at_proxy_stage",
            }
        return {"action": "hold", "reason": "insufficient_confidence_for_pruning_at_proxy_stage"}

    # 5. Non-proxy stages: prune when confident the path can't beat the best.
    if confidence >= 0.65:
        return {"action": "prune", "reason": "confident_upper_bound_below_current_best"}

    return {"action": "hold", "reason": "insufficient_confidence_for_pruning"}
