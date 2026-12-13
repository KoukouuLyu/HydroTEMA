"""Experience-trained value estimator for value-guided search."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from hydroautoscientist.memory.experience_memory import outcome_label_is_success


class LearnedValueEstimator:
    """Small persisted value model trained from experience replay records."""

    def __init__(self, model: Dict[str, Any]):
        self.model = model

    @classmethod
    def train(cls, experiences: List[Dict[str, Any]]) -> "LearnedValueEstimator":
        """Train a deterministic bucketed value model from experiences."""
        buckets: Dict[str, Dict[str, Any]] = {}
        values = []
        for experience in experiences or []:
            key = _feature_key_from_experience(experience)
            value = _experience_value(experience)
            values.append(value)
            bucket = buckets.setdefault(key, {"count": 0, "total_value": 0.0})
            bucket["count"] += 1
            bucket["total_value"] += value
        learned_buckets = {
            key: {
                "count": bucket["count"],
                "mean_value": round(bucket["total_value"] / max(1, bucket["count"]), 6),
            }
            for key, bucket in buckets.items()
        }
        global_value = round(sum(values) / len(values), 6) if values else 0.5
        return cls(
            {
                "schema_version": 1,
                "model_type": "bucketed_experience_value",
                "trained_experience_count": len(experiences or []),
                "global_mean_value": global_value,
                "buckets": learned_buckets,
                "trained_at": datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
            }
        )

    def predict(
        self,
        *,
        evidence: Dict[str, Any],
        action: Dict[str, Any],
        architecture: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Predict path value from the closest exact feature bucket or global mean."""
        key = _feature_key(
            action_type=(action or {}).get("action_type"),
            architecture_family=(architecture or {}).get("architecture_family"),
            curve_status=((evidence or {}).get("curve_features") or {}).get("convergence_status"),
            physics_bucket=_physics_bucket((evidence or {}).get("physics_diagnostics") or {}),
        )
        bucket = (self.model.get("buckets") or {}).get(key)
        if bucket:
            count = int(bucket.get("count") or 0)
            value = float(bucket.get("mean_value") or 0.5)
        else:
            count = 0
            value = float(self.model.get("global_mean_value") or 0.5)
        total = max(1, int(self.model.get("trained_experience_count") or 0))
        confidence = min(0.9, 0.2 + 0.7 * (count / total)) if count else 0.2
        return {
            "model_type": self.model.get("model_type", "bucketed_experience_value"),
            "feature_key": key,
            "learned_path_value": round(max(0.0, min(1.0, value)), 6),
            "learned_confidence": round(confidence, 6),
            "matched_experience_count": count,
            "trained_experience_count": int(self.model.get("trained_experience_count") or 0),
        }

    def save(self, path: Path) -> Path:
        """Persist the learned model to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.model, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "LearnedValueEstimator":
        """Load a persisted learned model."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload if isinstance(payload, dict) else {})


def _feature_key_from_experience(experience: Dict[str, Any]) -> str:
    early_evidence = experience.get("early_evidence") if isinstance(experience.get("early_evidence"), dict) else {}
    curve_features = experience.get("curve_features") if isinstance(experience.get("curve_features"), dict) else {}
    if not early_evidence and curve_features:
        early_evidence = dict(curve_features)
    physics = {
        key: early_evidence.get(key)
        for key in ("water_balance_error", "peak_flow_bias", "low_flow_bias", "seasonal_bias", "peak_timing_bias")
        if early_evidence.get(key) is not None
    }
    return _feature_key(
        action_type=((experience.get("action") or {}).get("action_type")),
        architecture_family=((experience.get("architecture") or {}).get("architecture_family")),
        curve_status=early_evidence.get("convergence_status"),
        physics_bucket=_physics_bucket(physics),
    )


def _feature_key(
    *,
    action_type: Any,
    architecture_family: Any,
    curve_status: Any,
    physics_bucket: str,
) -> str:
    parts = [
        str(action_type or "unknown").strip().lower(),
        str(architecture_family or "unknown").strip().lower(),
        str(curve_status or "unknown").strip().lower(),
        physics_bucket,
    ]
    return "|".join(parts)


def _experience_value(experience: Dict[str, Any]) -> float:
    evaluator_output = experience.get("evaluator_output") if isinstance(experience.get("evaluator_output"), dict) else {}
    if evaluator_output.get("path_value") is not None:
        return _clamp01(evaluator_output.get("path_value"))
    return 1.0 if outcome_label_is_success(experience.get("outcome_label")) else 0.0


def _physics_bucket(physics: Dict[str, Any]) -> str:
    values = [
        abs(_float(physics.get(key), 0.0))
        for key in ("water_balance_error", "peak_flow_bias", "low_flow_bias", "seasonal_bias", "peak_timing_bias")
        if physics.get(key) is not None
    ]
    if not values:
        return "physics_unknown"
    mean = sum(values) / len(values)
    if mean <= 0.10:
        return "physics_good"
    if mean <= 0.30:
        return "physics_mixed"
    return "physics_weak"


def _clamp01(value: Any) -> float:
    return max(0.0, min(1.0, _float(value, 0.0)))


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
