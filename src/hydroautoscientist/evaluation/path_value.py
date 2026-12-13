"""Rule-based path value estimator for value-guided search."""

import json
from pathlib import Path
from typing import Any, Dict, Optional


class PathValueEstimator:
    """Estimate future value of a model path from early evidence."""

    HARD_PROXY_NSE_FLOOR = 0.10
    SOFT_PROXY_NSE_FLOOR = 0.25

    DEFAULT_COMPONENT_WEIGHTS = {
        "metrics": 0.30,
        "future": 0.20,
        "curve": 0.18,
        "physics": 0.15,
        "memory": 0.07,
        "novelty": 0.05,
        "runtime_cost": 0.03,
        "risk": 0.03,
    }

    def __init__(self, calibration_artifact: Optional[Dict[str, Any] | str | Path] = None):
        self._calibration_artifact = self._load_calibration_artifact(calibration_artifact)

    def estimate_path_value(
        self,
        *,
        evidence: Dict[str, Any],
        historical_best: Optional[Dict[str, Any]] = None,
        memory_support: Optional[Dict[str, Any]] = None,
        path_history: Optional[Dict[str, Any]] = None,
        attribution_mode: str = "physical",
    ) -> Dict[str, Any]:
        """Documented API alias for value-guided path scoring."""
        return self.estimate(
            evidence=evidence,
            historical_best=historical_best,
            memory_support=memory_support,
            path_history=path_history,
            attribution_mode=attribution_mode,
        )

    def estimate(
        self,
        *,
        evidence: Dict[str, Any],
        historical_best: Optional[Dict[str, Any]] = None,
        memory_support: Optional[Dict[str, Any]] = None,
        path_history: Optional[Dict[str, Any]] = None,
        difficulty_multiplier: float = 1.0,
        attribution_mode: str = "physical",
    ) -> Dict[str, Any]:
        """Return a standardized value-guided Evaluator output.

        *difficulty_multiplier* (1.0 = baseline, up to ~2.5 = hardest)
        relaxes proxy quality gates for hydrologically challenging basins
        where even well-trained models systematically underperform.
        """
        evidence = dict(evidence or {})
        failure = evidence.get("failure")
        if failure:
            if self._is_scientific_failure(failure):
                return self._scientific_failure_output(evidence, failure)
            return self._engineering_failure_output(evidence, failure)
        static_check = evidence.get("static_check") or {}
        if evidence.get("run_level") == "static_check" and static_check.get("passed") is True:
            return {
                "evaluator_output_id": f"value_{evidence.get('state_id') or 'unknown'}",
                "state_id": evidence.get("state_id"),
                "path_id": evidence.get("path_id") or _path_id_from_state(evidence.get("state_id")),
                "iteration": evidence.get("iteration"),
                "path_value": 0.5,
                "value_confidence": 0.6,
                "decision": "request_diagnostic",
                "budget_level": "proxy_run",
                "main_reason": "Static checks passed; request a proxy run before judging scientific value.",
                "diagnosis": {
                    "performance_status": "unknown",
                    "curve_status": "unknown",
                    "physics_status": "unknown",
                    "risk": "insufficient_runtime_evidence",
                    **self._failure_attribution_diagnosis(evidence),
                },
                "recommended_next_actions": [
                    {"action_type": "diagnostic_only", "target": "proxy_run", "suggestion": "run a low-cost proxy experiment"}
                ],
                "redesign_target": None,
                "navigator_gain_signals": self._navigator_gain_signals(
                    decision="request_diagnostic",
                    path_value=0.5,
                    future_score=0.5,
                    curve_score=0.5,
                    physics_score=0.5,
                    runtime_cost_score=0.0,
                    risk_score=0.5,
                    novelty_score=0.5,
                ),
                "prune_reason": None,
                "evidence_summary": "static_check_passed",
            }

        attribution_mode = str(attribution_mode or "physical").strip().lower()
        if attribution_mode not in {"physical", "metric_only"}:
            attribution_mode = "physical"
        metrics = evidence.get("metric_snapshot") or {}
        curve = evidence.get("curve_features") or {}
        logged_physics = evidence.get("physics_diagnostics") or {}
        physics = logged_physics if attribution_mode == "physical" else {}
        memory_support = memory_support or {}
        path_history = path_history or {}
        search_budget_exhausted = bool(
            path_history.get("search_budget_exhausted")
            or (evidence.get("diagnosis") or {}).get("search_budget_exhausted")
        )
        failure_gate = self._failure_attribution_gate(evidence, path_history, curve)

        metric_score = self._score_metrics(metrics, historical_best=historical_best)
        curve_score = self._score_curve(curve)
        physics_score = self._score_physics(physics)
        similar_success_rate = memory_support.get("similar_success_rate")
        memory_score = 0.5 if similar_success_rate is None else _clamp01(similar_success_rate)
        novelty_score = self._score_novelty(path_history)
        runtime_cost_score = self._score_runtime_cost(evidence.get("runtime_cost") or {})
        risk_score = self._score_risk(
            curve_score,
            physics_score,
            use_physics=attribution_mode == "physical",
        )
        future_performance = evidence.get("future_performance") or {}
        promotion = evidence.get("promotion") or {}
        future_score = _clamp01(future_performance.get("predicted_full_nse", metric_score))
        proxy_quality_gate = self._proxy_quality_gate(
            run_level=str(evidence.get("run_level") or ""),
            budget_stage=str(evidence.get("budget_stage") or ""),
            metrics=metrics,
            curve=curve,
            curve_series=evidence.get("curve_series") or {},
            physics=physics,
            future_performance=future_performance,
            promotion=promotion,
            observed_epochs=evidence.get("observed_epochs"),
            difficulty_multiplier=difficulty_multiplier,
        )
        learned_prediction = memory_support.get("learned_value_prediction") if isinstance(memory_support.get("learned_value_prediction"), dict) else {}
        learned_value = _clamp01(learned_prediction.get("learned_path_value", 0.5))
        learned_confidence = _clamp01(learned_prediction.get("learned_confidence", 0.0))
        learned_weight = min(0.20, 0.20 * learned_confidence)
        rule_weight = 1.0 - learned_weight
        component_weights, value_calibration = self._component_weights(
            attribution_mode=attribution_mode
        )

        # Branch history penalty: only applies when evidence comes from full_run.
        # Proxy-stage "failures" are excluded because they don't reflect true
        # architectural capability — they were prematurely aborted.
        branch_history_penalty = 0.0
        run_level = str(evidence.get("run_level") or "").strip().lower()
        if run_level == "full_run":
            should_avoid = bool((path_history or {}).get("should_avoid_branch"))
            matching_failed = int((path_history or {}).get("matching_failed_attempts") or 0)
            if should_avoid or matching_failed >= 3:
                branch_history_penalty = min(0.25, matching_failed * 0.05)
            should_stop = bool((path_history or {}).get("should_stop_finetune"))
            if should_stop:
                branch_history_penalty = max(branch_history_penalty, 0.15)

        rule_value = _clamp01(
            component_weights["metrics"] * metric_score
            + component_weights["future"] * future_score
            + component_weights["curve"] * curve_score
            + component_weights["physics"] * physics_score
            + component_weights["memory"] * memory_score
            + component_weights["novelty"] * (novelty_score - 0.5)
            - component_weights["runtime_cost"] * runtime_cost_score
            - component_weights["risk"] * risk_score
            - branch_history_penalty
        )
        path_value = round(
            rule_weight * rule_value + learned_weight * learned_value,
            4,
        )
        confidence = self._confidence(evidence, metrics, curve, physics)
        path_history = path_history or {}
        fine_tune_attempts = int(path_history.get("fine_tune_attempts") or 0)
        best_previous_value = float(path_history.get("best_previous_value") or 0.0)
        decision = self._decide(
            path_value,
            confidence,
            curve_score,
            physics_score,
            search_budget_exhausted,
            promotion=promotion,
            fine_tune_attempts=fine_tune_attempts,
            metric_score=metric_score,
            best_previous_value=best_previous_value,
            proxy_quality_gate=proxy_quality_gate,
        )
        if failure_gate.get("active"):
            decision = str(failure_gate.get("decision") or "local_redesign")
        prune_reason = None
        if decision == "prune":
            promotion_reason = (
                promotion.get("reason")
                if promotion.get("action") == "prune"
                else None
            )
            prune_reason = (
                promotion_reason
                or proxy_quality_gate.get("reason")
                or "low value with sufficient confidence"
            )
        effective_promotion = self._effective_promotion(
            promotion=promotion,
            decision=decision,
            proxy_quality_gate=proxy_quality_gate,
        )
        diagnosis = {
            "performance_status": self._status(metric_score),
            "curve_status": curve.get("convergence_status") or "unknown",
            "physics_status": (
                self._physics_status(physics, physics_score)
                if attribution_mode == "physical"
                else "logged_not_used"
            ),
            "physics_used_in_decision": attribution_mode == "physical",
            "attribution_mode": attribution_mode,
            "risk": self._risk(
                curve_score,
                physics_score,
                use_physics=attribution_mode == "physical",
            ),
            "risk_score": risk_score,
            "novelty_score": novelty_score,
            "runtime_cost_score": runtime_cost_score,
            "search_budget_exhausted": search_budget_exhausted,
            "proxy_quality_gate": proxy_quality_gate,
        }
        diagnosis.update(self._failure_attribution_diagnosis(evidence))
        if failure_gate.get("applicable"):
            diagnosis["failure_attribution_gate"] = failure_gate
        if value_calibration:
            diagnosis["value_calibration"] = value_calibration

        output = {
            "evaluator_output_id": f"value_{evidence.get('state_id') or 'unknown'}",
            "state_id": evidence.get("state_id"),
            "path_id": evidence.get("path_id") or _path_id_from_state(evidence.get("state_id")),
            "iteration": evidence.get("iteration"),
            "path_value": path_value,
            "value_confidence": confidence,
            "decision": decision,
            "budget_level": self._budget_level(decision),
            "main_reason": self._main_reason(
                decision,
                path_value,
                metric_score,
                curve_score,
                physics_score,
                attribution_mode=attribution_mode,
            ),
            "diagnosis": diagnosis,
            "recommended_next_actions": self._recommended_actions(decision),
            "redesign_target": None,
            "navigator_gain_signals": self._navigator_gain_signals(
                decision=decision,
                path_value=path_value,
                future_score=future_score,
                curve_score=curve_score,
                physics_score=physics_score,
                runtime_cost_score=runtime_cost_score,
                risk_score=risk_score,
                novelty_score=novelty_score,
                failure_attribution_gate=failure_gate,
            ),
            "prune_reason": prune_reason,
            "future_performance": future_performance,
            "promotion": effective_promotion,
            "evidence_summary": (
                f"attribution_mode={attribution_mode}, metric_score={metric_score:.3f}, "
                f"curve_score={curve_score:.3f}, physics_score={physics_score:.3f}, "
                f"future_score={future_score:.3f}, promotion={effective_promotion.get('action') or '-'}, "
                f"novelty_score={novelty_score:.3f}, runtime_cost_score={runtime_cost_score:.3f}, "
                f"risk_score={risk_score:.3f}, learned_value={learned_value:.3f}, learned_weight={learned_weight:.3f}, "
                f"branch_history_penalty={branch_history_penalty:.3f}"
            ),
        }
        if value_calibration:
            output["value_components"] = {
                "calibration_source": value_calibration.get("source"),
                "weights": dict(component_weights),
                "scores": {
                    "metrics": round(metric_score, 6),
                    "future": round(future_score, 6),
                    "curve": round(curve_score, 6),
                    "physics": round(physics_score, 6),
                    "memory": round(memory_score, 6),
                    "novelty": round(novelty_score, 6),
                    "runtime_cost": round(runtime_cost_score, 6),
                    "risk": round(risk_score, 6),
                },
                "rule_value": round(rule_value, 6),
                "learned_value": round(learned_value, 6),
                "learned_weight": round(learned_weight, 6),
                "branch_history_penalty": round(branch_history_penalty, 6),
            }
        if learned_prediction:
            output["learned_value_prediction"] = learned_prediction
        return output

    def _load_calibration_artifact(self, artifact: Optional[Dict[str, Any] | str | Path]) -> Dict[str, Any]:
        if artifact is None:
            return {}
        if isinstance(artifact, (str, Path)):
            path = Path(artifact)
            if not path.exists():
                return {}
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return {}
            artifact = loaded if isinstance(loaded, dict) else {}
        if not isinstance(artifact, dict):
            return {}
        if str(artifact.get("status") or "").strip().lower() != "published":
            return {}
        weights = artifact.get("component_weights")
        if not isinstance(weights, dict):
            return {}
        return dict(artifact)

    def _component_weights(
        self,
        *,
        attribution_mode: str = "physical",
    ) -> tuple[Dict[str, float], Optional[Dict[str, Any]]]:
        weights = dict(self.DEFAULT_COMPONENT_WEIGHTS)
        artifact = self._calibration_artifact
        calibration = None
        if artifact:
            artifact_weights = (
                artifact.get("component_weights")
                if isinstance(artifact.get("component_weights"), dict)
                else {}
            )
            for key in weights:
                if artifact_weights.get(key) is not None:
                    weights[key] = max(0.0, _float(artifact_weights.get(key), weights[key]))
            calibration = {
                "source": artifact.get("source") or "factor_analysis",
                "status": artifact.get("status"),
                "factor_count": artifact.get("factor_count"),
                "factor_labels": list(artifact.get("factor_labels") or []),
            }
        if attribution_mode == "metric_only":
            transferable = ("metrics", "future", "curve", "memory")
            transferable_total = sum(weights[key] for key in transferable)
            positive_total = transferable_total + weights["physics"]
            scale = positive_total / transferable_total if transferable_total > 0.0 else 1.0
            for key in transferable:
                weights[key] *= scale
            weights["physics"] = 0.0
        return weights, calibration

    def _effective_promotion(
        self,
        *,
        promotion: Dict[str, Any],
        decision: str,
        proxy_quality_gate: Dict[str, Any],
    ) -> Dict[str, Any]:
        promotion = dict(promotion or {})
        if decision == "promote_budget" and proxy_quality_gate.get("requires_extended_evidence"):
            return {
                "action": "promote",
                "reason": "initial_proxy_requires_extended_evidence",
                "original_action": promotion.get("action"),
                "original_reason": promotion.get("reason"),
            }
        return promotion

    def _engineering_failure_output(self, evidence: Dict[str, Any], failure: Any) -> Dict[str, Any]:
        return {
            "evaluator_output_id": f"value_{evidence.get('state_id') or 'unknown'}",
            "state_id": evidence.get("state_id"),
            "path_id": evidence.get("path_id") or _path_id_from_state(evidence.get("state_id")),
            "iteration": evidence.get("iteration"),
            "path_value": 0.05,
            "value_confidence": 0.9,
            "decision": "fix_engineering_failure",
            "budget_level": "diagnostic_only",
            "main_reason": "Experiment evidence reports an engineering failure before scientific value can be judged.",
            "diagnosis": {
                "performance_status": "unknown",
                "curve_status": "unknown",
                "physics_status": "unknown",
                "risk": "engineering_failure",
                **self._failure_attribution_diagnosis(evidence),
            },
            "recommended_next_actions": [
                {"action_type": "diagnostic_only", "target": "runtime_failure", "suggestion": "fix the reported failure first"}
            ],
            "redesign_target": None,
            "navigator_gain_signals": self._navigator_gain_signals(
                decision="fix_engineering_failure",
                path_value=0.05,
                future_score=0.05,
                curve_score=0.0,
                physics_score=0.2,
                runtime_cost_score=0.2,
                risk_score=0.8,
                novelty_score=0.2,
            ),
            "prune_reason": None,
            "failure": failure,
        }

    def _scientific_failure_output(self, evidence: Dict[str, Any], failure: Any) -> Dict[str, Any]:
        return {
            "evaluator_output_id": f"value_{evidence.get('state_id') or 'unknown'}",
            "state_id": evidence.get("state_id"),
            "path_id": evidence.get("path_id") or _path_id_from_state(evidence.get("state_id")),
            "iteration": evidence.get("iteration"),
            "path_value": 0.25,
            "value_confidence": 0.85,
            "decision": "local_redesign",
            "budget_level": "diagnostic_or_redesign",
            "main_reason": "Experiment evidence reports a scientific path failure; redesign the weak hypothesis rather than fixing runtime plumbing.",
            "diagnosis": {
                "performance_status": "weak",
                "curve_status": "unknown",
                "physics_status": "weak",
                "risk": "scientific_failure",
                **self._failure_attribution_diagnosis(evidence),
            },
            "recommended_next_actions": [
                {"action_type": "local_redesign", "target": "scientific_hypothesis", "suggestion": "change the failing model component"}
            ],
            "redesign_target": None,
            "navigator_gain_signals": self._navigator_gain_signals(
                decision="local_redesign",
                path_value=0.25,
                future_score=0.25,
                curve_score=0.2,
                physics_score=0.25,
                runtime_cost_score=0.05,
                risk_score=0.85,
                novelty_score=0.7,
            ),
            "prune_reason": None,
            "failure": failure,
        }

    def _is_scientific_failure(self, failure: Any) -> bool:
        if not isinstance(failure, dict):
            return False
        return (
            failure.get("is_scientific_failure") is True
            or str(failure.get("failure_category") or "").strip().lower() == "scientific_failure"
            or str(failure.get("failure_type") or "").strip().lower() == "scientific_failure"
        )

    def _failure_attribution_diagnosis(self, evidence: Dict[str, Any]) -> Dict[str, Any]:
        attribution = evidence.get("failure_attribution")
        if not isinstance(attribution, dict) or not attribution:
            return {}
        return {"failure_attribution": attribution}

    def _failure_attribution_gate(
        self,
        evidence: Dict[str, Any],
        path_history: Dict[str, Any],
        curve: Dict[str, Any],
    ) -> Dict[str, Any]:
        attribution = evidence.get("failure_attribution")
        if not isinstance(attribution, dict) or not attribution:
            return {"applicable": False, "active": False}
        normalized_level = str(evidence.get("run_level") or "").strip().lower()
        budget_stage = str(evidence.get("budget_stage") or "").strip().lower()
        if normalized_level != "full_run" and budget_stage != "full_run":
            return {"applicable": True, "active": False, "reason": "not_full_run"}
        confidence = _clamp01(attribution.get("confidence", 0.0))
        locked = bool(attribution.get("locked"))
        primary_cause = str(attribution.get("primary_cause") or "").strip().lower()
        structural_causes = {
            "physical_constraint_insufficient",
            "missing_process_representation",
            "weak_peak_flow_response",
            "weak_low_flow_response",
            "water_balance_violation",
            "data_support_gap",
        }
        if not locked or confidence < 0.75 or primary_cause not in structural_causes:
            return {
                "applicable": True,
                "active": False,
                "reason": "attribution_not_locked_structural_failure",
                "primary_cause": primary_cause,
                "confidence": confidence,
                "locked": locked,
            }
        curve_status = str(curve.get("convergence_status") or curve.get("status") or "").strip().lower()
        tuning_exhausted = bool(
            path_history.get("fine_tune_space_exhausted")
            or path_history.get("should_stop_finetune")
            or path_history.get("search_budget_exhausted")
        )
        plateaued = curve_status in {"plateau", "degrading", "overfitting"}
        active = tuning_exhausted or plateaued
        return {
            "applicable": True,
            "active": active,
            "reason": (
                "locked_structural_failure_after_tuning_exhausted"
                if active and tuning_exhausted
                else "locked_structural_failure_after_plateau"
                if active
                else "locked_structural_failure_but_training_not_exhausted"
            ),
            "decision": "local_redesign" if active else None,
            "primary_cause": primary_cause,
            "confidence": confidence,
            "locked": locked,
            "curve_status": curve_status,
            "tuning_exhausted": tuning_exhausted,
        }

    def _score_metrics(self, metrics: Dict[str, Any], historical_best: Optional[Dict[str, Any]]) -> float:
        nse = _clamp01(metrics.get("NSE", metrics.get("nse", 0.0)))
        kge = _clamp01(metrics.get("KGE", metrics.get("kge", 0.0)))
        bias_value = metrics.get("Bias", metrics.get("Beta-NSE", metrics.get("bias", 0.0)))
        bias_score = max(0.0, 1.0 - abs(_float(bias_value, 0.0)))
        score = 0.55 * nse + 0.30 * kge + 0.15 * bias_score
        best_metrics = (historical_best or {}).get("metrics") or {}
        best_nse = best_metrics.get("NSE")
        if best_nse is not None and nse >= max(0.0, _float(best_nse, 0.0) - 0.03):
            score += 0.05
        return _clamp01(score)

    def _score_curve(self, curve: Dict[str, Any]) -> float:
        if not curve:
            return 0.5
        val_slope = _float(curve.get("val_loss_slope"), 0.0)
        gap = abs(_float(curve.get("generalization_gap"), 0.0))
        status = str(curve.get("convergence_status") or "").strip().lower()
        slope_score = 0.9 if val_slope < -0.001 else 0.1 if val_slope > 0.001 else 0.5
        gap_score = max(0.0, 1.0 - 2.0 * gap)
        status_score = {
            "still_improving": 1.0,
            "stable": 0.75,
            "plateau": 0.45,
            "degrading": 0.05,
        }.get(status, 0.5)
        return _clamp01((slope_score + gap_score + status_score) / 3.0)

    def _score_physics(self, physics: Dict[str, Any]) -> float:
        if not self._physics_reliable(physics):
            return 0.5
        penalties = []
        for key in ("water_balance_error", "peak_flow_bias", "low_flow_bias", "seasonal_bias", "peak_timing_bias"):
            if physics.get(key) is not None:
                penalties.append(min(1.0, abs(_float(physics.get(key), 0.0)) * 2.0))
        # Also incorporate multi-event timing bias if available as a structured dict
        timing = physics.get("peak_timing_bias")
        if isinstance(timing, dict) and timing.get("status") == "available":
            mean_timing = _float(timing.get("mean_timing_bias"), 0.0)
            if abs(mean_timing) > 0.0:
                penalties.append(min(1.0, abs(mean_timing) * 2.0))
        if not penalties:
            return 0.5
        return _clamp01(1.0 - sum(penalties) / len(penalties))

    def _physics_reliable(self, physics: Dict[str, Any]) -> bool:
        if not physics:
            return False
        status = str(physics.get("status") or "").strip().lower()
        if status == "unavailable" or physics.get("reliable") is False:
            return False
        return any(physics.get(key) is not None for key in ("water_balance_error", "peak_flow_bias", "low_flow_bias", "seasonal_bias", "peak_timing_bias"))

    def _physics_status(self, physics: Dict[str, Any], physics_score: float) -> str:
        if not self._physics_reliable(physics):
            return "unavailable"
        return self._status(physics_score)

    def _score_novelty(self, path_history: Dict[str, Any]) -> float:
        if path_history.get("novelty_score") is not None:
            return _clamp01(path_history.get("novelty_score"))
        if path_history.get("num_trials") is None:
            return 0.5
        return _clamp01(1.0 / (1.0 + max(0.0, _float(path_history.get("num_trials"), 0.0))))

    def _score_runtime_cost(self, runtime_cost: Dict[str, Any]) -> float:
        minutes = max(0.0, _float(runtime_cost.get("minutes"), 0.0))
        gpu_memory_gb = max(0.0, _float(runtime_cost.get("gpu_memory_gb"), 0.0))
        return _clamp01(max(minutes / 240.0, gpu_memory_gb / 24.0))

    def _score_risk(
        self,
        curve_score: float,
        physics_score: float,
        *,
        use_physics: bool = True,
    ) -> float:
        if not use_physics:
            return _clamp01(1.0 - curve_score)
        return _clamp01(max(1.0 - curve_score, 1.0 - physics_score))

    def _confidence(
        self,
        evidence: Dict[str, Any],
        metrics: Dict[str, Any],
        curve: Dict[str, Any],
        physics: Dict[str, Any],
    ) -> float:
        run_level = str(evidence.get("run_level") or "").strip()
        base = {"static_check": 0.55, "proxy_run": 0.70, "full_run": 0.85}.get(run_level, 0.60)
        completeness = 0.0
        if metrics:
            completeness += 0.06
        if curve:
            completeness += 0.05
        if self._physics_reliable(physics):
            completeness += 0.04
        return round(_clamp01(base + completeness), 4)

    def _decide(
        self,
        path_value: float,
        confidence: float,
        curve_score: float,
        physics_score: float,
        search_budget_exhausted: bool = False,
        promotion: Optional[Dict[str, Any]] = None,
        fine_tune_attempts: int = 0,
        best_previous_value: float = 0.0,
        metric_score: float = 0.0,
        proxy_quality_gate: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Route the path to the next search action.

        Two-stage decision logic:
        1. **Progressive budget** (proxy/extended_proxy): the promotion
           policy controls whether to promote to the next budget stage.
           Returns ``promote_budget`` (add epochs only, no hyperparameter
           changes).
        2. **Fine-tune** (full_run): after full training, evaluate whether
           hyperparameter tuning is likely to improve performance.  Applies
           a diminishing-returns check — after 3+ fine-tune attempts with
           less than 0.02 improvement, returns ``local_redesign``.
        """
        promotion = promotion or {}
        proxy_quality_gate = proxy_quality_gate or {}
        if search_budget_exhausted:
            return "stop"
        # ---- Progressive budget (proxy stages) ----
        if promotion.get("action") in {"promote", "exploration_promotion"}:
            return "promote_budget"
        if promotion.get("action") == "prune":
            return "prune"
        if promotion.get("action") == "hold":
            return "request_diagnostic"
        # The quality gate is retained as an auditable fallback only when the
        # calibrated promotion policy produced no action. It must not veto a
        # UCB or reserved-exploration promotion.
        if proxy_quality_gate.get("requires_extended_evidence"):
            return "promote_budget"
        if proxy_quality_gate.get("passed") is False:
            return "prune"
        # ---- Full-run stage: fine-tune vs redesign ----
        if path_value <= 0.35 and confidence >= 0.65:
            return "prune"
        if path_value >= 0.60 and physics_score < 0.45:
            return "add_physics_constraint"
        # Diminishing-returns gate: if we've already fine-tuned several times
        # without meaningful gain, stop tuning and redirect to architecture
        # redesign.
        if fine_tune_attempts >= 3 and path_value <= best_previous_value + 0.02:
            return "local_redesign"
        if fine_tune_attempts >= 2 and curve_score < 0.50:
            return "local_redesign"
        if path_value >= 0.62 and curve_score >= 0.55:
            return "continue_fine_tune"
        if physics_score < 0.45:
            return "local_redesign"
        if path_value >= 0.50:
            return "request_diagnostic"
        return "local_redesign"

    def _budget_level(self, decision: str) -> str:
        if decision == "promote_budget":
            return "proxy_or_full"
        if decision == "continue_fine_tune":
            return "promote_to_full"
        if decision == "stop":
            return "final_report"
        return "diagnostic_or_redesign"

    def _proxy_quality_gate(
        self,
        *,
        run_level: str,
        budget_stage: str,
        metrics: Dict[str, Any],
        curve: Dict[str, Any],
        curve_series: Dict[str, Any],
        physics: Dict[str, Any],
        future_performance: Dict[str, Any],
        promotion: Dict[str, Any],
        observed_epochs: Any = None,
        difficulty_multiplier: float = 1.0,
    ) -> Dict[str, Any]:
        """Hard-prune weak proxy evidence unless an early curve merits one more stage.

        *difficulty_multiplier* relaxes NSE floors and zero-flow-gap
        thresholds for hydrologically challenging basins so that
        structurally adequate models are not prematurely killed.
        """
        normalized_level = str(run_level or "").strip().lower()
        if normalized_level not in {"proxy_run", "extended_proxy", "extended_proxy_run"}:
            return {"passed": True, "reason": None, "applicable": False}

        normalized_stage = str(budget_stage or "").strip().lower()
        nse = _optional_float(metrics.get("NSE", metrics.get("nse")))
        kge = _optional_float(metrics.get("KGE", metrics.get("kge")))

        dm = max(1.0, float(difficulty_multiplier))
        # NSE floors: relax proportionally to difficulty (arid basins
        # systematically score lower even with correct process structure).
        hard_nse_floor = max(-0.05, self.HARD_PROXY_NSE_FLOOR - 0.10 * (dm - 1.0))
        soft_nse_floor = max(0.05, self.SOFT_PROXY_NSE_FLOOR - 0.20 * (dm - 1.0))
        gate: Dict[str, Any] = {
            "passed": True,
            "reason": None,
            "applicable": True,
            "nse": nse,
            "kge": kge,
            "hard_nse_floor": hard_nse_floor,
            "soft_nse_floor": soft_nse_floor,
        }
        failed_reason: Optional[str] = None
        hard_failure = False
        if nse is not None and nse < hard_nse_floor:
            failed_reason = "weak_proxy_metrics"
            hard_failure = True
        elif nse is not None and nse < soft_nse_floor:
            failed_reason = "weak_proxy_metrics"
        elif nse is not None and kge is not None and nse < 0.35 and kge <= 0.10:
            failed_reason = "weak_proxy_metrics"
            if kge < 0.0:
                hard_failure = True

        flow = physics.get("flow_diagnostics") if isinstance(physics.get("flow_diagnostics"), dict) else {}
        if not flow and isinstance(physics.get("dryland_diagnostics"), dict):
            flow = physics.get("dryland_diagnostics") or {}
        obs_zero = _optional_float(flow.get("zero_flow_frequency_obs"))
        pred_zero = _optional_float(flow.get("zero_flow_frequency_pred"))
        # Basins with high natural zero-flow frequency (arid, ephemeral)
        # are expected to show larger absolute gaps — relax thresholds
        # proportionally to difficulty.
        zero_flow_threshold = max(0.25, 0.25 + 0.20 * (dm - 1.0))
        zero_flow_hard = max(0.45, 0.45 + 0.25 * (dm - 1.0))
        if obs_zero is not None and pred_zero is not None:
            gap = round(obs_zero - pred_zero, 6)
            gate["zero_flow_frequency_gap"] = gap
            gate["zero_flow_threshold"] = round(zero_flow_threshold, 3)
            if failed_reason is None and nse is not None and nse < 0.35 and gap >= zero_flow_threshold:
                failed_reason = "zero_flow_frequency_mismatch"
                hard_failure = gap >= zero_flow_hard
        if failed_reason is None:
            return gate

        if not hard_failure and self._improving_proxy_grace_applies(
            budget_stage=normalized_stage,
            nse=nse,
            kge=kge,
            curve=curve,
            curve_series=curve_series,
            future_performance=future_performance,
            promotion=promotion,
            observed_epochs=observed_epochs,
            zero_flow_frequency_gap=gate.get("zero_flow_frequency_gap"),
            difficulty_multiplier=dm,
        ):
            gate["passed"] = True
            gate["reason"] = (
                "soft_proxy_metrics_with_future_potential"
                if failed_reason == "weak_proxy_metrics" and nse is not None and nse < soft_nse_floor
                else "improving_proxy_grace"
            )
            gate["deferred_reason"] = failed_reason
            gate["grace_applied"] = True
            return gate

        if failed_reason == "weak_proxy_metrics" and self._short_proxy_requires_extended_evidence(
            budget_stage=normalized_stage,
            curve=curve,
            curve_series=curve_series,
            observed_epochs=observed_epochs,
        ):
            gate["passed"] = True
            gate["reason"] = "initial_proxy_requires_extended_evidence"
            gate["deferred_reason"] = failed_reason
            gate["requires_extended_evidence"] = True
            return gate

        gate["passed"] = False
        gate["reason"] = failed_reason
        return gate

    def _short_proxy_requires_extended_evidence(
        self,
        *,
        budget_stage: str,
        curve: Dict[str, Any],
        curve_series: Dict[str, Any],
        observed_epochs: Any = None,
    ) -> bool:
        """Keep a successful initial screen from becoming permanent prune evidence."""
        if budget_stage != "proxy_5":
            return False
        epochs = (curve_series or {}).get("epochs") if isinstance(curve_series, dict) else []
        try:
            epoch_count = int(observed_epochs or len(epochs or []))
        except (TypeError, ValueError):
            epoch_count = len(epochs or [])
        if epoch_count <= 0 or epoch_count > 5:
            return False
        status = str((curve or {}).get("convergence_status") or "").strip().lower()
        return status in {"undertrained", "still_improving"}

    def _improving_proxy_grace_applies(
        self,
        *,
        budget_stage: str,
        nse: Optional[float],
        kge: Optional[float],
        curve: Dict[str, Any],
        curve_series: Dict[str, Any],
        future_performance: Dict[str, Any],
        promotion: Dict[str, Any],
        observed_epochs: Any = None,
        zero_flow_frequency_gap: Optional[float] = None,
        difficulty_multiplier: float = 1.0,
    ) -> bool:
        if budget_stage != "proxy_5":
            return False
        if str((promotion or {}).get("action") or "") not in {"promote", "exploration_promotion"}:
            return False
        dm = max(1.0, float(difficulty_multiplier))
        # Relax the extreme-NSE cutoff for difficult basins.
        if nse is None or nse < _dm_scale(-0.50, dm, floor=-1.50):
            return False
        if kge is not None and kge < _dm_scale(-0.25, dm, floor=-1.00):
            return False
        # Zero-flow hard gap: keep strict even for difficult basins —
        # a model that never predicts zero flow in an ephemeral basin
        # is structurally broken.
        if zero_flow_frequency_gap is not None and zero_flow_frequency_gap >= max(0.45, 0.45 + 0.25 * (dm - 1.0)):
            return False

        status = str((curve or {}).get("convergence_status") or "").strip().lower()
        if status not in {"undertrained", "still_improving"}:
            return False

        epochs = curve_series.get("epochs") if isinstance(curve_series, dict) else []
        val_nse = curve_series.get("val_nse") if isinstance(curve_series, dict) else []
        try:
            epoch_count = int(observed_epochs or len(epochs or []) or len(val_nse or []))
        except (TypeError, ValueError):
            epoch_count = len(val_nse or [])
        if epoch_count < 3:
            return False
        if not isinstance(val_nse, list) or len(val_nse) < 3:
            return False
        val_nse_values = [_optional_float(value) for value in val_nse]
        if any(value is None for value in val_nse_values):
            return False
        latest_nse = float(val_nse_values[-1])
        first_nse = float(val_nse_values[0])
        if latest_nse + 1e-9 < max(float(value) for value in val_nse_values):
            return False

        nse_slope = _optional_float((curve or {}).get("nse_slope"))
        val_loss_slope = _optional_float((curve or {}).get("val_loss_slope"))
        train_loss_slope = _optional_float((curve or {}).get("train_loss_slope"))
        improving_nse = (nse_slope is not None and nse_slope >= 0.015) or latest_nse - first_nse >= 0.05
        improving_loss = (
            (val_loss_slope is None and train_loss_slope is None)
            or (val_loss_slope is not None and val_loss_slope < 0.0)
            or (train_loss_slope is not None and train_loss_slope < 0.0)
        )
        if not (improving_nse and improving_loss):
            return False

        interval = future_performance.get("prediction_interval") if isinstance(future_performance, dict) else None
        upper = None
        if isinstance(interval, (list, tuple)) and len(interval) >= 2:
            upper = _optional_float(interval[1])
        predicted = _optional_float((future_performance or {}).get("predicted_full_nse"))
        return bool(
            (upper is not None and upper >= 0.35)
            or (predicted is not None and predicted >= 0.25)
        )

    def _main_reason(
        self,
        decision: str,
        path_value: float,
        metric_score: float,
        curve_score: float,
        physics_score: float,
        *,
        attribution_mode: str = "physical",
    ) -> str:
        components = (
            f"metrics={metric_score:.3f}; curve={curve_score:.3f}"
            if attribution_mode == "metric_only"
            else f"metrics={metric_score:.3f}; curve={curve_score:.3f}; physics={physics_score:.3f}"
        )
        return f"decision={decision}; path_value={path_value:.3f}; {components}"

    def _status(self, score: float) -> str:
        if score >= 0.70:
            return "promising"
        if score >= 0.45:
            return "mixed"
        return "weak"

    def _risk(
        self,
        curve_score: float,
        physics_score: float,
        *,
        use_physics: bool = True,
    ) -> str:
        if use_physics and physics_score < 0.45:
            return "physical_inconsistency"
        if curve_score < 0.45:
            return "curve_instability"
        return "moderate"

    def _recommended_actions(self, decision: str) -> list[Dict[str, Any]]:
        if decision == "continue_fine_tune":
            return [{"action_type": "fine_tune", "target": "learning_rate", "suggestion": "prefer a bounded local training update"}]
        if decision == "request_diagnostic":
            return [{"action_type": "diagnostic_only", "target": "evidence", "suggestion": "collect clearer proxy evidence before redesign"}]
        if decision == "local_redesign":
            return [{"action_type": "local_redesign", "target": "coupling_strategy", "suggestion": "change one weak component"}]
        if decision == "stop":
            return [{"action_type": "stop", "target": "search_path", "suggestion": "finalize the value-guided search report"}]
        if decision == "add_physics_constraint":
            return [
                {
                    "action_type": "add_physics_constraint",
                    "target": "physics_module",
                    "suggestion": "strengthen physical consistency while preserving the promising predictive path",
                }
            ]
        return []

    def _navigator_gain_signals(
        self,
        *,
        decision: str,
        path_value: float,
        future_score: float,
        curve_score: float,
        physics_score: float,
        runtime_cost_score: float,
        risk_score: float,
        novelty_score: float,
        failure_attribution_gate: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        redesign_like = decision in {"local_redesign", "global_redesign", "add_physics_constraint"}
        weak_physics = physics_score < 0.45
        signals = {
            "future_potential": round(_clamp01(future_score), 6),
            "curve_potential": round(_clamp01(curve_score), 6),
            "tuning_potential": round(_clamp01(0.25 if redesign_like else max(0.65, curve_score)), 6),
            "physical_feasibility": round(_clamp01(physics_score), 6),
            "cost_penalty": round(_clamp01(runtime_cost_score), 6),
            "structural_bottleneck": round(_clamp01(max(0.65 if redesign_like else 0.2, risk_score)), 6),
            "node_promise": round(_clamp01(path_value), 6),
            "physics_redesign_need": round(_clamp01(0.85 if weak_physics else 0.2), 6),
            "diversity_gain": round(_clamp01(0.65 if redesign_like else max(0.3, novelty_score)), 6),
            "depth_penalty": 0.0,
        }
        if isinstance(failure_attribution_gate, dict) and failure_attribution_gate.get("active"):
            signals["tuning_potential"] = min(signals["tuning_potential"], 0.2)
            signals["structural_bottleneck"] = max(signals["structural_bottleneck"], 0.9)
            signals["physics_redesign_need"] = max(signals["physics_redesign_need"], 0.85)
            signals["diversity_gain"] = max(signals["diversity_gain"], 0.75)
        return signals

    def _redesign_target(self, decision: str, physics: Dict[str, Any], curve: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if decision == "add_physics_constraint":
            return {
                "component_to_change": "physics_module",
                "avoid": ["unconstrained_residual_only"],
                "prefer": ["water_balance_regularization", "peak_flow_bias_penalty"],
                "keep": ["architecture_family", "data_driven_backbone", "coupling_strategy"],
                "reason": "predictive path is promising but physics diagnostics are weak",
            }
        if decision != "local_redesign":
            return None
        reason = "weak path value"
        if physics and self._score_physics(physics) < 0.45:
            reason = "physical diagnostics indicate inconsistency"
        elif curve and self._score_curve(curve) < 0.45:
            reason = "training curve is unstable or degrading"
        return {
            "component_to_change": "coupling_strategy",
            "avoid": ["residual_correction"],
            "prefer": ["parallel_fusion", "serial_cascade"],
            "keep": ["architecture_family", "data_driven_backbone", "conceptual_module"],
            "reason": reason,
        }


def _dm_scale(base: float, dm: float, *, floor: Optional[float] = None) -> float:
    """Linearly scale *base* by *dm*, clamped below by *floor*.

    Used to relax quality-gate thresholds for difficult basins:
    e.g. ``_dm_scale(-0.50, dm=1.68, floor=-1.50)`` → -0.84.
    """
    scaled = base * dm
    if floor is not None:
        return max(floor, scaled)
    return scaled


def _clamp01(value: Any) -> float:
    return max(0.0, min(1.0, _float(value, 0.0)))


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _optional_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _path_id_from_state(state_id: Any) -> str:
    text = str(state_id or "")
    parts = text.split("_")
    for index, part in enumerate(parts):
        if part == "path" and index + 1 < len(parts):
            return f"path_{parts[index + 1]}"
    return "path_unknown"
