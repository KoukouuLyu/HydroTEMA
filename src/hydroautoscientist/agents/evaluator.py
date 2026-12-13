"""
Evaluator Agent implementation.

Responsible for evaluating experiment results, determining
whether to fine-tune or re-design, and providing feedback.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from hydroautoscientist.domain.architecture_semantics import (
    ARCHITECTURE_FAMILIES,
    COUPLING_LEVELS,
    COUPLING_OBJECTS,
    COUPLING_STRATEGIES,
    EVALUATION_DECISIONS,
    FAILURE_CATEGORIES,
    GENERATION_MODES,
    REDESIGN_CHANGE_TYPES,
    REDESIGN_REASON_CODES,
    TRAINING_CURVE_DIAGNOSES,
    canonical_component_token,
    normalize_token,
)
from hydroautoscientist.agents.base import AgentCapability, AgentResult, BaseAgent
from hydroautoscientist.config.model_registry import get_model_registry
from hydroautoscientist.config.settings import get_settings
from hydroautoscientist.experimentation.module_library import get_module_registry
from hydroautoscientist.experimentation.protocol import experiment_protocol_from_constraints
from hydroautoscientist.evaluation.defect_context import (
    DefectContextAssembler,
    HypothesisProposal,
)
from hydroautoscientist.evaluation.metric_registry import MetricReport
from hydroautoscientist.model_clients.base import LLMClient
from hydroautoscientist.domain.experiment import Experiment
from hydroautoscientist.domain.result import Result
from hydroautoscientist.domain.task import Task
from hydroautoscientist.memory.prompting import summarize_memory_evidence_for_prompt
from hydroautoscientist.memory.workflow_store import GlobalMemoryStore
from hydroautoscientist.search.scientific_case_context import (
    basin_id_from_basin_file,
    build_scientific_case_context,
    extract_parent_module_ids,
    normalize_scientific_case_usage,
    summarize_scientific_cases_for_prompt,
)
from hydroautoscientist.skills.loader import get_skill_loader


class EvaluationDecision(str):
    """Decision types after evaluation."""
    FINE_TUNE = "fine_tune"
    REDESIGN = "redesign"
    ABORT = "abort"


ALLOWED_FAILURE_CAUSES = {
    "undertrained",
    "overfitting",
    "metric_underperformance",
    "physical_constraint_insufficient",
    "missing_process_representation",
    "weak_peak_flow_response",
    "weak_low_flow_response",
    "water_balance_violation",
    "peak_timing_mismatch",
    "data_support_gap",
    "engineering_failure",
    "scientific_failure",
    "uncertain",
}

ALLOWED_INTERVENTION_TARGETS = {
    "training_budget",
    "output_correction",
    "state_coupling",
    "parameter_dynamic",
    "differentiable_process_embedding",
    "physics_loss_constraint",
    "data_support_repair",
    "regularization",
    "diagnostic_data_collection",
}


class EvaluatorAgent(BaseAgent):
    """Rule-based evaluator for iterative closed-loop optimization."""

    name = "evaluator"
    description = "Result evaluation and feedback agent"
    capabilities = [
        AgentCapability.EVALUATION,
        AgentCapability.ANALYSIS,
    ]

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        llm_client: Optional[LLMClient] = None,
        memory_store: Optional[GlobalMemoryStore] = None,
        scientific_case_root: Optional[Path] = None,
    ):
        super().__init__(config)
        self._skill = get_skill_loader().load_skill("evaluator")
        self._cfg = self._skill.config
        self._llm_client = llm_client
        self._memory_store = memory_store or GlobalMemoryStore(get_settings().workspace_path / "memory")
        self._scientific_case_root = scientific_case_root or (
            get_settings().project_config_path.parent / "experiments"
        )

    def build_defect_context(
        self,
        metric_report: MetricReport | Dict[str, Any],
        *,
        hypotheses: Optional[List[HypothesisProposal | Dict[str, Any]]] = None,
        summary_tags: Optional[List[str]] = None,
        functional_targets: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Build the deterministic observation layer without choosing a module."""

        report = (
            metric_report
            if isinstance(metric_report, MetricReport)
            else MetricReport.model_validate(metric_report)
        )
        proposals = [
            item
            if isinstance(item, HypothesisProposal)
            else HypothesisProposal.model_validate(item)
            for item in (hypotheses or [])
        ]
        context = DefectContextAssembler().build(
            report,
            hypotheses=proposals,
            summary_tags=summary_tags or [],
            functional_targets=functional_targets or [],
        )
        return context.model_dump(mode="json")

    def _derive_observation_only_defect_context(
        self,
        experiment_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        if isinstance(experiment_context.get("defect_context"), dict):
            return dict(experiment_context["defect_context"])
        flow_diagnostics = (
            experiment_context.get("flow_diagnostics")
            or experiment_context.get("dryland_diagnostics")
            or (experiment_context.get("physics_diagnostics") or {}).get(
                "flow_diagnostics"
            )
            or {}
        )
        metric_report = (
            experiment_context.get("metric_report")
            or (flow_diagnostics.get("metric_report") if isinstance(flow_diagnostics, dict) else None)
        )
        if not isinstance(metric_report, dict):
            return {}
        # At this stage only measurements and reliability are assembled.
        # Competing process hypotheses are added explicitly later; there is no
        # metric-to-module or metric-to-unique-cause shortcut here.
        return self.build_defect_context(metric_report)

    @property
    def llm_client(self) -> LLMClient:
        if self._llm_client is None:
            from hydroautoscientist.model_clients.openai_compatible import OpenAICompatibleClient
            settings = get_settings()
            self._llm_client = OpenAICompatibleClient(
                provider=settings.get_llm_provider_for_agent("evaluator"),
                model=settings.get_llm_model_for_agent("evaluator"),
                timeout=settings.get_llm_timeout_for_agent("evaluator"),
            )
        return self._llm_client

    def _build_scientific_case_context(
        self,
        *,
        task: Task,
        path_context: Dict[str, Any],
        architecture: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Build the shadow case context for one evaluation pass.

        Frozen comparisons (metric_only attribution or pair-scoped
        controlled arms) disable the context entirely so historical cases
        cannot leak into preregistered comparisons; physical full-run
        tasks keep it, annotated with the task basin's near-band status.
        """

        protocol = experiment_protocol_from_constraints(task.config.constraints)
        if protocol.enabled and (
            str(protocol.attribution_mode or "") == "metric_only"
            or bool(str(protocol.pair_id or "").strip())
        ):
            return {
                "schema_version": 1,
                "mode": "disabled",
                "reason_code": "controlled_experiment_protocol",
                "case_ids_considered": [],
                "matches": [],
                "planner_ranking_changed": False,
                "automatic_apply_allowed": False,
                "formal_memory_written": False,
            }
        return build_scientific_case_context(
            case_root=self._scientific_case_root,
            defect_context=path_context.get("defect_context") or {},
            failure_observations=path_context.get("failure_observations") or {},
            parent_module_ids=extract_parent_module_ids(architecture),
            # Keep the shadow prompt aware of the full compact case catalogue.
            # The catalogue now contains several equally scored routing cases;
            # the historical admitted process-chain case must not disappear
            # merely because lexicographic tie-breaking keeps max_cases=3.
            max_cases=10,
            query_basin_id=basin_id_from_basin_file(
                task.config.data_config.basin_file
            ),
        )

    async def evaluate_results(self, result: Result, task: Task) -> Dict[str, Any]:
        metrics = result.metrics.to_dict()
        bias_value = metrics.get("Bias")
        if bias_value is None:
            bias_value = metrics.get("Beta-NSE", 0.0)

        return {
            "experiment_id": result.experiment_id,
            "metrics": metrics,
            "metrics_analysis": {
                "nse_status": self._metric_quality("NSE", metrics.get("NSE")),
                "kge_status": self._metric_quality("KGE", metrics.get("KGE")),
                "bias_status": self._metric_quality("Bias", bias_value),
            },
        }

    async def make_decision(
        self,
        evaluation: Dict[str, Any],
        task: Task,
        previous_best_nse: Optional[float] = None,
        improvement: Optional[float] = None,
    ) -> str:
        metrics = evaluation.get("metrics", {})
        nse = float(metrics.get("NSE", 0.0) or 0.0)
        kge = float(metrics.get("KGE", 0.0) or 0.0)
        bias = metrics.get("Bias")
        if bias is None:
            bias = metrics.get("Beta-NSE", 0.0)
        bias = abs(float(bias or 0.0))

        thresholds = self._cfg.get("thresholds", {})
        redesign_cfg = thresholds.get("redesign_threshold", {})
        fine_tune_margin = thresholds.get("fine_tune_margin", {})

        if nse < redesign_cfg.get("nse_below", 0.60):
            return EvaluationDecision.REDESIGN

        if improvement is not None:
            if improvement >= fine_tune_margin.get("nse_margin", 0.10) / 4:
                return EvaluationDecision.FINE_TUNE
            if improvement <= -fine_tune_margin.get("nse_margin", 0.10) / 3:
                return EvaluationDecision.REDESIGN

        if previous_best_nse is not None:
            near_best = nse >= max(previous_best_nse - fine_tune_margin.get("nse_margin", 0.10) / 2, 0.0)
            stable_kge = kge >= 0.55
            relaxed_bias_ok = bias <= 0.20
            if near_best and stable_kge and relaxed_bias_ok:
                return EvaluationDecision.FINE_TUNE

        if nse >= 0.70 and kge >= 0.60 and bias <= 0.20:
            return EvaluationDecision.FINE_TUNE

        return EvaluationDecision.REDESIGN

    async def analyze_physical_consistency(
        self,
        experiment: Experiment,
        architecture: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        body = architecture.get("architecture") if isinstance((architecture or {}).get("architecture"), dict) else architecture or {}
        architecture_type = str(body.get("architecture_type") or body.get("architecture_family") or "").lower()
        has_process_component = bool(
            body.get("conceptual_model")
            or body.get("conceptual_module")
            or body.get("physics_module")
            or body.get("physics_constraint")
        )
        model_type = (experiment.model_type or "").lower()
        if architecture_type in {"hybrid", "physics_guided", "process_informed"} or has_process_component or "gr4j" in model_type or "hybrid" in model_type:
            return {
                "consistent": True,
                "model_class": "hybrid_or_physics_guided",
                "notes": "Hybrid/conceptual structure present; physical consistency should be reviewed with runoff partitioning and bias metrics.",
            }
        return {
            "consistent": True,
            "model_class": "pure_data_driven_or_unknown",
            "notes": "Pure data-driven model; physical consistency evidence is limited.",
        }

    async def generate_feedback(
        self,
        decision: str,
        evaluation: Dict[str, Any],
        path_context: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        metrics = evaluation.get("metrics", {})
        suggestions: List[str] = []
        coupling_level = (path_context or {}).get("current_coupling_level")
        coupling_object = (path_context or {}).get("current_coupling_object")
        curve_diagnosis = (path_context or {}).get("training_curve_diagnosis")
        flow_diagnostics = (
            (path_context or {}).get("flow_diagnostics")
            or (path_context or {}).get("dryland_diagnostics")
            or {}
        )

        nse = float(metrics.get("NSE", 0.0) or 0.0)
        kge = float(metrics.get("KGE", 0.0) or 0.0)
        bias = metrics.get("Bias")
        if bias is None:
            bias = metrics.get("Beta-NSE", 0.0)
        bias = float(bias or 0.0)

        if decision == EvaluationDecision.FINE_TUNE:
            if curve_diagnosis == "undertrained":
                suggestions.append("Training appears undertrained; prefer increasing epochs before changing the architecture.")
            elif curve_diagnosis == "overfitting":
                suggestions.append("Training appears overfit; reduce epochs or increase dropout before widening the model.")
            if nse < 0.85:
                suggestions.append("Increase hidden_size or extend seq_length moderately before changing the architecture.")
            if kge < 0.80:
                suggestions.append("Adjust learning_rate and output_dropout to improve temporal stability and variability capture.")
            if abs(bias) > 0.10:
                suggestions.append("To reduce volume bias, prioritize learning rate and epoch changes, and inspect the residual-correction baseflow adjustment scale.")
            suggestions.append("Keep the current architecture and perform a local search over hidden_size, dropout, learning_rate, and epochs.")

        elif decision == EvaluationDecision.REDESIGN:
            if curve_diagnosis == "plateau":
                suggestions.append("The training curve has plateaued; prefer changing the architecture or coupling path over another local parameter tweak.")
            elif curve_diagnosis == "overfitting":
                suggestions.append("The training curve shows overfitting; prefer a simpler architecture or stronger regularization in the next design.")
            suggestions.append("The current architecture is still weak for this path. Ask Planner to change the coupling strategy or simplify/restructure the conceptual module.")
            if abs(bias) > 0.10:
                suggestions.append("The current model is weak at controlling volume bias. Prioritize redesigning the residual-correction mechanism or the input design.")
            if nse < 0.75:
                suggestions.append("Consider falling back to a more stable pure LSTM baseline or switching to a simpler hybrid cascade structure.")
            if self._has_flow_regime_mismatch_signal(flow_diagnostics, nse):
                suggestions.append(
                    "Flow diagnostics show intermittent-flow or low-flow mismatch. Treat this as evidence for Planner to consider an abstract coupling target that improves low-flow or zero-flow process representation, physical constraints, or data support."
                )

        else:
            suggestions.append("The current branch shows limited upside. Stop this branch and review the task setup.")

        if decision == EvaluationDecision.FINE_TUNE and coupling_level == "constraint":
            suggestions.append("For constraint-based paths, keep the constraint formulation fixed during fine-tuning and focus on learning_rate, epochs, hidden_size, and dropout.")

        if decision == EvaluationDecision.REDESIGN and path_context and path_context.get("should_stop_finetune"):
            suggestions.insert(
                0,
                "Recent fine-tuning attempts have repeatedly produced little gain or clear regression. Stop searching in the current parameter space and switch to redesign.",
            )

        if decision == EvaluationDecision.REDESIGN and coupling_level == "constraint":
            if coupling_object == "pde_residual":
                suggestions.append("This branch uses PDE/ODE residual constraints. If convergence remains unstable, prefer redesigning toward water_balance or consistency constraints before trying another residual-based branch.")

        if decision == EvaluationDecision.REDESIGN and path_context and path_context.get("should_avoid_branch"):
            suggestions.insert(
                0,
                "Similar paths have already been tried several times with weak results. Switch to a new architecture branch instead of continuing to fine-tune the current weak path.",
            )

        return suggestions

    def _has_flow_regime_mismatch_signal(
        self,
        flow_diagnostics: Dict[str, Any],
        nse: float,
    ) -> bool:
        if nse >= 0.60:
            return False
        zero_obs = self._optional_float((flow_diagnostics or {}).get("zero_flow_frequency_obs"))
        zero_pred = self._optional_float((flow_diagnostics or {}).get("zero_flow_frequency_pred"))
        low_flow_bias = self._optional_float((flow_diagnostics or {}).get("low_flow_bias"))
        if zero_obs is not None and zero_pred is not None and abs(zero_obs - zero_pred) >= 0.15:
            return True
        return low_flow_bias is not None and abs(low_flow_bias) >= 0.10

    def _has_dryland_redesign_signal(
        self,
        basin_profile: Dict[str, Any],
        dryland_diagnostics: Dict[str, Any],
        nse: float,
    ) -> bool:
        """Backward-compatible alias; decision now depends on diagnostics, not regime names."""
        return self._has_flow_regime_mismatch_signal(dryland_diagnostics, nse)

    @staticmethod
    def _optional_float(value: Any) -> Optional[float]:
        if value is None:
            return None
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return None
        if parsed != parsed or parsed in {float("inf"), float("-inf")}:
            return None
        return parsed

    async def evaluate_iteration(
        self,
        task: Task,
        architecture: Dict[str, Any],
        result: Result,
        current_iteration: int,
        previous_best: Optional[Dict[str, Any]] = None,
        path_info: Optional[Dict[str, Any]] = None,
        training_curve_summary: Optional[Dict[str, Any]] = None,
        experiment_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        evaluation = await self.evaluate_results(result, task)
        experiment_context = dict(experiment_context or {})
        if not experiment_context.get("defect_context"):
            derived_defect_context = self._derive_observation_only_defect_context(
                experiment_context
            )
            if derived_defect_context:
                experiment_context["defect_context"] = derived_defect_context
        protocol = experiment_protocol_from_constraints(task.config.constraints)
        attribution_mode = protocol.attribution_mode if protocol.enabled else "physical"
        current_nse = evaluation["metrics"].get("NSE", 0.0) or 0.0
        is_duplicate_skip = str(experiment_context.get("experiment_status") or "").strip().lower() == "skipped_duplicate"
        training_curve_diagnosis = self._normalize_training_curve_diagnosis(
            (training_curve_summary or {}).get("diagnosis")
            or (training_curve_summary or {}).get("status")
        )
        path_context = self._build_path_context(
            task=task,
            architecture=architecture,
            current_iteration=current_iteration,
            current_nse=float(current_nse),
            path_info=path_info,
            training_curve_summary=training_curve_summary,
            training_curve_diagnosis=training_curve_diagnosis,
            experiment_context=experiment_context,
        )
        scientific_case_context = self._build_scientific_case_context(
            task=task,
            path_context=path_context,
            architecture=architecture,
        )
        path_context["scientific_case_context"] = scientific_case_context
        if attribution_mode == "metric_only":
            path_context = self._metric_only_path_context(path_context)
        previous_best_nse = None
        improvement = None
        if previous_best and not is_duplicate_skip:
            previous_best_nse = ((previous_best.get("metrics") or {}).get("NSE"))
            if previous_best_nse is not None:
                improvement = current_nse - previous_best_nse

        decision = await self.make_decision(
            evaluation,
            task,
            previous_best_nse=previous_best_nse,
            improvement=improvement,
        )
        if attribution_mode == "physical":
            physical = await self.analyze_physical_consistency(
                Experiment(
                    id=result.experiment_id,
                    task_id=result.task_id,
                    name=result.experiment_id,
                    model_type=architecture.get("model_name") or architecture.get("model_type"),
                ),
                architecture=architecture,
            )
        else:
            physical = {
                "available": False,
                "status": "disabled_by_experiment_protocol",
                "attribution_mode": "metric_only",
            }

        llm_assessment = await self._llm_assess_iteration(
            task=task,
            architecture=architecture,
            evaluation=evaluation,
            current_iteration=current_iteration,
            previous_best_nse=previous_best_nse,
            improvement=improvement,
            path_context=path_context,
        )

        if llm_assessment:
            # LLM now outputs 'suggestion' (optional hint) instead of 'decision' (authoritative).
            # The final decision is determined by the unified path_value from PathValueEstimator,
            # not by the Evaluator LLM.
            llm_suggestion = llm_assessment.get("suggestion")
            if llm_suggestion in set(EVALUATION_DECISIONS):
                decision = llm_suggestion  # Accept as hint, not authoritative override
            reasoning = llm_assessment.get("reasoning", "")
            metrics_analysis = llm_assessment.get("metrics_analysis", evaluation.get("metrics_analysis"))
            llm_feedback = list(llm_assessment.get("suggestions") or [])
        else:
            reasoning = self._build_reasoning(decision, evaluation, previous_best_nse, improvement)
            metrics_analysis = evaluation.get("metrics_analysis")
            llm_feedback = []
        if attribution_mode == "metric_only":
            failure_attribution = self._build_metric_only_failure_attribution(
                evaluation,
                path_context,
            )
        else:
            failure_attribution = (
                (llm_assessment or {}).get("failure_attribution")
                if llm_assessment
                else self._build_rule_failure_attribution(evaluation, path_context)
            )
        # Isolate delivery of the structured cause/target packet. Unlike
        # metric_only, this leaves observations, ordinary assessment text,
        # numeric signals, and the physical scoring policy available. Its
        # scope is the explicit channel, not all hydrologic reasoning.
        if protocol.attribution_packet_mode == "withheld":
            failure_attribution = {}

        # Evaluator now stores its suggestion as a hint, but does NOT escalate or override.
        # The unified path_value from PathValueEstimator is the single source of truth.
        evaluator_recommendation = decision
        # Guardrails no longer override the decision — they feed into path_value's
        # branch_history_penalty instead (see path_value.py).
        if decision != evaluator_recommendation:
            reasoning = self._append_guardrail_note(reasoning, evaluator_recommendation, decision, path_context)
        decision_contract = self._build_effective_decision_contract(
            decision=decision,
            path_context=path_context,
        )
        final_decision = decision_contract.pop("decision", decision)
        feedback = await self.generate_feedback(final_decision, evaluation, path_context=path_context)
        if llm_feedback:
            feedback = self._merge_feedback(llm_feedback, feedback)
        llm_failure_category = llm_assessment.get("failure_category") if llm_assessment else None
        failure_category = (
            llm_failure_category
            if final_decision != EvaluationDecision.FINE_TUNE and llm_failure_category in FAILURE_CATEGORIES
            else self._determine_failure_category(final_decision, evaluation, path_context)
        )
        navigator_gain_signals = self._build_navigator_gain_signals(
            decision=final_decision,
            evaluation=evaluation,
            path_context=path_context,
            llm_signals=(llm_assessment or {}).get("signals") if llm_assessment else None,
        )

        return {
            **evaluation,
            "decision": final_decision,
            **decision_contract,
            "evaluator_recommendation": evaluator_recommendation,
            "raw_recommendation": evaluator_recommendation,
            "experiment_status": experiment_context.get("experiment_status") or "trained",
            "metrics_source": experiment_context.get("metrics_source") or "trained_current_task",
            "duplicate_class": experiment_context.get("duplicate_class"),
            "source_fingerprint": experiment_context.get("source_fingerprint"),
            "source_path_id": experiment_context.get("source_path_id"),
            "source_metrics": experiment_context.get("source_metrics") or {},
            "suggestions": feedback,
            "physical_consistency": physical,
            "current_iteration": current_iteration,
            "previous_best_nse": previous_best_nse,
            "improvement": improvement,
            "reasoning": reasoning,
            "metrics_analysis": metrics_analysis,
            "evaluation_mode": "llm" if llm_assessment else "rule_fallback",
            "fallback_marker": "" if llm_assessment else "FALLBACK:EVALUATOR_RULE_DECISION",
            "path_context": path_context,
            "training_curve_diagnosis": training_curve_diagnosis,
            "failure_observations": path_context.get("failure_observations") or {},
            "defect_context": path_context.get("defect_context") or {},
            "failure_attribution": failure_attribution,
            "scientific_case_context": {
                **scientific_case_context,
                "scientific_case_ids_used": list(
                    (llm_assessment or {}).get("scientific_case_ids_used") or []
                ),
                "avoided_historical_rules": list(
                    (llm_assessment or {}).get("avoided_historical_rules") or []
                ),
                "shadow_suggestion": (llm_assessment or {}).get(
                    "scientific_case_shadow_suggestion"
                ),
                "immediate_decision_changed": False,
            },
            "attribution_mode": attribution_mode,
            "attribution_packet_mode": protocol.attribution_packet_mode,
            "attribution_inputs": (
                "physical_diagnostics_and_metrics"
                if attribution_mode == "physical"
                else "metrics_and_training_curve_only"
            ),
            "failure_category": failure_category,
            "redesign_target": None,
            "navigator_gain_signals": navigator_gain_signals,
            "decision_basis": self._build_decision_basis(
                decision=final_decision,
                evaluation=evaluation,
                previous_best_nse=previous_best_nse,
                improvement=improvement,
                path_context=path_context,
            ),
        }

    async def execute(self, task: Task) -> AgentResult:
        return AgentResult(
            success=False,
            data={},
            message="Evaluator.execute requires experiment results input",
        )

    def validate_input(self, task: Task) -> bool:
        return len(task.experiments) > 0

    def _metric_quality(self, metric_name: str, value: Optional[float]) -> str:
        """Return coarse metric quality bands for diagnosis, not target attainment."""
        if value is None:
            return "unknown"
        numeric = float(value or 0.0)
        metric = metric_name.strip().upper()
        if metric == "NSE":
            if numeric >= 0.70:
                return "good"
            if numeric >= 0.40:
                return "moderate"
            return "poor"
        if metric == "KGE":
            if numeric >= 0.60:
                return "good"
            if numeric >= 0.35:
                return "moderate"
            return "poor"
        if metric == "BIAS":
            bias = abs(numeric)
            if bias <= 0.10:
                return "good"
            if bias <= 0.20:
                return "moderate"
            return "poor"
        return "unknown"

    def _build_reasoning(
        self,
        decision: str,
        evaluation: Dict[str, Any],
        previous_best_nse: Optional[float],
        improvement: Optional[float],
    ) -> str:
        metrics = evaluation.get("metrics", {})
        reasoning = [
            f"Current metrics: NSE={metrics.get('NSE')}, KGE={metrics.get('KGE')}, Bias/Beta-NSE={metrics.get('Bias', metrics.get('Beta-NSE'))}.",
            f"Evaluation decision: {decision}.",
        ]
        if previous_best_nse is not None:
            reasoning.append(f"Compared with the previous best NSE={previous_best_nse:.4f}, this iteration changed by {improvement:.4f}.")
        return " ".join(reasoning)

    def _merge_feedback(self, primary: List[str], secondary: List[str]) -> List[str]:
        merged: List[str] = []
        seen = set()
        for item in list(primary) + list(secondary):
            text = str(item or "").strip()
            if not text:
                continue
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            merged.append(text)
        return merged

    def _append_guardrail_note(
        self,
        reasoning: str,
        original_decision: str,
        final_decision: str,
        path_context: Dict[str, Any],
    ) -> str:
        note = None
        if path_context.get("should_stop_finetune"):
            note = (
                f"Path-history guardrails escalated {original_decision} to {final_decision} "
                "because recent fine-tuning attempts were repeatedly neutral or harmful."
            )
        elif path_context.get("should_avoid_branch"):
            note = (
                f"Path-history guardrails escalated {original_decision} to {final_decision} "
                "because similar branches have already failed multiple times."
            )
        if not note:
            return reasoning
        return f"{reasoning} {note}".strip()

    async def _llm_assess_iteration(
        self,
        task: Task,
        architecture: Dict[str, Any],
        evaluation: Dict[str, Any],
        current_iteration: int,
        previous_best_nse: Optional[float],
        improvement: Optional[float],
        path_context: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        metrics = evaluation.get("metrics", {})
        prompt = self._skill.get_prompt(
            "evaluate_results",
            exp_id=evaluation.get("experiment_id", "unknown"),
            model_type=architecture.get("model_name", architecture.get("model_type", "unknown")),
            architecture_type=(architecture.get("architecture") or {}).get("type", architecture.get("type", "unknown")),
            nse=metrics.get("NSE"),
            kge=metrics.get("KGE"),
            bias=metrics.get("Bias", metrics.get("Beta-NSE")),
            alpha_nse=metrics.get("Alpha-NSE"),
            beta_nse=metrics.get("Beta-NSE"),
            iteration=current_iteration,
            previous_best_nse=previous_best_nse if previous_best_nse is not None else "None",
            improvement=improvement if improvement is not None else "None",
            current_path_type=path_context.get("current_path_type", "unknown"),
            current_branch_tags=", ".join(path_context.get("current_branch_tags") or []) or "none",
            current_coupling_level=path_context.get("current_coupling_level", "unknown"),
            current_coupling_object=path_context.get("current_coupling_object", "unknown"),
            semantic_backbone=path_context.get("semantic_backbone", "unknown"),
            execution_model=path_context.get("execution_model", "unknown"),
            matching_path_attempts=path_context.get("matching_path_attempts", 0),
            matching_failed_attempts=path_context.get("matching_failed_attempts", 0),
            best_matching_nse=path_context.get("best_matching_nse", "None"),
            should_avoid_branch=path_context.get("should_avoid_branch", False),
            recent_path_history=path_context.get("recent_path_history", "No explicit path history available yet."),
            path_landscape_summary=path_context.get("path_landscape_summary", "No path landscape statistics available yet."),
            training_curve_diagnosis=path_context.get("training_curve_diagnosis", "unavailable"),
            available_redesign_values=json.dumps(self._available_redesign_values(), ensure_ascii=False, sort_keys=True),
            allowed_decisions=", ".join(EVALUATION_DECISIONS),
            allowed_failure_categories=", ".join(FAILURE_CATEGORIES),
            allowed_redesign_change_types=", ".join(REDESIGN_CHANGE_TYPES),
            allowed_redesign_reason_codes=", ".join(REDESIGN_REASON_CODES),
        )
        protocol = experiment_protocol_from_constraints(task.config.constraints)
        if protocol.enabled and protocol.attribution_mode == "metric_only":
            prompt = (
                prompt.rstrip()
                + "\n\n## Attribution Protocol\n"
                + "metric_only: use only metrics, training-curve state, and current-task path history. "
                + "Do not infer process-specific or physical failure causes without observations."
            )
        else:
            prompt = self._append_failure_observation_prompt(path_context, prompt)
        prompt = self._augment_prompt_with_memory_evidence(task, prompt)
        case_section = summarize_scientific_cases_for_prompt(
            path_context.get("scientific_case_context") or {}
        )
        if case_section:
            prompt = prompt.rstrip() + "\n\n" + case_section

        try:
            response = await self.llm_client.chat(
                messages=[
                    {"role": "system", "content": self._skill.system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            data = self._parse_llm_json(response)
            # LLM now outputs optional 'suggestion' instead of authoritative 'decision'.
            # Accept 'decision' as legacy fallback, map to 'suggestion'.
            llm_decision = data.get("decision") or data.get("suggestion")
            if llm_decision in set(EVALUATION_DECISIONS):
                data["suggestion"] = llm_decision
            data.pop("decision", None)
            if not isinstance(data.get("suggestions"), list):
                data["suggestions"] = []
            if data.get("failure_category") not in FAILURE_CATEGORIES:
                data["failure_category"] = None
            data.pop("redesign_target", None)
            data["signals"] = self._normalize_evaluator_signals(data.get("signals"))
            data["failure_attribution"] = self._normalize_failure_attribution(
                data.get("failure_attribution"),
                path_context=path_context,
            )
            case_usage = normalize_scientific_case_usage(
                data.get("scientific_case_ids_used"),
                path_context.get("scientific_case_context") or {},
            )
            data.update(case_usage)
            if case_section:
                data["scientific_case_shadow_suggestion"] = data.get("suggestion")
                data["suggestion"] = None
            return data
        except Exception:
            return None

    def _augment_prompt_with_memory_evidence(self, task: Task, prompt: str) -> str:
        constraints = task.config.constraints or {}
        protocol = experiment_protocol_from_constraints(constraints)
        if protocol.enabled:
            # In controlled experiments attribution must precede retrieval.
            return prompt
        packet = constraints.get("memory_evidence_packet")
        section = summarize_memory_evidence_for_prompt(packet if isinstance(packet, dict) else {})
        if not section:
            return prompt
        return prompt.rstrip() + "\n\n" + section

    def _append_failure_observation_prompt(self, path_context: Dict[str, Any], prompt: str) -> str:
        observations = path_context.get("failure_observations")
        if not isinstance(observations, dict) or not observations:
            observations = {"schema_version": 1, "observations": [], "summary_tags": []}
        payload = json.dumps(observations, ensure_ascii=False, sort_keys=True)
        return (
            prompt.rstrip()
            + "\n\n## Failure Observations\n"
            + payload
            + "\n\n## Failure Attribution Instructions\n"
            + "Use the observations as evidence to infer failure causes and abstract intervention target families. "
            + "Do not output concrete model names, module names, candidate_id values, or architecture tuples. "
            + "Allowed intervention target families: "
            + ", ".join(sorted(ALLOWED_INTERVENTION_TARGETS))
            + "."
        )

    def _normalize_failure_attribution(
        self,
        attribution: Any,
        *,
        path_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        if not isinstance(attribution, dict):
            return self._build_rule_failure_attribution({}, path_context)

        cause = normalize_token(attribution.get("primary_cause") or "uncertain")
        if cause not in ALLOWED_FAILURE_CAUSES:
            cause = "uncertain"
        confidence = self._clamp01(attribution.get("confidence"))
        supporting = [
            self._strip_concrete_architecture_terms(item)
            for item in list(attribution.get("supporting_observations") or [])
            if str(item).strip()
        ][:8]
        competing = []
        for item in list(attribution.get("competing_causes") or [])[:5]:
            if not isinstance(item, dict):
                continue
            competing_cause = normalize_token(item.get("cause") or "uncertain")
            if competing_cause not in ALLOWED_FAILURE_CAUSES:
                competing_cause = "uncertain"
            competing.append(
                {
                    "cause": competing_cause,
                    "confidence": self._clamp01(item.get("confidence")),
                }
            )
        targets = []
        for item in list(attribution.get("intervention_targets") or [])[:6]:
            if not isinstance(item, dict):
                continue
            target = normalize_token(item.get("target") or "")
            if target not in ALLOWED_INTERVENTION_TARGETS:
                continue
            targets.append(
                {
                    "target": target,
                    "priority": self._clamp01(item.get("priority", 0.5)),
                    "reason": self._strip_concrete_architecture_terms(item.get("reason")),
                }
            )
        locked = bool(attribution.get("locked")) and confidence >= 0.70 and len(supporting) >= 1
        reasoning_summary = self._strip_concrete_architecture_terms(attribution.get("reasoning_summary"))
        return {
            "schema_version": 1,
            "primary_cause": cause,
            "confidence": confidence,
            "locked": locked,
            "supporting_observations": supporting,
            "competing_causes": competing,
            "intervention_targets": targets,
            "reasoning_summary": reasoning_summary,
        }

    @staticmethod
    def _metric_only_path_context(path_context: Dict[str, Any]) -> Dict[str, Any]:
        """Remove physical/regime evidence before a metric-only attribution."""

        scrubbed = dict(path_context or {})
        scrubbed["failure_observations"] = {
            "schema_version": 1,
            "attribution_mode": "metric_only",
            "observations": [],
            "summary_tags": [],
        }
        scrubbed["basin_regime_profile"] = {}
        scrubbed["physics_diagnostics"] = {}
        scrubbed["flow_diagnostics"] = {}
        scrubbed["dryland_diagnostics"] = {}
        scrubbed["defect_context"] = {}
        return scrubbed

    def _build_metric_only_failure_attribution(
        self,
        evaluation: Dict[str, Any],
        path_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Build an attribution that cannot import unobserved hydrologic causes."""

        metrics = evaluation.get("metrics") if isinstance(evaluation.get("metrics"), dict) else {}
        curve = self._normalize_training_curve_diagnosis(
            path_context.get("training_curve_diagnosis")
        )
        cause = "metric_underperformance"
        confidence = 0.55
        targets: List[Dict[str, Any]] = [
            {
                "target": "training_budget",
                "priority": 0.55,
                "reason": "metric-only evidence does not identify a process-specific intervention",
            }
        ]
        if curve in {"undertrained", "still_improving"}:
            cause = "undertrained"
            confidence = 0.68
            targets = [
                {
                    "target": "training_budget",
                    "priority": 0.8,
                    "reason": "training curve is still improving",
                }
            ]
        elif curve in {"overfitting", "diverging"}:
            cause = "overfitting"
            confidence = 0.66
            targets = [
                {
                    "target": "regularization",
                    "priority": 0.75,
                    "reason": "training-curve behavior indicates overfitting or divergence",
                }
            ]
        elif metrics.get("NSE") is None:
            cause = "uncertain"
            confidence = 0.35
            targets = []

        supporting = [
            f"{key}={metrics.get(key)}"
            for key in ("NSE", "KGE", "Bias", "Alpha-NSE", "Beta-NSE")
            if metrics.get(key) is not None
        ]
        if curve and curve != "unavailable":
            supporting.append(f"training_curve={curve}")
        return {
            "schema_version": 1,
            "primary_cause": cause,
            "confidence": self._clamp01(confidence),
            "locked": False,
            "supporting_observations": supporting[:8],
            "competing_causes": [],
            "intervention_targets": targets,
            "reasoning_summary": (
                "Metric-only attribution; physical observations and basin labels were withheld."
            ),
        }

    def _build_rule_failure_attribution(
        self,
        evaluation: Dict[str, Any],
        path_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        observations = path_context.get("failure_observations") if isinstance(path_context, dict) else {}
        tags = set((observations or {}).get("summary_tags") or [])
        curve = self._normalize_training_curve_diagnosis(path_context.get("training_curve_diagnosis"))
        cause = "uncertain"
        targets: List[Dict[str, Any]] = []
        confidence = 0.45

        if curve in {"undertrained", "still_improving"} or "curve_still_improving" in tags:
            cause = "undertrained"
            confidence = 0.68
            targets.append({"target": "training_budget", "priority": 0.8, "reason": "training curve still improves"})
        elif "water_balance_error" in tags:
            cause = "water_balance_violation"
            confidence = 0.72
            targets.append({"target": "physics_loss_constraint", "priority": 0.85, "reason": "water balance error is high"})
        elif "peak_timing_bias" in tags:
            cause = "peak_timing_mismatch"
            confidence = 0.72
            targets.append({"target": "state_coupling", "priority": 0.75, "reason": "systematic peak timing shift indicates state propagation or routing delay"})
            targets.append({"target": "differentiable_process_embedding", "priority": 0.65, "reason": "process-aware routing could improve peak arrival timing"})
        elif "peak_flow_bias" in tags:
            cause = "weak_peak_flow_response"
            confidence = 0.66
            targets.append({"target": "state_coupling", "priority": 0.7, "reason": "peak flow bias is high"})
        elif "low_flow_bias" in tags or "zero_flow_frequency_mismatch" in tags:
            cause = "weak_low_flow_response"
            confidence = 0.66
            targets.append({"target": "differentiable_process_embedding", "priority": 0.7, "reason": "low-flow diagnostics are weak"})
        elif "data_support_gap" in tags:
            cause = "data_support_gap"
            confidence = 0.85
            targets.append({"target": "data_support_repair", "priority": 0.9, "reason": "required data capability is missing"})
        elif "experiment_failure" in tags:
            cause = "engineering_failure"
            confidence = 0.80
            targets.append({"target": "diagnostic_data_collection", "priority": 0.8, "reason": "experiment did not yield reliable value evidence"})

        return {
            "schema_version": 1,
            "primary_cause": cause,
            "confidence": self._clamp01(confidence),
            "locked": confidence >= 0.70,
            "supporting_observations": sorted(tags)[:8],
            "competing_causes": [],
            "intervention_targets": targets,
            "reasoning_summary": "Rule fallback attribution from deterministic observations.",
        }

    def _strip_concrete_architecture_terms(self, text: Any) -> str:
        cleaned = str(text or "").strip()
        if not cleaned:
            return ""
        cleaned = re.sub(
            r"[a-zA-Z_]+:[a-zA-Z0-9_]+:[a-zA-Z0-9_]+:[a-zA-Z0-9_]+:[a-zA-Z0-9_]+:[a-zA-Z0-9_]+",
            "[candidate_id_removed]",
            cleaned,
        )
        cleaned = re.sub(
            r"\b(?:cm|phy|dd|op|cpl)\.[a-zA-Z0-9_.-]+\b",
            "[concrete_component_removed]",
            cleaned,
            flags=re.IGNORECASE,
        )
        blocked_tokens = {
            "dryland_bucket",
            "differentiable_xaj",
            "dxaj",
            "gr4j",
            "hbv",
            "lstm",
            "gru",
            "cudalstm",
        }
        for token in blocked_tokens:
            cleaned = re.sub(rf"\b{re.escape(token)}\b", "[concrete_component_removed]", cleaned, flags=re.IGNORECASE)
        return cleaned

    def _build_path_context(
        self,
        task: Task,
        architecture: Dict[str, Any],
        current_iteration: int,
        current_nse: float,
        path_info: Optional[Dict[str, Any]] = None,
        training_curve_summary: Optional[Dict[str, Any]] = None,
        training_curve_diagnosis: str = "unavailable",
        experiment_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        experiment_context = dict(experiment_context or {})
        task_constraints = getattr(getattr(task, "config", None), "constraints", None) or {}
        basin_regime_profile = (
            experiment_context.get("basin_regime_profile")
            or task_constraints.get("basin_regime_profile")
            or {}
        )
        physics_diagnostics = dict(experiment_context.get("physics_diagnostics") or {})
        flow_diagnostics = (
            experiment_context.get("flow_diagnostics")
            or experiment_context.get("dryland_diagnostics")
            or physics_diagnostics.get("flow_diagnostics")
            or physics_diagnostics.get("dryland_diagnostics")
            or self._extract_dryland_diagnostics_from_physics(physics_diagnostics)
        )
        recent_paths = self._memory_store.get_recent_paths(task, limit=5)
        path_landscape = self._memory_store.get_path_landscape(task)
        current_path_type = self._infer_path_type(architecture, path_info)
        current_branch_tags = self._extract_branch_tags(architecture, path_info)
        coupling_info = self._extract_coupling_semantics(architecture, path_info)
        model_semantics = self._extract_model_semantics(architecture, path_info)

        matching_records = [
            record
            for record in recent_paths
            if self._path_record_matches(record, current_path_type, current_branch_tags)
        ]
        matching_failed_records = [
            record
            for record in matching_records
            if (
                ((record.get("path_info") or {}).get("path_outcome") in {"redirected", "aborted", "engineering_failed"}
                or (record.get("path_info") or {}).get("was_successful") is False)
                and self._is_true_architecture_failure(record)
            )
        ]

        best_matching_nse: Optional[float] = None
        for record in matching_records:
            metrics = (record.get("evaluation") or {}).get("metrics") or {}
            nse = metrics.get("NSE")
            if nse is None:
                continue
            value = float(nse or 0.0)
            if best_matching_nse is None or value > best_matching_nse:
                best_matching_nse = value

        should_avoid_branch = (
            len(matching_failed_records) >= 2
            and best_matching_nse is not None
            and current_nse <= best_matching_nse + 0.01
        )

        current_path_id = (path_info or {}).get("path_id")
        recent_tuning_outcomes = self._memory_store.get_recent_tuning_outcomes(
            task,
            limit=5,
            path_id=current_path_id,
        )
        harmful_or_neutral_streak = 0
        for outcome in reversed(recent_tuning_outcomes):
            verdict = str(outcome.get("verdict") or "unknown").lower()
            if verdict in {"harmful", "neutral"}:
                harmful_or_neutral_streak += 1
            else:
                break
        tried_tuning_parameters = [
            str(outcome.get("primary_parameter"))
            for outcome in recent_tuning_outcomes
            if outcome.get("primary_parameter")
        ]
        should_stop_finetune = (
            current_iteration > 1
            and harmful_or_neutral_streak >= 2
            and len(set(tried_tuning_parameters)) >= 2
        )
        fine_tune_space_exhausted = bool(
            (training_curve_summary or {}).get("fine_tune_space_exhausted")
            or (training_curve_summary or {}).get("candidate_space_exhausted")
            or experiment_context.get("fine_tune_space_exhausted")
        )
        untried_candidate_count = (training_curve_summary or {}).get("untried_candidate_count")
        if experiment_context.get("available_fine_tune_candidates_count") is not None:
            untried_candidate_count = experiment_context.get("available_fine_tune_candidates_count")
        if untried_candidate_count is None:
            untried_candidate_count = max(0, 4 - len(set(tried_tuning_parameters)))

        return {
            "current_iteration": current_iteration,
            "current_path_type": current_path_type,
            "current_branch_tags": current_branch_tags,
            "current_coupling_level": coupling_info.get("level"),
            "current_coupling_object": coupling_info.get("object"),
            "semantic_backbone": model_semantics.get("semantic_backbone"),
            "execution_model": model_semantics.get("execution_model"),
            "matching_path_attempts": len(matching_records),
            "matching_failed_attempts": len(matching_failed_records),
            "best_matching_nse": round(best_matching_nse, 4) if best_matching_nse is not None else None,
            "should_avoid_branch": should_avoid_branch,
            "recent_tuning_outcomes": recent_tuning_outcomes,
            "harmful_or_neutral_tuning_streak": harmful_or_neutral_streak,
            "tried_tuning_parameters": tried_tuning_parameters,
            "should_stop_finetune": should_stop_finetune,
            "fine_tune_space_exhausted": fine_tune_space_exhausted,
            "untried_fine_tune_candidate_count": untried_candidate_count,
            "recent_path_history": self._memory_store.summarize_path_history(task, limit=5),
            "path_landscape_summary": self._memory_store.summarize_path_landscape(task),
            "high_failure_branches": path_landscape.get("high_failure_branches", []),
            "high_success_branches": path_landscape.get("high_success_branches", []),
            "unexplored_branch_tags": path_landscape.get("unexplored_branch_tags", []),
            "training_curve_summary": training_curve_summary or {},
            "training_curve_diagnosis": training_curve_diagnosis,
            "failure_observations": experiment_context.get("failure_observations") or {},
            "defect_context": experiment_context.get("defect_context") or {},
            "basin_regime_profile": basin_regime_profile,
            "physics_diagnostics": physics_diagnostics,
            "flow_diagnostics": flow_diagnostics,
            "dryland_diagnostics": flow_diagnostics,
            "experiment_status": experiment_context.get("experiment_status") or "trained",
            "metrics_source": experiment_context.get("metrics_source") or "trained_current_task",
            "duplicate_class": experiment_context.get("duplicate_class"),
            "source_fingerprint": experiment_context.get("source_fingerprint"),
            "source_path_id": experiment_context.get("source_path_id"),
            "available_architecture_candidates_count": experiment_context.get("available_architecture_candidates_count"),
            "all_candidate_space_exhausted": bool(experiment_context.get("all_candidate_space_exhausted")),
        }

    def _extract_dryland_diagnostics_from_physics(self, physics_diagnostics: Dict[str, Any]) -> Dict[str, Any]:
        keys = (
            "zero_flow_frequency_obs",
            "zero_flow_frequency_pred",
            "low_flow_bias",
            "event_peak_timing_proxy",
            "peak_timing_bias",
        )
        return {
            key: physics_diagnostics.get(key)
            for key in keys
            if physics_diagnostics.get(key) is not None
        }

    def _apply_path_history_guardrails(
        self,
        decision: str,
        path_context: Dict[str, Any],
    ) -> str:
        if decision == EvaluationDecision.FINE_TUNE and path_context.get("should_stop_finetune"):
            return EvaluationDecision.REDESIGN
        if decision == EvaluationDecision.FINE_TUNE and path_context.get("should_avoid_branch"):
            return EvaluationDecision.REDESIGN
        return decision

    def _apply_training_curve_guardrails(
        self,
        decision: str,
        path_context: Dict[str, Any],
    ) -> str:
        if (
            decision == EvaluationDecision.FINE_TUNE
            and path_context.get("training_curve_diagnosis") == "plateau"
            and path_context.get("should_stop_finetune")
        ):
            return EvaluationDecision.REDESIGN
        return decision

    def _build_effective_decision_contract(
        self,
        *,
        decision: str,
        path_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Build decision contract without escalating via guardrails.

        should_avoid_branch and should_stop_finetune are now reflected in
        path_value's branch_history_penalty (see path_value.py) rather than
        acting as independent veto switches here. The Evaluator no longer
        escalates fine_tune→redesign or redesign→abort based on these flags.
        """
        normalized_decision = normalize_token(decision)
        exhausted = bool(
            path_context.get("fine_tune_space_exhausted")
            or path_context.get("should_stop_finetune")
        )
        should_avoid_branch = bool(path_context.get("should_avoid_branch"))
        should_stop_finetune = bool(path_context.get("should_stop_finetune"))
        untried_count = int(path_context.get("untried_fine_tune_candidate_count") or 0)
        if exhausted:
            fine_tune_status = "exhausted"
        elif untried_count > 0:
            fine_tune_status = "available"
        else:
            fine_tune_status = "unknown"

        if path_context.get("experiment_status") == "skipped_duplicate":
            all_candidate_space_exhausted = bool(path_context.get("all_candidate_space_exhausted"))
            available_architectures = path_context.get("available_architecture_candidates_count")
            try:
                available_architectures_count = int(available_architectures)
            except (TypeError, ValueError):
                available_architectures_count = None
            if all_candidate_space_exhausted or (exhausted and available_architectures_count == 0):
                return {
                    "decision": "abort",
                    "effective_decision": "abort",
                    "planner_allowed": False,
                    "allowed_change_scope": "none",
                    "reason_code": "duplicate_search_exhausted",
                    "fine_tune_space_status": {
                        "status": "exhausted",
                        "untried_candidate_count": untried_count,
                        "harmful_or_neutral_tuning_streak": path_context.get("harmful_or_neutral_tuning_streak", 0),
                        "tried_parameters": list(path_context.get("tried_tuning_parameters") or []),
                    },
                    "fine_tune_space_exhausted": True,
                }
            if exhausted:
                return {
                    "decision": "redesign",
                    "effective_decision": "redesign",
                    "planner_allowed": True,
                    "allowed_change_scope": "architecture",
                    "reason_code": "duplicate_current_path_exhausted",
                    "fine_tune_space_status": {
                        "status": "exhausted",
                        "untried_candidate_count": untried_count,
                        "harmful_or_neutral_tuning_streak": path_context.get("harmful_or_neutral_tuning_streak", 0),
                        "tried_parameters": list(path_context.get("tried_tuning_parameters") or []),
                    },
                    "fine_tune_space_exhausted": True,
                }
            if untried_count > 0 and not should_avoid_branch and not should_stop_finetune:
                return {
                    "decision": "fine_tune",
                    "effective_decision": "fine_tune",
                    "planner_allowed": False,
                    "allowed_change_scope": "hyperparameters",
                    "reason_code": "duplicate_needs_parameter_exploration",
                    "fine_tune_space_status": {
                        "status": "available",
                        "untried_candidate_count": untried_count,
                        "harmful_or_neutral_tuning_streak": path_context.get("harmful_or_neutral_tuning_streak", 0),
                        "tried_parameters": list(path_context.get("tried_tuning_parameters") or []),
                    },
                    "fine_tune_space_exhausted": False,
                }

        # Repeated branch failure is search evidence that the current
        # architecture path is exhausted; route back to Planner instead of
        # spending more budget on hyperparameters.
        if normalized_decision == EvaluationDecision.ABORT:
            effective_decision = "abort"
            planner_allowed = False
            reason_code = "abort"
            allowed_scope = "none"
        elif exhausted:
            effective_decision = "redesign"
            planner_allowed = True
            reason_code = "fine_tune_space_exhausted"
            allowed_scope = "architecture"
        elif should_avoid_branch:
            effective_decision = "redesign"
            planner_allowed = True
            reason_code = "repeated_branch_failure"
            allowed_scope = "architecture"
        elif normalized_decision == EvaluationDecision.REDESIGN:
            effective_decision = "redesign"
            planner_allowed = True
            reason_code = "redesign_recommended"
            allowed_scope = "architecture"
        else:
            effective_decision = "fine_tune"
            planner_allowed = False
            reason_code = "fine_tune"
            allowed_scope = "hyperparameters"

        return {
            "decision": effective_decision,
            "effective_decision": effective_decision,
            "planner_allowed": planner_allowed,
            "allowed_change_scope": allowed_scope,
            "reason_code": reason_code,
            "fine_tune_space_status": {
                "status": fine_tune_status,
                "untried_candidate_count": untried_count,
                "harmful_or_neutral_tuning_streak": path_context.get("harmful_or_neutral_tuning_streak", 0),
                "tried_parameters": list(path_context.get("tried_tuning_parameters") or []),
            },
            "fine_tune_space_exhausted": exhausted,
        }

    def _normalize_training_curve_diagnosis(self, diagnosis: Any) -> str:
        normalized = normalize_token(diagnosis)
        return normalized if normalized in TRAINING_CURVE_DIAGNOSES else "unavailable"

    def _available_redesign_values(self) -> Dict[str, List[str]]:
        model_registry = get_model_registry()
        module_registry = get_module_registry()

        data_driven = {canonical_component_token(value) for value in model_registry.get_data_driven_models()}
        data_driven.update(
            canonical_component_token(value)
            for value in module_registry.collect_compatible_values(
                "data_driven_model_type",
                module_type="data_driven",
            )
            if canonical_component_token(value)
        )

        conceptual = set(model_registry.get_conceptual_models())
        conceptual.update(
            module_registry.collect_compatible_values(
                "conceptual_model_type",
                module_type="conceptual",
            )
        )

        coupling = set(COUPLING_STRATEGIES)
        coupling.update(
            module_registry.collect_compatible_values(
                "coupling_strategy",
                module_type="coupling_template",
            )
        )

        return {
            "architecture_family": sorted(ARCHITECTURE_FAMILIES),
            "data_driven_backbone": sorted(data_driven),
            "conceptual_module": sorted(conceptual),
            "coupling_strategy": sorted(coupling),
            "coupling_level": sorted(COUPLING_LEVELS),
            "coupling_object": sorted(COUPLING_OBJECTS),
            "generation_mode": sorted(GENERATION_MODES),
        }

    def _normalize_redesign_target(self, target: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(target, dict):
            return None
        change_type = normalize_token(target.get("change_type"))
        if change_type not in REDESIGN_CHANGE_TYPES:
            return None

        available = self._available_redesign_values().get(change_type, [])
        available_set = set(available)

        def normalize_values(values: Any) -> List[str]:
            if values is None:
                return []
            if not isinstance(values, list):
                values = [values]
            normalized_values = []
            for value in values:
                normalized = canonical_component_token(value) if change_type == "data_driven_backbone" else normalize_token(value)
                if not normalized:
                    continue
                if available_set and normalized not in available_set:
                    continue
                if normalized not in normalized_values:
                    normalized_values.append(normalized)
            return normalized_values

        reason_code = normalize_token(target.get("reason_code"))
        if reason_code not in REDESIGN_REASON_CODES:
            reason_code = "low_nse"

        return {
            "change_type": change_type,
            "avoid": normalize_values(target.get("avoid")),
            "prefer": normalize_values(target.get("prefer")),
            "reason_code": reason_code,
            "reason": str(target.get("reason") or "").strip(),
            **self._normalize_target_signature_fields(target),
        }

    def _normalize_target_signature_fields(self, target: Dict[str, Any]) -> Dict[str, str]:
        keys = {
            "architecture_family": "architecture_family",
            "architecture_type": "architecture_family",
            "data_driven_backbone": "data_driven_backbone",
            "conceptual_module": "conceptual_module",
            "physics_module": "physics_module",
            "coupling_strategy": "coupling_strategy",
        }
        normalized: Dict[str, str] = {}
        for source_key, target_key in keys.items():
            value = target.get(source_key)
            if value in (None, ""):
                continue
            normalized_value = canonical_component_token(value)
            if normalized_value:
                normalized[target_key] = normalized_value
        return normalized

    def _determine_failure_category(
        self,
        decision: str,
        evaluation: Dict[str, Any],
        path_context: Dict[str, Any],
    ) -> Optional[str]:
        if decision == EvaluationDecision.FINE_TUNE:
            return None
        metrics = evaluation.get("metrics") or {}
        if not metrics or metrics.get("NSE") is None:
            return "no_training_metrics"
        if path_context.get("should_stop_finetune"):
            return "tuning_stagnation"
        if path_context.get("should_avoid_branch"):
            return "metric_underperformance"
        if decision == EvaluationDecision.ABORT:
            return "non_recoverable_failure"
        return "metric_underperformance"

    def _build_navigator_gain_signals(
        self,
        *,
        decision: str,
        evaluation: Dict[str, Any],
        path_context: Dict[str, Any],
        llm_signals: Any = None,
    ) -> Dict[str, float]:
        metrics = evaluation.get("metrics") or {}
        nse = self._clamp01(metrics.get("NSE", metrics.get("nse", 0.0)))
        kge = self._clamp01(metrics.get("KGE", metrics.get("kge", 0.0)))
        bias = metrics.get("Bias", metrics.get("Beta-NSE", metrics.get("bias", 0.0)))
        bias_score = max(0.0, 1.0 - abs(float(bias or 0.0)))
        metric_score = self._clamp01(0.55 * nse + 0.30 * kge + 0.15 * bias_score)
        curve = self._normalize_training_curve_diagnosis(path_context.get("training_curve_diagnosis"))
        exhausted = bool(path_context.get("fine_tune_space_exhausted") or path_context.get("should_stop_finetune"))
        avoid_branch = bool(path_context.get("should_avoid_branch"))
        redesign_like = str(decision or "").strip().lower() == EvaluationDecision.REDESIGN
        curve_potential = {
            "still_improving": 0.9,
            "undertrained": 0.85,
            "stable": 0.65,
            "plateau": 0.35,
            "overfitting": 0.25,
            "degrading": 0.15,
        }.get(curve, 0.5)
        signals = {
            "future_potential": metric_score,
            "curve_potential": curve_potential,
            "tuning_potential": 0.2 if exhausted or redesign_like else max(0.65, curve_potential),
            "physical_feasibility": 0.5,
            "cost_penalty": 0.0,
            "structural_bottleneck": 0.8 if redesign_like or exhausted or avoid_branch else 0.2,
            "node_promise": metric_score,
            "physics_redesign_need": 0.5 if redesign_like else 0.2,
            "diversity_gain": 0.6 if redesign_like else 0.4,
            "prune_risk": 0.8 if str(decision or "").strip().lower() == EvaluationDecision.ABORT else 0.1,
        }
        explicit = self._normalize_evaluator_signals(llm_signals)
        signals.update(explicit)
        return {key: self._clamp01(value) for key, value in signals.items()}

    def _normalize_evaluator_signals(self, signals: Any) -> Dict[str, float]:
        if not isinstance(signals, dict):
            return {}
        allowed = {
            "future_potential",
            "curve_potential",
            "tuning_potential",
            "physical_feasibility",
            "cost_penalty",
            "structural_bottleneck",
            "node_promise",
            "physics_redesign_need",
            "diversity_gain",
            "depth_penalty",
            "prune_risk",
        }
        return {
            key: self._clamp01(value)
            for key, value in signals.items()
            if key in allowed
        }

    def _clamp01(self, value: Any) -> float:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, numeric))

    def _build_redesign_target(
        self,
        *,
        decision: str,
        evaluation: Dict[str, Any],
        path_context: Dict[str, Any],
        failure_category: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        if decision != EvaluationDecision.REDESIGN:
            return None

        metrics = evaluation.get("metrics") or {}
        nse = float(metrics.get("NSE", 0.0) or 0.0)
        kge = float(metrics.get("KGE", 0.0) or 0.0)
        bias = metrics.get("Bias")
        if bias is None:
            bias = metrics.get("Beta-NSE", 0.0)
        abs_bias = abs(float(bias or 0.0))

        current_strategy = path_context.get("current_branch_tags") or []
        current_strategy = [
            tag for tag in current_strategy if tag in set(self._available_redesign_values()["coupling_strategy"])
        ]

        reason_code = "low_nse"
        if path_context.get("training_curve_diagnosis") == "plateau":
            reason_code = "curve_plateau"
        elif path_context.get("training_curve_diagnosis") == "overfitting":
            reason_code = "overfitting"
        elif path_context.get("should_avoid_branch"):
            reason_code = "repeated_branch_failure"
        elif kge < 0.55:
            reason_code = "low_kge"
        elif abs_bias > 0.20:
            reason_code = "high_bias"

        available_couplings = self._available_redesign_values()["coupling_strategy"]
        prefer = [
            value
            for value in ["serial_cascade", "dynamic_parameterization", "parallel_fusion", "residual_correction"]
            if value in available_couplings and value not in current_strategy
        ][:2]

        reason = (
            f"Evaluator recommends leaving the current local search path because "
            f"NSE={nse}, KGE={kge}, abs(Bias)={abs_bias}, "
            f"curve={path_context.get('training_curve_diagnosis')}, category={failure_category}."
        )

        return {
            "change_type": "coupling_strategy",
            "avoid": current_strategy[:2],
            "prefer": prefer,
            "reason_code": reason_code,
            "reason": reason,
        }

    def _build_decision_basis(
        self,
        *,
        decision: str,
        evaluation: Dict[str, Any],
        previous_best_nse: Optional[float],
        improvement: Optional[float],
        path_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "decision": decision,
            "metrics_analysis": evaluation.get("metrics_analysis") or {},
            "previous_best_nse": previous_best_nse,
            "improvement": improvement,
            "training_curve_diagnosis": path_context.get("training_curve_diagnosis", "unavailable"),
            "matching_path_attempts": path_context.get("matching_path_attempts", 0),
            "matching_failed_attempts": path_context.get("matching_failed_attempts", 0),
            "should_stop_finetune": bool(path_context.get("should_stop_finetune")),
            "should_avoid_branch": bool(path_context.get("should_avoid_branch")),
        }

    def _infer_path_type(
        self,
        architecture: Dict[str, Any],
        path_info: Optional[Dict[str, Any]] = None,
    ) -> str:
        if path_info and path_info.get("path_type"):
            return str(path_info["path_type"])
        return str(
            architecture.get("architecture_type")
            or (architecture.get("architecture") or {}).get("type")
            or architecture.get("type")
            or "pure_data_driven"
        )

    def _extract_branch_tags(
        self,
        architecture: Dict[str, Any],
        path_info: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        if path_info and path_info.get("branch_tags"):
            return [canonical_component_token(tag) for tag in path_info.get("branch_tags") or [] if str(tag).strip()]

        source = architecture.get("architecture") if isinstance(architecture.get("architecture"), dict) else architecture
        conceptual = (source.get("conceptual_model") or {}).get("model_type")
        data_driven = (source.get("data_driven_model") or {}).get("model_type")
        coupling_config = source.get("coupling") or {}
        coupling = coupling_config.get("strategy") or coupling_config.get("type")
        coupling_level = coupling_config.get("level")
        coupling_object = coupling_config.get("object")

        tags: List[str] = []
        for value in [conceptual, data_driven, coupling, coupling_level, coupling_object]:
            if value:
                normalized = canonical_component_token(value)
                if normalized and normalized not in tags:
                    tags.append(normalized)
        return tags

    def _extract_coupling_semantics(
        self,
        architecture: Dict[str, Any],
        path_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Optional[str]]:
        if path_info and path_info.get("coupling_info"):
            coupling_info = path_info.get("coupling_info") or {}
            return {
                "level": str(coupling_info.get("level")).strip().lower() if coupling_info.get("level") else None,
                "object": str(coupling_info.get("object")).strip().lower() if coupling_info.get("object") else None,
            }

        source = architecture.get("architecture") if isinstance(architecture.get("architecture"), dict) else architecture
        coupling_config = source.get("coupling") or {}
        return {
            "level": str(coupling_config.get("level")).strip().lower() if coupling_config.get("level") else None,
            "object": str(coupling_config.get("object")).strip().lower() if coupling_config.get("object") else None,
        }

    def _extract_model_semantics(
        self,
        architecture: Dict[str, Any],
        path_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        source = architecture.get("architecture") if isinstance(architecture.get("architecture"), dict) else architecture
        if path_info and path_info.get("semantic_backbone"):
            semantic_backbone = canonical_component_token(path_info.get("semantic_backbone"))
        else:
            data_driven = source.get("data_driven_model") or {}
            semantic_backbone = canonical_component_token(
                data_driven.get("model_type")
                or source.get("data_driven_backbone")
                or source.get("model_type")
            )
        if not semantic_backbone:
            for tag in self._extract_branch_tags(architecture, path_info):
                if tag in {"lstm", "gru", "transformer", "mamba", "tcn"}:
                    semantic_backbone = tag
                    break

        execution_model = ""
        if path_info and path_info.get("execution_model"):
            execution_model = normalize_token(path_info.get("execution_model"))
        for value in [
            source.get("execution_model"),
            architecture.get("execution_model"),
            source.get("model_name"),
            architecture.get("model_name"),
            (source.get("data_driven_model") or {}).get("execution_model"),
            (source.get("data_driven_model") or {}).get("model_type"),
        ]:
            if execution_model:
                break
            normalized = normalize_token(value)
            if "cudalstm" in normalized:
                execution_model = "cudalstm"
            elif normalized and canonical_component_token(normalized) != normalized:
                execution_model = normalized

        return {
            "semantic_backbone": semantic_backbone or "unknown",
            "execution_model": execution_model or semantic_backbone or "unknown",
        }

    def _path_record_matches(
        self,
        record: Dict[str, Any],
        current_path_type: str,
        current_branch_tags: List[str],
    ) -> bool:
        path_info = record.get("path_info") or {}
        record_type = str(path_info.get("path_type") or "")
        record_tags = {
            str(tag).strip().lower()
            for tag in path_info.get("branch_tags") or []
            if str(tag).strip()
        }
        current_tags = {tag for tag in current_branch_tags if tag}

        same_type = record_type == current_path_type
        overlapping_tags = bool(record_tags & current_tags) if current_tags else False
        return same_type and (overlapping_tags or not current_tags)

    @staticmethod
    def _is_true_architecture_failure(record: Dict[str, Any]) -> bool:
        """Only count a record as a true architecture failure if it was a full_run
        with poor results or a static_check validation failure.

        Proxy-run aborts and undertrained (<5 epoch) records are excluded because
        they do not reflect true architectural capability — they were prematurely
        terminated before the model had a chance to converge.
        """
        path_info = record.get("path_info") or {}
        run_level = str(path_info.get("run_level") or "").strip().lower()
        observed_epochs = int(path_info.get("observed_epochs") or 0)
        curve_diagnosis = str(path_info.get("training_curve_diagnosis") or "").strip().lower()
        failure_reason = str(path_info.get("failure_reason") or "").strip().lower()

        # Proxy runs should never be counted as true failures.
        if run_level == "proxy_run":
            return False

        # Undertrained runs with ≤5 epochs don't represent real architecture capability.
        if observed_epochs <= 5 and curve_diagnosis == "undertrained":
            return False

        # static_check validation failures ARE true failures.
        if run_level == "static_check":
            return True

        # full_run failures ARE true failures.
        if run_level == "full_run":
            return True

        # Extended proxy runs: only count as failure if trained enough (>8 epochs).
        if run_level == "extended_proxy_15":
            return observed_epochs > 8

        if not run_level and failure_reason in {
            "nse_stagnation",
            "diminishing_returns",
            "low_value_pruned",
            "repeated_branch_failure",
        }:
            return True

        return False

    def _parse_llm_json(self, response: str) -> Dict[str, Any]:
        json_match = re.search(r"```json\s*(.*?)\s*```", response, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(1))

        json_match = re.search(r"\{.*\}", response, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(0))

        raise ValueError("No valid JSON found in evaluator response")
