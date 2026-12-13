"""Pydantic schemas for value-guided scientific model search artifacts."""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from hydroautoscientist.domain.mechanism_graph import CandidateGraph


DecisionType = Literal[
    "promote_budget",
    "continue_fine_tune",
    "local_redesign",
    "global_redesign",
    "add_physics_constraint",
    "prune",
    "stop",
    "fix_engineering_failure",
    "request_diagnostic",
]

ActionType = Literal[
    "fine_tune",
    "local_redesign",
    "global_redesign",
    "add_physics_constraint",
    "replace_coupling",
    "replace_backbone",
    "replace_conceptual_module",
    "adjust_training_budget",
    "diagnostic_only",
    "prune",
    "stop",
]

RunLevel = Literal["static_check", "proxy_run", "full_run"]


class CandidateAction(BaseModel):
    action_id: str
    action_type: ActionType
    description: str
    target_component: Optional[str] = None
    policy_prior: float = Field(ge=0.0, le=1.0)
    expected_effect: Optional[str] = None
    risk: Optional[str] = None
    rationale: Optional[str] = None
    tree_effect: Optional[str] = None
    action_family: Optional[str] = None
    tested_hypotheses: List[str] = Field(default_factory=list)
    constraints: Dict[str, Any] = Field(default_factory=dict)


class PlannerPolicyOutput(BaseModel):
    planner_output_id: str
    state_id: str
    candidate_actions: List[CandidateAction]
    selected_default_action: Optional[str] = None
    generation_constraints: Dict[str, Any] = Field(default_factory=dict)


class CurveFeatures(BaseModel):
    train_loss_slope: Optional[float] = None
    val_loss_slope: Optional[float] = None
    nse_slope: Optional[float] = None
    generalization_gap: Optional[float] = None
    oscillation_score: Optional[float] = None
    convergence_status: str = "unknown"


class CurveSeries(BaseModel):
    epochs: List[int] = Field(default_factory=list)
    train_loss: List[Optional[float]] = Field(default_factory=list)
    val_loss: List[Optional[float]] = Field(default_factory=list)
    val_nse: List[Optional[float]] = Field(default_factory=list)

    def __getitem__(self, key: str) -> Any:
        """Preserve dict-style reads used by existing artifact consumers."""
        return getattr(self, key)

    @model_validator(mode="before")
    @classmethod
    def fill_missing_series(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        epochs = list(normalized.get("epochs") or [])
        for key in ("train_loss", "val_loss", "val_nse"):
            if key not in normalized:
                normalized[key] = [None] * len(epochs)
        return normalized

    @model_validator(mode="after")
    def require_epoch_alignment(self) -> "CurveSeries":
        expected = len(self.epochs)
        if any(len(values) != expected for values in (self.train_loss, self.val_loss, self.val_nse)):
            raise ValueError("curve series values must align with epochs")
        return self


class PhysicsDiagnostics(BaseModel):
    schema_version: int = 1
    status: str = "unavailable"
    reliable: bool = False
    unavailable_reason: Optional[str] = None
    water_balance_error: Optional[float] = None
    peak_flow_bias: Optional[float] = None
    low_flow_bias: Optional[float] = None
    seasonal_bias: Optional[float] = None
    hydrograph_shape_score: Optional[float] = None


MetricReliabilityState = Literal["reliable", "limited_support", "unavailable"]


class MetricReliability(BaseModel):
    state: MetricReliabilityState
    sample_count: int = Field(default=0, ge=0)
    support_count: Optional[int] = Field(default=None, ge=0)
    reason: Optional[str] = None


class MechanismHypothesis(BaseModel):
    hypothesis: str
    confidence: float = Field(ge=0.0, le=1.0)
    supporting_metrics: List[str] = Field(default_factory=list)
    functional_targets: List[str] = Field(default_factory=list)
    evidence_boundary: str = "observational_not_causal"


class DefectContext(BaseModel):
    """Continuous defect observations without a unique architecture label."""

    schema_version: int = 1
    phenomena: Dict[str, Optional[float]] = Field(default_factory=dict)
    reliability: Dict[str, MetricReliability] = Field(default_factory=dict)
    summary_tags: List[str] = Field(default_factory=list)
    mechanism_hypotheses: List[MechanismHypothesis] = Field(default_factory=list)
    functional_targets: List[str] = Field(default_factory=list)
    metric_availability: Dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def prohibit_concrete_candidate_answers(self) -> "DefectContext":
        values = [
            *self.summary_tags,
            *self.functional_targets,
            *(item.hypothesis for item in self.mechanism_hypotheses),
        ]
        blocked = ("candidate_id", "cm.", "phy.", "dd.", "cpl.")
        for value in values:
            normalized = str(value).strip().lower()
            if any(token in normalized for token in blocked):
                raise ValueError(
                    "DefectContext may describe phenomena/functions but not concrete "
                    "module IDs or candidate IDs"
                )
        return self


EvidenceState = Literal["supported", "contraindicated", "insufficient", "unseen"]
DeploymentDecision = Literal["apply", "reject", "abstain"]
ResearchDecision = Literal["test", "defer"]
DecisionRole = Literal[
    "application",
    "exploration",
    "comparator",
    "deferred",
    "rejected",
]


class BasinActionContext(BaseModel):
    hydrologic_vector: List[float] = Field(default_factory=list)
    static_attributes: Dict[str, Any] = Field(default_factory=dict)
    representation_schema: Optional[str] = None


class ParentActionContext(BaseModel):
    architecture_signature: str
    canonical_graph_hash: Optional[str] = None
    mechanism_stack: Dict[str, Any] = Field(default_factory=dict)
    training_sufficiency: str = "unknown"


class DataActionContext(BaseModel):
    dynamic_inputs: List[str] = Field(default_factory=list)
    static_attributes: List[str] = Field(default_factory=list)
    target_variables: List[str] = Field(default_factory=list)
    split_signature: Optional[str] = None


class ActionContext(BaseModel):
    schema_version: int = 1
    basin_context: BasinActionContext
    defect_context: DefectContext
    parent_context: ParentActionContext
    data_context: DataActionContext


class ActionEffectSummary(BaseModel):
    basin_count: int = Field(default=0, ge=0)
    seed_count: int = Field(default=0, ge=0)
    mean_delta_nse: Optional[float] = None
    negative_transfer_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    notes: Optional[str] = None


class ActionEvidence(BaseModel):
    action_family: str
    evidence_state: EvidenceState
    parent_scope: str
    effect_summary: ActionEffectSummary = Field(default_factory=ActionEffectSummary)
    mechanism_endpoint: Dict[str, Any] = Field(default_factory=dict)
    counterexamples: List[Dict[str, Any]] = Field(default_factory=list)
    evidence_scope: str = "none"
    evidence_references: List[str] = Field(default_factory=list)
    transfer_validated: bool = False
    risk_controlled: bool = False


class ActionFeasibility(BaseModel):
    action_family: str
    implementation_verified: bool = False
    data_supported: bool = False
    leakage_safe: bool = True
    candidate_graph_ids: List[str] = Field(default_factory=list)
    mutation_kinds: List[str] = Field(default_factory=list)
    failure_reasons: List[str] = Field(default_factory=list)


class FunctionalActionCandidate(BaseModel):
    action_family: str
    evidence: ActionEvidence
    feasibility: ActionFeasibility
    scientifically_plausible: bool = False
    information_value: Literal["high", "medium", "low", "unknown"] = "unknown"
    experiment_cost: Literal["low", "medium", "high", "unknown"] = "unknown"

    @model_validator(mode="after")
    def require_matching_action_family(self) -> "FunctionalActionCandidate":
        if not (
            self.action_family
            == self.evidence.action_family
            == self.feasibility.action_family
        ):
            raise ValueError("Action family must match evidence and feasibility")
        return self


class ConditionalActionDecision(BaseModel):
    action_family: str
    deployment_decision: DeploymentDecision
    research_decision: ResearchDecision
    decision_role: DecisionRole
    reason_codes: List[str] = Field(default_factory=list)
    evidence_state: EvidenceState
    candidate_graph_ids: List[str] = Field(default_factory=list)
    evidence_references: List[str] = Field(default_factory=list)
    parent_architecture_signature: str


class ActionDecisionPacket(BaseModel):
    schema_version: int = 1
    policy_mode: Literal["shadow", "active"] = "shadow"
    authoritative: bool = False
    action_context: ActionContext
    decisions: List[ConditionalActionDecision] = Field(default_factory=list)


class PlannerGraphCandidate(BaseModel):
    """One strictly enumerated graph exposed on Planner's bounded frontier."""

    candidate_graph_id: str
    source_action_id: str
    action_family: str
    decision_role: Literal["application", "exploration"]
    policy_prior: float = Field(ge=0.0, le=1.0)
    candidate: CandidateGraph

    @model_validator(mode="after")
    def require_matching_candidate_identity(self) -> "PlannerGraphCandidate":
        if self.candidate_graph_id != self.candidate.candidate_graph_id:
            raise ValueError("Planner graph candidate ID does not match CandidateGraph")
        if self.action_family != self.candidate.action_family:
            raise ValueError("Planner action family does not match CandidateGraph")
        return self


class PlannerGraphFrontier(BaseModel):
    """Legal graph choices after action policy and deterministic graph gates."""

    schema_version: int = 1
    planner_output_id: str
    parent_graph_hash: str
    authoritative: bool = False
    candidates: List[PlannerGraphCandidate] = Field(default_factory=list)
    omitted_action_families: Dict[str, List[str]] = Field(default_factory=dict)


class ModelPathState(BaseModel):
    state_id: str
    task_id: str
    path_id: str
    iteration: int = Field(ge=1)
    task_profile: Dict[str, Any] = Field(default_factory=dict)
    data_conditions: Dict[str, Any] = Field(default_factory=dict)
    architecture: Dict[str, Any] = Field(default_factory=dict)
    latest_metrics: Dict[str, float] = Field(default_factory=dict)
    curve_features: Dict[str, Any] = Field(default_factory=dict)
    physics_diagnostics: Dict[str, Any] = Field(default_factory=dict)
    path_history: Dict[str, Any] = Field(default_factory=dict)


class EvidencePackage(BaseModel):
    evidence_id: str
    state_id: str
    action_id: str
    run_level: RunLevel
    budget_stage: Optional[str] = None
    target_full_epochs: Optional[int] = None
    observed_epochs: Optional[int] = None
    checkpoint_reused: Optional[bool] = None
    checkpoint_reuse_error: Optional[str] = None
    metric_snapshot: Dict[str, float] = Field(default_factory=dict)
    curve_series: CurveSeries = Field(default_factory=CurveSeries)
    curve_features: CurveFeatures = Field(default_factory=CurveFeatures)
    physics_diagnostics: PhysicsDiagnostics = Field(default_factory=PhysicsDiagnostics)
    runtime_cost: Dict[str, Any] = Field(default_factory=dict)
    future_performance: Dict[str, Any] = Field(default_factory=dict)
    promotion: Dict[str, Any] = Field(default_factory=dict)
    failure: Optional[Dict[str, Any]] = None
    artifacts: Dict[str, str] = Field(default_factory=dict)


class ExperienceRecord(BaseModel):
    experience_id: Optional[str] = None
    task_id: Optional[str] = None
    task_name: Optional[str] = None
    task_profile: Dict[str, Any] = Field(default_factory=dict)
    basin_regime_profile: Dict[str, Any] = Field(default_factory=dict)
    architecture: Dict[str, Any] = Field(default_factory=dict)
    data_conditions: Dict[str, Any] = Field(default_factory=dict)
    state: Dict[str, Any] = Field(default_factory=dict)
    action: Dict[str, Any] = Field(default_factory=dict)
    early_evidence: Dict[str, Any] = Field(default_factory=dict)
    final_outcome: Dict[str, Any] = Field(default_factory=dict)
    evaluator_output: Dict[str, Any] = Field(default_factory=dict)
    outcome_label: str = "inconclusive"
    experiment_fingerprint: Optional[str] = None
    budget_stage: Optional[str] = None
    future_performance: Dict[str, Any] = Field(default_factory=dict)
    promotion: Dict[str, Any] = Field(default_factory=dict)
    checkpoint_reused: Optional[bool] = None


class EvaluatorValueOutput(BaseModel):
    evaluator_output_id: str
    state_id: str
    path_id: str
    path_value: float = Field(ge=0.0, le=1.0)
    value_confidence: float = Field(ge=0.0, le=1.0)
    decision: DecisionType
    budget_level: Optional[str] = None
    diagnosis: Dict[str, Any] = Field(default_factory=dict)
    recommended_next_actions: List[Dict[str, Any]] = Field(default_factory=list)
    redesign_target: Optional[Dict[str, Any]] = None
    prune_reason: Optional[str] = None
    evidence_summary: Optional[str] = None
    future_performance: Dict[str, Any] = Field(default_factory=dict)
    promotion: Dict[str, Any] = Field(default_factory=dict)


class SearchTreeNode(BaseModel):
    node_id: str
    parent_id: Optional[str] = None
    path_id: str
    iteration: int
    state_id: str
    action_from_parent: Optional[Dict[str, Any]] = None
    architecture: Dict[str, Any] = Field(default_factory=dict)
    policy_prior: float = 0.0
    value_score: Optional[float] = None
    value_confidence: Optional[float] = None
    visit_count: int = 0
    search_priority: Optional[float] = None
    status: str = "created"
    decision: Optional[str] = None
    evidence_path: Optional[str] = None
    evaluator_output_path: Optional[str] = None
