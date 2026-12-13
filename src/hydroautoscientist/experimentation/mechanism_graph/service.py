"""Feature-gated shadow compilation and auditable graph artifact writing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Optional

from ruamel.yaml import YAML

from hydroautoscientist.domain.mechanism_graph import (
    CanonicalGraphIR,
    ExecutablePlan,
    GraphPreflightReport,
    GraphValidationReport,
    HydroGraph,
)
from hydroautoscientist.experimentation.mechanism_graph.canonical import (
    canonicalize_graph,
)
from hydroautoscientist.experimentation.mechanism_graph.compiler import (
    HydroGraphCompiler,
)
from hydroautoscientist.experimentation.mechanism_graph.legacy import (
    LegacyArchitectureToHydroGraph,
)
from hydroautoscientist.experimentation.mechanism_graph.preflight import GraphPreflight
from hydroautoscientist.experimentation.mechanism_graph.trainable_cache import (
    TrainableGraphCache,
    TrainableGraphDecision,
)
from hydroautoscientist.experimentation.mechanism_graph.validator import GraphValidator


MechanismGraphMode = Literal["disabled", "shadow", "active"]


def mechanism_graph_mode(config: Mapping[str, Any]) -> MechanismGraphMode:
    """Read the opt-in mode; absence always preserves the legacy path."""

    experimentation = config.get("experimentation")
    if not isinstance(experimentation, Mapping):
        return "disabled"
    raw = experimentation.get("mechanism_graph")
    if not isinstance(raw, Mapping):
        return "disabled"
    mode = str(raw.get("mode") or "disabled").strip().lower()
    if mode not in {"disabled", "shadow", "active"}:
        raise ValueError(f"Unsupported experimentation.mechanism_graph.mode {mode!r}")
    return mode  # type: ignore[return-value]


@dataclass(frozen=True)
class MechanismGraphCompilation:
    """One fully traceable result; shadow results are never training inputs."""

    mode: MechanismGraphMode
    graph: HydroGraph
    validation: GraphValidationReport
    canonical: CanonicalGraphIR
    plan: ExecutablePlan
    preflight: Optional[GraphPreflightReport]
    training_admission: Optional[TrainableGraphDecision]
    execution_allowed: bool


class MechanismGraphService:
    """Translate, validate and compile without generating arbitrary Python code."""

    def __init__(
        self,
        *,
        mode: MechanismGraphMode = "shadow",
        validator: Optional[GraphValidator] = None,
        translator: Optional[LegacyArchitectureToHydroGraph] = None,
        trainable_cache: Optional[TrainableGraphCache] = None,
        training_contract: Optional[Mapping[str, Any]] = None,
    ):
        if mode not in {"disabled", "shadow", "active"}:
            raise ValueError(f"Unsupported mechanism graph mode {mode!r}")
        self.mode = mode
        self.validator = validator or GraphValidator()
        self.translator = translator or LegacyArchitectureToHydroGraph()
        self.compiler = HydroGraphCompiler(validator=self.validator)
        self.trainable_cache = trainable_cache
        self.training_contract = (
            dict(training_contract) if training_contract is not None else None
        )

    def compile_legacy(
        self,
        *,
        architecture: dict[str, Any],
        module_plan: dict[str, Any],
        artifact_dir: Optional[Path] = None,
        preflight: Optional[GraphPreflight] = None,
        batch: Any = None,
        e5_training_authorized: bool = False,
    ) -> MechanismGraphCompilation:
        graph = self.translator.translate(architecture, module_plan=module_plan)
        return self.compile_graph(
            graph=graph,
            artifact_dir=artifact_dir,
            preflight=preflight,
            batch=batch,
            e5_training_authorized=e5_training_authorized,
        )

    def compile_graph(
        self,
        *,
        graph: HydroGraph,
        artifact_dir: Optional[Path] = None,
        preflight: Optional[GraphPreflight] = None,
        batch: Any = None,
        e5_training_authorized: bool = False,
    ) -> MechanismGraphCompilation:
        """Compile one graph and require an exact G6 cache hit in active mode."""

        if self.mode == "disabled":
            raise RuntimeError(
                "Mechanism graph mode is disabled; the legacy renderer remains authoritative"
            )
        if self.mode == "active" and not e5_training_authorized:
            raise PermissionError(
                "Active graph execution requires explicit E5 training authorization"
            )
        if self.mode == "active" and not self.validator.module_gate_configured:
            raise PermissionError(
                "Active graph execution requires a strict M3 implementation-lineage gate"
            )
        if self.mode == "active" and preflight is None:
            raise PermissionError(
                "Active graph execution requires a passed G4/G5 CPU preflight"
            )
        if self.mode == "active" and (
            self.trainable_cache is None or self.training_contract is None
        ):
            raise PermissionError(
                "Active graph execution requires an exact G6 trainable-cache admission"
            )

        validation = self.validator.validate(graph)
        if not validation.passed:
            detail = "; ".join(
                f"{issue.gate}/{issue.code}: {issue.message}"
                for issue in validation.issues
            )
            raise ValueError(f"Mechanism graph validation failed: {detail}")
        canonical = canonicalize_graph(graph)
        plan = self.compiler.compile_canonical(canonical)
        training_admission = None
        if self.mode == "active":
            assert self.trainable_cache is not None
            assert self.training_contract is not None
            training_admission = self.trainable_cache.lookup(
                graph,
                training_contract=self.training_contract,
            )
            if not training_admission.engineering_trainable:
                raise PermissionError(
                    "Active graph execution rejected by G6 trainable cache: "
                    + training_admission.reason
                )
        preflight_report = None
        if preflight is not None:
            if batch is None:
                raise ValueError("A batch is required when graph preflight is requested")
            preflight_report = preflight.run(plan, batch)

        result = MechanismGraphCompilation(
            mode=self.mode,
            graph=graph,
            validation=validation,
            canonical=canonical,
            plan=plan,
            preflight=preflight_report,
            training_admission=training_admission,
            execution_allowed=(
                self.mode == "active"
                and e5_training_authorized
                and preflight_report is not None
                and preflight_report.passed
                and training_admission is not None
                and training_admission.engineering_trainable
            ),
        )
        if artifact_dir is not None:
            self.write_artifacts(result, artifact_dir)
        return result

    @staticmethod
    def write_artifacts(result: MechanismGraphCompilation, artifact_dir: Path) -> None:
        artifact_dir = Path(artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        yaml = YAML()
        yaml.default_flow_style = False
        with (artifact_dir / "mechanism_graph.yaml").open("w", encoding="utf-8") as handle:
            yaml.dump(result.graph.model_dump(mode="json"), handle)
        payloads = {
            "canonical_graph_ir.json": result.canonical.model_dump(mode="json"),
            "executable_plan.json": result.plan.model_dump(mode="json"),
            "graph_validation_report.json": result.validation.model_dump(mode="json"),
            "mechanism_graph_compile_manifest.json": {
                "schema_version": 1,
                "mode": result.mode,
                "canonical_graph_hash": result.canonical.canonical_graph_hash,
                "execution_allowed": result.execution_allowed,
                "preflight_status": (
                    result.preflight.status if result.preflight is not None else "not_run"
                ),
                "engineering_trainable": (
                    result.training_admission.engineering_trainable
                    if result.training_admission is not None
                    else False
                ),
                "scientific_recommendation": (
                    result.training_admission.scientific_recommendation
                    if result.training_admission is not None
                    else False
                ),
                "training_admission_reason": (
                    result.training_admission.reason
                    if result.training_admission is not None
                    else "not_requested_in_shadow_mode"
                ),
            },
        }
        if result.preflight is not None:
            payloads["graph_preflight_report.json"] = result.preflight.model_dump(
                mode="json"
            )
        for filename, payload in payloads.items():
            (artifact_dir / filename).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
