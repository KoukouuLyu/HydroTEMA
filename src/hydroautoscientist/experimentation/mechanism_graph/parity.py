"""E2 forward-equivalence harness for legacy coupling renderers."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch

from hydroautoscientist.domain.architecture_semantics import canonical_component_token
from hydroautoscientist.domain.mechanism_graph import LegacyParityReport
from hydroautoscientist.experimentation.mechanism_graph.canonical import canonicalize_graph
from hydroautoscientist.experimentation.mechanism_graph.compiler import HydroGraphCompiler
from hydroautoscientist.experimentation.mechanism_graph.executor import GraphExecutor
from hydroautoscientist.experimentation.mechanism_graph.legacy import (
    LegacyArchitectureToHydroGraph,
)
from hydroautoscientist.experimentation.mechanism_graph.runtime import (
    HydroGraphRuntimeFactory,
    NHInputLayerNode,
    NHPredictionHeadNode,
)
from hydroautoscientist.experimentation.mechanism_graph.operators import (
    ConceptualParameterHead,
    LearnableConvexFusion,
    LearnableStateProjection,
)
from hydroautoscientist.experimentation.module_library import ModuleRegistry


def _load_renderer(path: Path):
    name = "hydroautoscientist_legacy_renderer_" + hashlib.sha256(
        str(path.resolve()).encode("utf-8")
    ).hexdigest()[:16]
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load legacy renderer {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


class LegacyCouplingParityHarness:
    """Render the old model, translate it, copy weights, and compare outputs."""

    def __init__(self, module_registry: Optional[ModuleRegistry] = None):
        self._modules = module_registry or ModuleRegistry()
        self._translator = LegacyArchitectureToHydroGraph(self._modules)

    def run(
        self,
        *,
        architecture: Dict[str, Any],
        module_plan: Dict[str, Any],
        cfg: Any,
        batch: Dict[str, Any],
        tolerance: float = 1e-6,
    ) -> LegacyParityReport:
        strategy = self._strategy(architecture, module_plan)
        if strategy == "physics_constraint_loss":
            from hydroautoscientist.experimentation.physical_target_scaler import (
                physical_target_scaler_scope,
            )

            targets = list(cfg.target_variables)
            with physical_target_scaler_scope(
                targets,
                [0.0] * len(targets),
                [1.0] * len(targets),
                source="legacy_graph_parity_identity_scaler",
            ):
                return self._run_ready(
                    strategy=strategy,
                    architecture=architecture,
                    module_plan=module_plan,
                    cfg=cfg,
                    batch=batch,
                    tolerance=tolerance,
                )
        return self._run_ready(
            strategy=strategy,
            architecture=architecture,
            module_plan=module_plan,
            cfg=cfg,
            batch=batch,
            tolerance=tolerance,
        )

    def _run_ready(
        self,
        *,
        strategy: str,
        architecture: Dict[str, Any],
        module_plan: Dict[str, Any],
        cfg: Any,
        batch: Dict[str, Any],
        tolerance: float,
    ) -> LegacyParityReport:
        legacy_model = self._build_legacy_model(
            architecture=architecture,
            module_plan=module_plan,
            cfg=cfg,
        )
        graph = self._translator.translate(architecture, module_plan=module_plan)
        canonical = canonicalize_graph(graph)
        plan = HydroGraphCompiler().compile_canonical(canonical)
        executor = GraphExecutor(plan, node_factory=HydroGraphRuntimeFactory(cfg, self._modules))
        self._copy_parameters(legacy_model, executor, canonical)
        legacy_model.eval()
        executor.eval()
        with torch.no_grad():
            reference = legacy_model(batch)
            candidate = executor(batch)
        report = self._compare(
            strategy=strategy,
            graph_hash=canonical.canonical_graph_hash,
            reference=reference,
            candidate=candidate,
            tolerance=float(tolerance),
        )
        gradient_errors, missing_gradients, extra_gradients, gradient_issues = (
            self._compare_gradients(
                legacy_model=legacy_model,
                executor=executor,
                canonical=canonical,
                batch=batch,
                tolerance=float(tolerance),
            )
        )
        report.gradient_max_abs_errors = gradient_errors
        report.missing_gradient_keys = missing_gradients
        report.extra_gradient_keys = extra_gradients
        report.issues.extend(gradient_issues)
        if report.issues:
            report.status = "failed"
        return report

    @staticmethod
    def _strategy(architecture: Dict[str, Any], module_plan: Dict[str, Any]) -> str:
        body = architecture.get("architecture") if isinstance(architecture.get("architecture"), dict) else architecture
        coupling = dict(body.get("coupling") or {})
        return canonical_component_token(
            coupling.get("strategy")
            or body.get("coupling_strategy")
            or module_plan.get("coupling_strategy")
            or ""
        )

    def _build_legacy_model(
        self,
        *,
        architecture: Dict[str, Any],
        module_plan: Dict[str, Any],
        cfg: Any,
    ):
        coupling_id = str(module_plan["selected_coupling_template"])
        coupling_root = self._modules.get_module_asset_path(coupling_id)
        if coupling_root is None:
            raise FileNotFoundError(f"Missing coupling asset {coupling_id}")
        renderer = _load_renderer(coupling_root / "renderer.py")
        module_sources: dict[str, dict[str, str]] = {}
        module_specs: dict[str, dict[str, Any]] = {}
        for key in (
            "selected_data_driven_module",
            "selected_conceptual_module",
            "selected_physics_module",
        ):
            module_id = module_plan.get(key)
            if not module_id:
                continue
            module = self._modules.get_module(str(module_id))
            root = self._modules.get_module_asset_path(str(module_id))
            if module is None or root is None:
                raise FileNotFoundError(f"Missing selected module asset {module_id}")
            sources: dict[str, str] = {}
            for filename in ("branch.py", "spec.yaml"):
                path = root / filename
                if path.is_file():
                    sources[filename] = path.read_text(encoding="utf-8")
            module_sources[key] = sources
            module_specs[key] = module.to_dict()
        conceptual_id = str(module_plan.get("selected_conceptual_module") or "")
        conceptual = self._modules.get_module(conceptual_id) if conceptual_id else None
        blueprint = {
            "conceptual_branch": {
                "model_type": conceptual.mechanism_family if conceptual is not None else ""
            }
        }
        code = renderer.render_model(
            class_name="LegacyParityReferenceModel",
            module_sources=module_sources,
            module_specs=module_specs,
            blueprint=blueprint,
            model_name="legacy_parity_reference",
            architecture=architecture,
        )
        namespace: dict[str, Any] = {}
        exec(compile(code, "<legacy-coupling-parity>", "exec"), namespace, namespace)
        return namespace["LegacyParityReferenceModel"](cfg)

    @staticmethod
    def _copy_parameters(legacy_model: Any, executor: GraphExecutor, canonical: Any) -> None:
        role_by_node = {node.node_id: node.role for node in canonical.nodes}
        module_id_by_node = {node.node_id: node.module_id for node in canonical.nodes}
        for node_id, module in executor.nodes.items():
            role = role_by_node[node_id]
            module_id = module_id_by_node[node_id]
            if module_id == "runtime.nh_input_layer":
                assert isinstance(module, NHInputLayerNode)
                module.layer.load_state_dict(legacy_model.embedding_net.state_dict())
            elif role == "data_driven":
                module.load_state_dict(legacy_model.data_branch.state_dict())
            elif role == "conceptual_core":
                module.load_state_dict(legacy_model.conceptual_branch.state_dict())
            elif module_id == "runtime.nh_prediction_head":
                assert isinstance(module, NHPredictionHeadNode)
                module.head.load_state_dict(legacy_model.head.state_dict())
            elif role == "state_projection":
                assert isinstance(module, LearnableStateProjection)
                module.linear.load_state_dict(legacy_model.conceptual_proj.state_dict())
            elif role == "prediction_fusion":
                assert isinstance(module, LearnableConvexFusion)
                module.raw_weight.data.copy_(legacy_model.fusion_weight.data)
            elif role == "parameter_head":
                assert isinstance(module, ConceptualParameterHead)
                module.linear.load_state_dict(legacy_model.parameter_head.state_dict())
            elif role == "constraint":
                legacy_state = legacy_model.state_dict()
                current = module.state_dict()
                for key in list(current):
                    if key in legacy_state:
                        current[key] = legacy_state[key]
                module.load_state_dict(current)

    @staticmethod
    def _compare(
        *,
        strategy: str,
        graph_hash: str,
        reference: Dict[str, Any],
        candidate: Dict[str, Any],
        tolerance: float,
    ) -> LegacyParityReport:
        reference_keys = set(reference)
        candidate_keys = set(candidate)
        missing = sorted(reference_keys - candidate_keys)
        extra = sorted(candidate_keys - reference_keys)
        errors: dict[str, float] = {}
        issues: list[str] = []
        def compare_value(key: str, left: Any, right: Any) -> None:
            if left is None or right is None:
                if left is not right:
                    issues.append(f"Output {key!r} differs: {left!r} vs {right!r}")
                return
            if isinstance(left, Mapping) and isinstance(right, Mapping):
                left_keys = set(left)
                right_keys = set(right)
                if left_keys != right_keys:
                    issues.append(
                        f"Nested output {key!r} keys differ: "
                        f"{sorted(left_keys)} vs {sorted(right_keys)}"
                    )
                for nested_key in sorted(left_keys & right_keys):
                    compare_value(f"{key}.{nested_key}", left[nested_key], right[nested_key])
                return
            if not torch.is_tensor(left) or not torch.is_tensor(right):
                if left != right:
                    issues.append(f"Non-tensor output {key!r} differs")
                return
            if left.shape != right.shape:
                issues.append(
                    f"Output {key!r} shape differs: {tuple(left.shape)} vs {tuple(right.shape)}"
                )
                return
            error = float((left - right).detach().abs().max().item()) if left.numel() else 0.0
            errors[key] = error
            if error > tolerance:
                issues.append(
                    f"Output {key!r} max_abs_error={error} exceeds tolerance={tolerance}"
                )

        for key in sorted(reference_keys & candidate_keys):
            compare_value(key, reference[key], candidate[key])
        if missing:
            issues.append(f"Missing output keys: {missing}")
        if extra:
            issues.append(f"Extra output keys: {extra}")
        return LegacyParityReport(
            status="failed" if issues else "passed",
            coupling_strategy=strategy,
            canonical_graph_hash=graph_hash,
            tolerance=tolerance,
            max_abs_errors=errors,
            missing_output_keys=missing,
            extra_output_keys=extra,
            issues=issues,
        )

    @classmethod
    def _compare_gradients(
        cls,
        *,
        legacy_model: Any,
        executor: GraphExecutor,
        canonical: Any,
        batch: Dict[str, Any],
        tolerance: float,
    ) -> tuple[dict[str, float], list[str], list[str], list[str]]:
        legacy_model.zero_grad(set_to_none=True)
        executor.zero_grad(set_to_none=True)
        reference = legacy_model(batch)
        candidate = executor(batch)
        reference_objective = reference["y_hat"].float().pow(2).mean()
        candidate_objective = candidate["y_hat"].float().pow(2).mean()
        if torch.is_tensor(reference.get("physics_penalty")):
            reference_objective = reference_objective + reference["physics_penalty"].float().mean()
        if torch.is_tensor(candidate.get("physics_penalty")):
            candidate_objective = candidate_objective + candidate["physics_penalty"].float().mean()
        reference_objective.backward()
        candidate_objective.backward()
        left = cls._legacy_gradient_map(legacy_model)
        right = cls._graph_gradient_map(executor, canonical)
        left_keys = set(left)
        right_keys = set(right)
        missing = sorted(left_keys - right_keys)
        extra = sorted(right_keys - left_keys)
        errors: dict[str, float] = {}
        issues: list[str] = []
        for key in sorted(left_keys & right_keys):
            if left[key].shape != right[key].shape:
                issues.append(
                    f"Gradient {key!r} shape differs: {tuple(left[key].shape)} vs "
                    f"{tuple(right[key].shape)}"
                )
                continue
            error = float((left[key] - right[key]).detach().abs().max().item())
            errors[key] = error
            if error > tolerance:
                issues.append(
                    f"Gradient {key!r} max_abs_error={error} exceeds tolerance={tolerance}"
                )
        if missing:
            issues.append(f"Missing gradient keys: {missing}")
        if extra:
            issues.append(f"Extra gradient keys: {extra}")
        return errors, missing, extra, issues

    @staticmethod
    def _named_gradients(module: Any, prefix: str) -> dict[str, torch.Tensor]:
        gradients: dict[str, torch.Tensor] = {}
        for name, parameter in module.named_parameters():
            if parameter.grad is not None:
                gradients[f"{prefix}.{name}" if name else prefix] = parameter.grad.detach().clone()
        return gradients

    @classmethod
    def _legacy_gradient_map(cls, model: Any) -> dict[str, torch.Tensor]:
        gradients: dict[str, torch.Tensor] = {}
        for attribute, prefix in (
            ("embedding_net", "embedding_net"),
            ("data_branch", "data_branch"),
            ("conceptual_branch", "conceptual_branch"),
            ("head", "head"),
            ("conceptual_proj", "state_projection"),
            ("parameter_head", "parameter_head"),
        ):
            module = getattr(model, attribute, None)
            if module is not None:
                gradients.update(cls._named_gradients(module, prefix))
        fusion = getattr(model, "fusion_weight", None)
        if fusion is not None and fusion.grad is not None:
            gradients["prediction_fusion.raw_weight"] = fusion.grad.detach().clone()
        claimed = {
            "recession_k_raw",
            "log_c0",
        }
        for name in claimed:
            parameter = getattr(model, name, None)
            if parameter is not None and parameter.grad is not None:
                gradients[f"constraint.{name}"] = parameter.grad.detach().clone()
        for attribute in ("storage_change_head", "baseflow_fraction_head"):
            module = getattr(model, attribute, None)
            if module is not None:
                gradients.update(cls._named_gradients(module, f"constraint.{attribute}"))
        return gradients

    @classmethod
    def _graph_gradient_map(cls, executor: GraphExecutor, canonical: Any) -> dict[str, torch.Tensor]:
        gradients: dict[str, torch.Tensor] = {}
        role_by_node = {node.node_id: node.role for node in canonical.nodes}
        module_id_by_node = {node.node_id: node.module_id for node in canonical.nodes}
        for node_id, module in executor.nodes.items():
            role = role_by_node[node_id]
            module_id = module_id_by_node[node_id]
            if module_id == "runtime.nh_input_layer":
                gradients.update(cls._named_gradients(module.layer, "embedding_net"))
            elif role == "data_driven":
                gradients.update(cls._named_gradients(module, "data_branch"))
            elif role == "conceptual_core":
                gradients.update(cls._named_gradients(module, "conceptual_branch"))
            elif module_id == "runtime.nh_prediction_head":
                gradients.update(cls._named_gradients(module.head, "head"))
            elif role == "state_projection":
                gradients.update(cls._named_gradients(module.linear, "state_projection"))
            elif role == "prediction_fusion" and module.raw_weight.grad is not None:
                gradients["prediction_fusion.raw_weight"] = module.raw_weight.grad.detach().clone()
            elif role == "parameter_head":
                gradients.update(cls._named_gradients(module.linear, "parameter_head"))
            elif role == "constraint":
                gradients.update(cls._named_gradients(module, "constraint"))
        return gradients
