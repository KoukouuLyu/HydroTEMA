"""Runtime factories that reuse the current module-library branch assets."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any, Optional, Type

import torch
import torch.nn as nn

from hydroautoscientist.domain.mechanism_graph import ExecutableOperation
from hydroautoscientist.experimentation.mechanism_graph.executor import (
    RegisteredNodeFactory,
)
from hydroautoscientist.experimentation.module_library import ModuleRegistry


def _load_asset_symbol(path: Path, symbol: str) -> Any:
    digest = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:16]
    module_name = f"hydroautoscientist_graph_asset_{digest}"
    module = sys.modules.get(module_name)
    if module is None:
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load graph asset {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    if not hasattr(module, symbol):
        raise AttributeError(f"Graph asset {path} does not define {symbol}")
    return getattr(module, symbol)


def _nh_output_size(cfg: Any) -> int:
    size = len(cfg.target_variables)
    head = str(getattr(cfg, "head", "regression")).lower()
    if head == "gmm":
        size *= 3 * int(cfg.n_distributions)
    elif head == "cmal":
        size *= 4 * int(cfg.n_distributions)
    elif head == "umal":
        size *= 2
    return size


class NHInputLayerNode(nn.Module):
    def __init__(self, cfg: Any):
        super().__init__()
        from neuralhydrology.modelzoo.inputlayer import InputLayer

        self.layer = InputLayer(cfg)

    @property
    def output_size(self) -> int:
        return int(self.layer.output_size)

    def forward(self, data: Any) -> torch.Tensor:
        return self.layer(data)


class NHPredictionHeadNode(nn.Module):
    def __init__(
        self,
        cfg: Any,
        config: dict[str, Any],
        n_in: int | None = None,
    ):
        super().__init__()
        from neuralhydrology.modelzoo.head import get_head

        self.output_key = str(config["output_key"])
        # The prediction head consumes the same sequence features the
        # data-driven branch produces; its width must be the resolved NH
        # embedding size (which tracks the run-time hidden_size), matching
        # what _data_factory uses for the branch.  The factory supplies the
        # authoritative width; the graph's frozen n_in is only a fallback.
        if "runtime_neural_width_offset" in config:
            n_in = int(cfg.hidden_size) + int(config["runtime_neural_width_offset"])
        else:
            n_in = config.get("resolved_n_in")
        if n_in is None:
            n_in = int(config.get("n_in") or 64)
        self.head = get_head(
            cfg=cfg,
            n_in=int(n_in),
            n_out=_nh_output_size(cfg),
        )
        dropout = float(getattr(cfg, "output_dropout", 0.0))
        self.dropout = nn.Dropout(dropout) if config.get("apply_dropout", True) else nn.Identity()

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        output = self.head(self.dropout(features))
        return {self.output_key: output["y_hat"]}


class HydroGraphRuntimeFactory(RegisteredNodeFactory):
    """Build only registered asset branches and fixed NH adapter nodes."""

    def __init__(self, cfg: Any, module_registry: Optional[ModuleRegistry] = None):
        super().__init__()
        self.cfg = cfg
        self.modules = module_registry or ModuleRegistry()
        probe_input_layer = NHInputLayerNode(cfg)
        self._embedded_input_size = probe_input_layer.output_size
        self.register("runtime.nh_input_layer", lambda config: NHInputLayerNode(cfg))
        self.register(
            "runtime.nh_prediction_head",
            lambda config: NHPredictionHeadNode(
                cfg,
                config,
                n_in=self._embedded_input_size
                + int(config.get("input_size_extra", 0)),
            ),
        )
        self._register_branch_assets()

    def create(self, operation: ExecutableOperation) -> nn.Module:
        # The upstream data branch uses cfg.hidden_size after tuning. Keep
        # its conceptual parameter readout aligned with that actual width.
        if operation.module_id == "op.conceptual_parameter_head":
            operation = operation.model_copy(update={
                "config": {**operation.config, "hidden_size": int(self.cfg.hidden_size)},
            })
        if operation.module_id == "op.physical_flux_merge":
            operation = operation.model_copy(update={
                "config": {**operation.config, "target_variables": list(self.cfg.target_variables)},
            })
        module = super().create(operation)
        if operation.config.get("calibrated_coordinates"):
            from hydroautoscientist.experimentation.mechanism_graph.calibrated_processes import CalibratedProcessCoordinates
            module = CalibratedProcessCoordinates(module, operation.config["calibrated_coordinates"])
        if operation.module_id == "op.conceptual_parameter_head" and operation.config.get("initialize_zero"):
            with torch.no_grad():
                for parameter in module.parameters():
                    parameter.zero_()
        return module

    def _register_branch_assets(self) -> None:
        for module in self.modules.list_modules():
            if module.module_type == "physics":
                from hydroautoscientist.experimentation.mechanism_graph.physics_constraints import (
                    LegacyPhysicsConstraintNode,
                )

                self.register(
                    module.module_id,
                    lambda config: LegacyPhysicsConstraintNode(
                        self.cfg,
                        str(config.get("constraint_name") or ""),
                        str(config.get("prediction_domain") or "standardized"),
                    ),
                )
                continue
            if module.module_type not in {"data_driven", "conceptual"}:
                continue
            asset_root = self.modules.get_module_asset_path(module.module_id)
            if asset_root is None:
                continue
            branch_path = asset_root / "branch.py"
            if not branch_path.is_file():
                continue
            if module.module_type == "data_driven":
                branch_class: Type[nn.Module] = _load_asset_symbol(
                    branch_path, "DataDrivenBranch"
                )
                self.register(
                    module.module_id,
                    self._data_factory(branch_class),
                )
            else:
                branch_class = _load_asset_symbol(branch_path, "ConceptualBranch")
                self.register(
                    module.module_id,
                    self._conceptual_factory(branch_class),
                )

    def _data_factory(self, branch_class: Type[nn.Module]):
        def factory(config: dict[str, Any]) -> nn.Module:
            return branch_class(
                input_size=self._embedded_input_size
                + int(config.get("input_size_extra", 0)),
                hidden_size=int(getattr(self.cfg, "hidden_size")),
                initial_forget_bias=getattr(self.cfg, "initial_forget_bias", None),
            )

        return factory

    @staticmethod
    def _conceptual_factory(branch_class: Type[nn.Module]):
        def factory(config: dict[str, Any]) -> nn.Module:
            return branch_class()

        return factory
