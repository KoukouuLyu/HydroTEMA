"""Fixed, registered PyTorch operators used by HydroGraph execution plans."""

from __future__ import annotations

from typing import Any, Dict, Mapping

import torch
import torch.nn as nn


class TensorConcat(nn.Module):
    """Concatenate explicitly ordered tensors along the feature dimension."""

    def __init__(self, input_order: list[str] | tuple[str, ...], dim: int = -1):
        super().__init__()
        if not input_order:
            raise ValueError("TensorConcat requires at least one input")
        self.input_order = tuple(str(name) for name in input_order)
        self.dim = int(dim)

    def forward(self, **inputs: torch.Tensor) -> torch.Tensor:
        missing = [name for name in self.input_order if name not in inputs]
        if missing:
            raise KeyError(f"TensorConcat missing inputs: {missing}")
        tensors = [inputs[name] for name in self.input_order]
        if not all(torch.is_tensor(tensor) for tensor in tensors):
            raise TypeError("TensorConcat inputs must be torch.Tensor instances")
        return torch.cat(tensors, dim=self.dim)


class TensorTranspose(nn.Module):
    """Apply a declared two-dimension transpose."""

    def __init__(self, dim0: int, dim1: int):
        super().__init__()
        self.dim0 = int(dim0)
        self.dim1 = int(dim1)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.transpose(self.dim0, self.dim1)


class LearnableStateProjection(nn.Module):
    """Project conceptual states into a neural feature space."""

    def __init__(self, in_features: int, out_features: int, activation: str = "tanh"):
        super().__init__()
        self.linear = nn.Linear(int(in_features), int(out_features))
        activation = str(activation).strip().lower()
        if activation not in {"tanh", "identity"}:
            raise ValueError(f"Unsupported state projection activation {activation!r}")
        self.activation = activation

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        projected = self.linear(state)
        return torch.tanh(projected) if self.activation == "tanh" else projected


class LearnableConvexFusion(nn.Module):
    """Match the legacy global sigmoid-weighted prediction fusion."""

    def __init__(self, initial_raw_weight: float = 0.5):
        super().__init__()
        self.raw_weight = nn.Parameter(torch.tensor(float(initial_raw_weight)))

    def forward(
        self,
        fusion_prediction: torch.Tensor,
        conceptual_prediction: torch.Tensor,
    ) -> torch.Tensor:
        weight = torch.sigmoid(self.raw_weight)
        return weight * fusion_prediction + (1.0 - weight) * conceptual_prediction


class RegisteredResidualMerge(nn.Module):
    """Merge a physical prediction with either legacy or bounded residuals."""

    MODES = {"legacy_unbounded_addition", "bounded_addition"}

    def __init__(self, merge_mode: str, bound_scale: float = 1.0):
        super().__init__()
        mode = str(merge_mode).strip()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported residual merge mode {mode!r}")
        if float(bound_scale) <= 0.0:
            raise ValueError("bound_scale must be positive")
        self.merge_mode = mode
        self.bound_scale = float(bound_scale)

    def forward(
        self,
        physical_prediction: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        if self.merge_mode == "bounded_addition":
            residual = torch.tanh(residual) * self.bound_scale
        return physical_prediction + residual


class ConceptualParameterHead(nn.Module):
    """Produce logits only; conceptual modules retain parameter decoding ownership."""

    def __init__(self, hidden_size: int, parameter_count: int):
        super().__init__()
        if int(parameter_count) <= 0:
            raise ValueError("parameter_count must be positive")
        self.linear = nn.Linear(int(hidden_size), int(parameter_count))

    def forward(self, sequence_features: torch.Tensor) -> torch.Tensor:
        return self.linear(sequence_features)


class MultiConstraintAggregator(nn.Module):
    """Expose a legacy-compatible total and stable per-constraint penalty keys."""

    def __init__(self, constraint_ids: list[str] | tuple[str, ...]):
        super().__init__()
        normalized = tuple(str(item).strip() for item in constraint_ids if str(item).strip())
        if not normalized or len(normalized) != len(set(normalized)):
            raise ValueError("constraint_ids must be non-empty and unique")
        self.constraint_ids = normalized

    def forward(self, **penalties: torch.Tensor) -> Dict[str, torch.Tensor]:
        missing = [constraint_id for constraint_id in self.constraint_ids if constraint_id not in penalties]
        if missing:
            raise KeyError(f"Missing constraint penalties: {missing}")
        selected = [penalties[constraint_id] for constraint_id in self.constraint_ids]
        if not all(torch.is_tensor(penalty) for penalty in selected):
            raise TypeError("Constraint penalties must be torch.Tensor instances")
        # Formula modules are allowed to expose richer residual layouts, but
        # the aggregate diagnostic must not accidentally broadcast e.g.
        # ``[batch, 1] + [batch, 1, 1]`` into ``[batch, batch, 1]``.  Preserve
        # every raw per-term output and reduce only the compatibility total to
        # one scalar per batch item.
        reduced = [self._batch_scalar(penalty) for penalty in selected]
        total = reduced[0]
        for penalty in reduced[1:]:
            total = total + penalty
        outputs: Dict[str, torch.Tensor] = {"physics_penalty": total}
        outputs.update(
            {
                f"physics_penalty__{constraint_id}": penalties[constraint_id]
                for constraint_id in self.constraint_ids
            }
        )
        return outputs

    @staticmethod
    def _batch_scalar(penalty: torch.Tensor) -> torch.Tensor:
        if penalty.ndim == 0:
            return penalty.reshape(1, 1)
        if penalty.ndim == 1:
            return penalty.unsqueeze(-1)
        if penalty.ndim == 2:
            return penalty.mean(dim=1, keepdim=True)
        reduce_dims = tuple(range(1, penalty.ndim))
        return penalty.mean(dim=reduce_dims, keepdim=False).unsqueeze(-1)


class NHDataFeatureInjector(nn.Module):
    """Return a copied NH batch mapping with one registered generated flux."""

    def __init__(
        self,
        feature_name: str,
        override_feature_names: list[str] | tuple[str, ...] = (),
    ):
        super().__init__()
        self.feature_name = str(feature_name).strip()
        if not self.feature_name:
            raise ValueError("feature_name must be non-empty")
        self.override_feature_names = tuple(
            dict.fromkeys(
                [
                    self.feature_name,
                    *(
                        str(item).strip()
                        for item in override_feature_names
                        if str(item).strip()
                    ),
                ]
            )
        )

    def forward(self, data: Mapping[str, Any], feature: torch.Tensor) -> dict[str, Any]:
        if not isinstance(data, Mapping):
            raise TypeError("NHDataFeatureInjector data input must be a mapping")
        dynamic = data.get("x_d")
        if not isinstance(dynamic, Mapping):
            raise TypeError("NHDataFeatureInjector requires mapping data['x_d']")
        if not torch.is_tensor(feature):
            raise TypeError("NHDataFeatureInjector feature input must be a tensor")
        copied = dict(data)
        copied_dynamic = dict(dynamic)
        # Physical mechanism branches may prefer either an upstream-inflow
        # alias or NH's ``_copy1`` duplicate. Override every explicitly
        # registered spelling so a synthetic/legacy batch cannot shadow the
        # upstream graph edge.
        for name in self.override_feature_names:
            copied_dynamic[name] = feature
            copied_dynamic[f"{name}_copy1"] = feature
        copied["x_d"] = copied_dynamic
        return {"data_with_feature": copied}


def build_registered_operator(module_id: str, config: dict) -> nn.Module:
    """Construct a fixed operator from a registry identifier."""

    if module_id in {"op.conservative_flux_partition", "op.physical_flux_merge"}:
        from hydroautoscientist.experimentation.mechanism_graph.flux_partition import (
            ConservativeFluxPartition, PhysicalFluxMerge,
        )
        return (ConservativeFluxPartition(mode=config["mode"],
                    initial_fraction=config.get("initial_fraction", 0.9))
                if module_id == "op.conservative_flux_partition" else PhysicalFluxMerge(
                    output_domain=config.get("output_domain", "physical"),
                    target_variables=config.get("target_variables")))

    factories = {
        "op.tensor_concat": lambda: TensorConcat(
            input_order=config["input_order"], dim=config.get("dim", -1)
        ),
        "op.tensor_transpose": lambda: TensorTranspose(
            dim0=config["dim0"], dim1=config["dim1"]
        ),
        "op.state_projection": lambda: LearnableStateProjection(
            in_features=config["in_features"],
            out_features=config["out_features"],
            activation=config.get("activation", "tanh"),
        ),
        "op.learnable_convex_fusion": lambda: LearnableConvexFusion(
            initial_raw_weight=config.get("initial_raw_weight", 0.5)
        ),
        "op.residual_merge": lambda: RegisteredResidualMerge(
            merge_mode=config["merge_mode"],
            bound_scale=config.get("bound_scale", 1.0),
        ),
        "op.conceptual_parameter_head": lambda: ConceptualParameterHead(
            hidden_size=config["hidden_size"],
            parameter_count=config["parameter_count"],
        ),
        "op.multi_constraint_aggregator": lambda: MultiConstraintAggregator(
            constraint_ids=config["constraint_ids"]
        ),
        "op.nh_data_feature_injector": lambda: NHDataFeatureInjector(
            feature_name=config["feature_name"],
            override_feature_names=config.get("override_feature_names", ()),
        ),
    }
    try:
        return factories[module_id]()
    except KeyError as exc:
        if module_id not in factories:
            raise KeyError(f"Unknown registered graph operator {module_id!r}") from exc
        raise
