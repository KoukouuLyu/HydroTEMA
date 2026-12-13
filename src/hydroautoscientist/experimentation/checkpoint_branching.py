"""Fail-closed checkpoint branching for controlled counterfactual interventions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import torch
from torch import nn


CONTROL_ARM = "control_parent"
HYBRID_ARMS = {"hbv_embedding", "gr4j_embedding"}
SUPPORTED_ARMS = {
    CONTROL_ARM,
    *HYBRID_ARMS,
    "baseflow_constraint",
    "water_balance_constraint",
    "momentum_constraint",
}


@dataclass(frozen=True)
class BranchInitializationReport:
    """Auditable result of transplanting a parent model into one branch."""

    arm: str
    parent_parameter_elements: int
    mapped_parent_parameter_elements: int
    mapping_coverage: float
    parent_to_child_keys: dict[str, str]
    partially_initialized_child_keys: list[str]
    neutralized_child_slices: list[str]
    seeded_child_slices: list[str]
    new_child_keys: list[str]
    conceptual_head_initial_scale: float
    parent_state_sha256: str
    initialized_state_sha256: str
    mapping_sha256: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def state_dict_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """Hash tensor names, shapes, dtypes, and values deterministically."""
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"State entry {key!r} is not a tensor")
        value = tensor.detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode("ascii"))
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _mapped_child_key(parent_key: str, arm: str) -> str:
    if arm == CONTROL_ARM:
        return parent_key
    if parent_key.startswith("embedding_net."):
        return parent_key
    if parent_key.startswith("lstm."):
        return f"data_branch.{parent_key}"
    if parent_key in {"head.net.0.weight", "head.net.0.bias"}:
        return parent_key
    raise KeyError(f"No frozen {arm} mapping for parent parameter {parent_key!r}")


def _validate_new_child_keys(arm: str, keys: set[str]) -> None:
    if arm == CONTROL_ARM:
        if keys:
            raise ValueError(f"Control branch has unexpected new parameters: {sorted(keys)}")
        return
    if arm == "baseflow_constraint":
        if keys != {"log_recession_k"}:
            raise ValueError(
                "Baseflow branch new parameters must be exactly ['log_recession_k']; "
                f"observed={sorted(keys)}"
            )
        return
    if arm == "momentum_constraint":
        if keys != {"log_c0"}:
            raise ValueError(
                "Momentum branch new parameters must be exactly ['log_c0']; "
                f"observed={sorted(keys)}"
            )
        return
    if arm == "water_balance_constraint":
        if keys:
            raise ValueError(
                "Water-balance branch introduces no new model parameters; "
                f"observed={sorted(keys)}"
            )
        return
    allowed_prefixes = ("conceptual_branch.", "conceptual_proj.")
    unexpected = sorted(key for key in keys if not key.startswith(allowed_prefixes))
    prefix_presence = {
        prefix: any(key.startswith(prefix) for key in keys) for prefix in allowed_prefixes
    }
    if unexpected or not all(prefix_presence.values()):
        raise ValueError(
            f"{arm} new parameter contract mismatch: unexpected={unexpected}, "
            f"prefix_presence={prefix_presence}"
        )


def initialize_counterfactual_branch(
    *,
    parent_state: Mapping[str, torch.Tensor],
    child_state: Mapping[str, torch.Tensor],
    arm: str,
    conceptual_head_scale: float = 0.0,
) -> tuple[dict[str, torch.Tensor], BranchInitializationReport]:
    """Copy every parent parameter into a frozen branch.

    By default the mechanism is neutralized (conceptual head half is zeroed) so
    the branch predicts identically to the parent at initialization. When
    ``conceptual_head_scale > 0``, the conceptual half is instead seeded to a
    small multiple of the neural half's mean absolute value, giving the
    mechanism a deterministic non-zero learning start.

    The input mappings are never mutated. Any missing key, shape mismatch, unmapped
    parent parameter, or unexpected child parameter raises instead of falling back to
    fresh training.
    """
    normalized_arm = str(arm).strip().lower()
    if normalized_arm not in SUPPORTED_ARMS:
        raise ValueError(
            f"Unsupported counterfactual arm {arm!r}; expected one of {sorted(SUPPORTED_ARMS)}"
        )
    if not parent_state or not child_state:
        raise ValueError("Parent and child state dictionaries must both be non-empty")
    if conceptual_head_scale < 0:
        raise ValueError("conceptual_head_scale must be non-negative")

    initialized = {key: value.detach().clone() for key, value in child_state.items()}
    parent_to_child: dict[str, str] = {}
    partial_keys: list[str] = []
    neutralized_slices: list[str] = []
    seeded_slices: list[str] = []
    mapped_elements = 0

    for parent_key, parent_value in parent_state.items():
        if not isinstance(parent_value, torch.Tensor):
            raise TypeError(f"Parent state entry {parent_key!r} is not a tensor")
        child_key = _mapped_child_key(parent_key, normalized_arm)
        if child_key not in initialized:
            raise KeyError(
                f"Mapped child parameter {child_key!r} is missing for parent {parent_key!r}"
            )
        child_value = initialized[child_key]
        if normalized_arm in HYBRID_ARMS and parent_key == "head.net.0.weight":
            if child_value.ndim != 2 or parent_value.ndim != 2:
                raise ValueError("Hybrid head tensors must both be matrices")
            if child_value.shape[0] != parent_value.shape[0]:
                raise ValueError(
                    f"Hybrid head output mismatch: parent={tuple(parent_value.shape)}, "
                    f"child={tuple(child_value.shape)}"
                )
            parent_width = parent_value.shape[1]
            if child_value.shape[1] != parent_width * 2:
                raise ValueError(
                    "Hybrid child head must concatenate equal neural and conceptual widths: "
                    f"parent={tuple(parent_value.shape)}, child={tuple(child_value.shape)}"
                )
            transplanted = torch.zeros_like(child_value)
            transplanted[:, :parent_width].copy_(parent_value)
            if conceptual_head_scale > 0:
                neural_absmean = float(parent_value.abs().mean().item())
                transplanted[:, parent_width:].fill_(
                    neural_absmean * conceptual_head_scale
                )
                seeded_slices.append(
                    f"{child_key}[:,{parent_width}:{parent_width * 2}]"
                )
            else:
                neutralized_slices.append(
                    f"{child_key}[:,{parent_width}:{parent_width * 2}]"
                )
            initialized[child_key] = transplanted
            partial_keys.append(child_key)
        else:
            if child_value.shape != parent_value.shape:
                raise ValueError(
                    f"Shape mismatch {parent_key!r}->{child_key!r}: "
                    f"parent={tuple(parent_value.shape)}, child={tuple(child_value.shape)}"
                )
            initialized[child_key] = parent_value.detach().clone()
        parent_to_child[parent_key] = child_key
        mapped_elements += int(parent_value.numel())

    parent_elements = sum(int(value.numel()) for value in parent_state.values())
    coverage = mapped_elements / parent_elements if parent_elements else 0.0
    if coverage != 1.0 or len(parent_to_child) != len(parent_state):
        raise RuntimeError(
            f"Incomplete parent mapping: coverage={coverage}, "
            f"keys={len(parent_to_child)}/{len(parent_state)}"
        )
    mapped_child_keys = set(parent_to_child.values())
    new_child_keys = set(initialized) - mapped_child_keys
    _validate_new_child_keys(normalized_arm, new_child_keys)

    mapping_payload = {
        "arm": normalized_arm,
        "parent_to_child_keys": parent_to_child,
        "partially_initialized_child_keys": sorted(partial_keys),
        "neutralized_child_slices": sorted(neutralized_slices),
        "seeded_child_slices": sorted(seeded_slices),
        "new_child_keys": sorted(new_child_keys),
        "conceptual_head_initial_scale": conceptual_head_scale,
    }
    mapping_sha = hashlib.sha256(
        json.dumps(mapping_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    report = BranchInitializationReport(
        arm=normalized_arm,
        parent_parameter_elements=parent_elements,
        mapped_parent_parameter_elements=mapped_elements,
        mapping_coverage=coverage,
        parent_to_child_keys=parent_to_child,
        partially_initialized_child_keys=sorted(partial_keys),
        neutralized_child_slices=sorted(neutralized_slices),
        seeded_child_slices=sorted(seeded_slices),
        new_child_keys=sorted(new_child_keys),
        conceptual_head_initial_scale=conceptual_head_scale,
        parent_state_sha256=state_dict_sha256(parent_state),
        initialized_state_sha256=state_dict_sha256(initialized),
        mapping_sha256=mapping_sha,
    )
    return initialized, report


def validate_initial_prediction_equivalence(
    *,
    parent_model: nn.Module,
    child_model: nn.Module,
    batch: Any,
    tolerance: float = 1e-6,
) -> float:
    """Require parent and newly initialized child to predict identically in eval mode."""
    if tolerance < 0:
        raise ValueError("Prediction equivalence tolerance must be non-negative")
    parent_was_training = parent_model.training
    child_was_training = child_model.training
    parent_model.eval()
    child_model.eval()
    try:
        with torch.no_grad():
            parent_output = parent_model(batch)
            child_output = child_model(batch)
        parent_prediction = parent_output["y_hat"]
        child_prediction = child_output["y_hat"]
        if parent_prediction.shape != child_prediction.shape:
            raise ValueError(
                f"Prediction shape mismatch: parent={tuple(parent_prediction.shape)}, "
                f"child={tuple(child_prediction.shape)}"
            )
        if not torch.isfinite(parent_prediction).all() or not torch.isfinite(child_prediction).all():
            raise ValueError("Prediction equivalence check received non-finite outputs")
        max_abs_difference = float(
            torch.max(torch.abs(parent_prediction - child_prediction)).item()
        )
        if max_abs_difference > tolerance:
            raise ValueError(
                f"Neutral branch prediction mismatch: max_abs_difference={max_abs_difference:.9g} "
                f"> tolerance={tolerance:.9g}"
            )
        return max_abs_difference
    finally:
        parent_model.train(parent_was_training)
        child_model.train(child_was_training)
