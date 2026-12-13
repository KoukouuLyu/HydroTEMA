from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from hydroautoscientist.experimentation.feature_aliases import resolve_feature
from hydroautoscientist.experimentation.mechanism_processes import (
    muskingum_routing_sequence,
)


class DifferentiableMuskingumCungeConceptualBranch(nn.Module):
    """Differentiable Muskingum-Cunge channel-routing branch.

    The branch routes an explicit upstream-inflow or generated-runoff series
    through a Muskingum reach with learnable storage delay ``K``
    and weighting ``X``:

        S_t = K [X I_t + (1 - X) O_t]
        O_t = C1 I_t + C2 I_{t-1} + C3 O_{t-1}

    with ``C1 + C2 + C3 = 1`` and a daily time step.  This is the classic
    Muskingum flood-routing scheme (McCarthy 1938), with the Cunge-style
    interpretation that ``K`` approximates reach travel time and therefore
    scales with ``1/sqrt(slope)`` (Cunge 1969).  The module targets the
    peak-timing / hydrograph-shape deficit that pure data-driven backbones
    and production-store concepts cover only indirectly.

    SCIENTIFIC_ASSUMPTIONS:
    - Precipitation is not a valid routing inflow. It is accepted only when
      ``data['mechanism_fallbacks']['muskingum_precipitation_inflow']`` is true.
    - ``K`` and ``X`` are learned while keeping their physical ranges
      (K ∈ [0.1, 60] days, X ∈ [0, 0.5]).
    - When a slope static attribute is available it modulates ``K`` as a
      Cunge-style celerity prior; otherwise a default slope is assumed.
    - This routing component has no groundwater store and returns no baseflow.
    """

    def __init__(self) -> None:
        super().__init__()
        # Storage delay K (days); softplus + 0.1 keeps K >= 0.1.
        self.log_k = nn.Parameter(torch.tensor(0.8))
        # Muskingum weighting X in [0, 0.5] via sigmoid.
        self.x_raw = nn.Parameter(torch.tensor(-1.0))
        # The non-canonical precipitation fallback is diagnostic only and is
        # deliberately fixed so it cannot become a dead trainable parameter
        # in the registered generated-runoff process chain.
        self.register_buffer("fallback_runoff_fraction", torch.tensor(0.25))

    def forward(self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        dynamic_data = data["x_d"]
        static_data = data.get("x_s") if isinstance(data.get("x_s"), dict) else {}
        inflow_source = None
        for standard_name in ("upstream_inflow(mm/day)", "generated_runoff(mm/day)"):
            try:
                inflow_source = resolve_feature(dynamic_data, standard_name)
                break
            except KeyError:
                continue
        if inflow_source is None:
            fallbacks = data.get("mechanism_fallbacks")
            allow_precipitation_fallback = (
                isinstance(fallbacks, dict)
                and bool(fallbacks.get("muskingum_precipitation_inflow"))
            )
            if not allow_precipitation_fallback:
                raise KeyError(
                    "Muskingum requires upstream_inflow(mm/day) or generated_runoff(mm/day); "
                    "precipitation fallback must be explicitly enabled"
                )
            precip = resolve_feature(dynamic_data, "prcp(mm/day)")
            inflow_source = torch.relu(precip) * self.fallback_runoff_fraction

        batch_size, seq_len, _ = inflow_source.shape

        k_learned = F.softplus(self.log_k) + 0.1
        x = torch.sigmoid(self.x_raw) * 0.5

        # Cunge-style celerity prior: steeper reaches respond faster.
        slope = _static_feature(static_data, "slope_mean", inflow_source, default=0.05)
        slope_factor = torch.clamp(
            torch.sqrt(0.05 / (torch.clamp(slope, min=1e-4) + 1e-4)),
            min=0.2,
            max=5.0,
        ).squeeze(-1)
        k = torch.clamp(k_learned * slope_factor, min=0.1, max=60.0)

        inflow = torch.relu(inflow_source.squeeze(-1))  # [batch, seq]

        outflow, storage = muskingum_routing_sequence(inflow, k, x)
        inflow_state = inflow.unsqueeze(-1)
        outflow_state = outflow.unsqueeze(-1)
        storage_state = storage.unsqueeze(-1)

        conceptual_state = torch.cat([inflow_state, outflow_state, storage_state], dim=-1)
        return {
            "conceptual_state": conceptual_state,
            "base_flow": None,
            "conceptual_prediction": outflow_state,
        }


def _static_feature(static_data: Dict[str, Any], name: str, reference: torch.Tensor, *, default: float) -> torch.Tensor:
    value = static_data.get(name)
    if value is None:
        return reference.new_full((reference.shape[0], 1), default)
    if value.dim() == 1:
        value = value.unsqueeze(-1)
    return value.to(device=reference.device, dtype=reference.dtype)


ConceptualBranch = DifferentiableMuskingumCungeConceptualBranch
