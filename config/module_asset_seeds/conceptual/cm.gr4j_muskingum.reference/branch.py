"""GR4J production-store runoff followed by Muskingum routing."""

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from hydroautoscientist.experimentation.feature_aliases import (
    resolve_feature,
    resolve_pet,
)
from hydroautoscientist.experimentation.mechanism_processes import (
    gr4j_production_step,
    muskingum_routing_sequence,
)


class GR4JMuskingumCompositeBranch(nn.Module):
    """Explicit production-to-routing chain in physical daily units."""

    parameter_ranges = {
        "production_capacity_mm": (1.0, 2000.0),
        "travel_time_days": (0.1, 60.0),
        "weighting": (0.0, 0.5),
    }

    def __init__(self) -> None:
        super().__init__()
        self.production_capacity_raw = nn.Parameter(torch.tensor(300.0))
        self.log_k = nn.Parameter(torch.tensor(0.8))
        self.x_raw = nn.Parameter(torch.tensor(-1.0))

    def forward(
        self,
        data: dict[str, torch.Tensor | dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor | None]:
        dynamic = data["x_d"]
        precipitation = resolve_feature(dynamic, "prcp(mm/day)").squeeze(-1)
        pet = resolve_pet(
            dynamic,
            reference=precipitation.unsqueeze(-1),
        ).squeeze(-1)
        capacity = torch.clamp(
            F.softplus(self.production_capacity_raw) + 1.0,
            max=2000.0,
        )
        batch_size, sequence_length = precipitation.shape
        production_store = precipitation.new_full((batch_size,), 0.5) * capacity
        store_steps = []
        generated_steps = []
        evaporation_steps = []
        percolation_steps = []
        for step in range(sequence_length):
            (
                production_store,
                generated_runoff,
                actual_evaporation,
                percolation,
            ) = gr4j_production_step(
                production_store,
                precipitation[:, step],
                pet[:, step],
                capacity,
            )
            store_steps.append(production_store)
            generated_steps.append(generated_runoff)
            evaporation_steps.append(actual_evaporation)
            percolation_steps.append(percolation)

        generated = torch.stack(generated_steps, dim=1)
        travel_time = F.softplus(self.log_k) + 0.1
        weighting = torch.sigmoid(self.x_raw) * 0.5
        static_data = data.get("x_s") if isinstance(data.get("x_s"), dict) else {}
        slope = _static_feature(
            static_data,
            "slope_mean",
            generated,
            default=0.05,
        )
        slope_factor = torch.clamp(
            torch.sqrt(0.05 / (torch.clamp(slope, min=1e-4) + 1e-4)),
            min=0.2,
            max=5.0,
        ).squeeze(-1)
        travel_time = torch.clamp(
            travel_time * slope_factor,
            min=0.1,
            max=60.0,
        )
        routed, routing_storage = muskingum_routing_sequence(
            generated,
            travel_time,
            weighting,
        )

        production_state = torch.stack(store_steps, dim=1).unsqueeze(-1)
        actual_evaporation = torch.stack(evaporation_steps, dim=1).unsqueeze(-1)
        percolation = torch.stack(percolation_steps, dim=1).unsqueeze(-1)
        generated_runoff = generated.unsqueeze(-1)
        routed_flow = routed.unsqueeze(-1)
        routing_storage = routing_storage.unsqueeze(-1)
        return {
            "conceptual_state": torch.cat(
                [
                    production_state,
                    actual_evaporation,
                    percolation,
                    generated_runoff,
                    routed_flow,
                    routing_storage,
                ],
                dim=-1,
            ),
            "base_flow": None,
            "conceptual_prediction": routed_flow,
            "generated_runoff": generated_runoff,
            "routing_flow": routed_flow,
            "routing_storage": routing_storage,
            "production_store": production_state,
            "actual_evapotranspiration": actual_evaporation,
            "percolation": percolation,
        }


def _static_feature(
    static_data: Dict[str, Any],
    name: str,
    reference: torch.Tensor,
    *,
    default: float,
) -> torch.Tensor:
    value = static_data.get(name)
    if value is None:
        return reference.new_full((reference.shape[0], 1), default)
    if value.dim() == 1:
        value = value.unsqueeze(-1)
    return value.to(device=reference.device, dtype=reference.dtype)


ConceptualBranch = GR4JMuskingumCompositeBranch
