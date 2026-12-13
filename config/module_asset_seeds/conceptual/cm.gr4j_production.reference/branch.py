from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from hydroautoscientist.experimentation.feature_aliases import resolve_feature, resolve_pet
from hydroautoscientist.experimentation.mechanism_processes import gr4j_production_step


class GR4JProductionProcessBranch(nn.Module):
    """GR4J production-store component without unit-hydrograph routing."""

    def __init__(self) -> None:
        super().__init__()
        self.production_capacity_raw = nn.Parameter(torch.tensor(300.0))

    def forward(
        self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]
    ) -> Dict[str, torch.Tensor | None]:
        dynamic = data["x_d"]
        precipitation = resolve_feature(dynamic, "prcp(mm/day)").squeeze(-1)
        pet = resolve_pet(dynamic, reference=precipitation.unsqueeze(-1)).squeeze(-1)
        capacity = torch.clamp(
            F.softplus(self.production_capacity_raw) + 1.0, max=2000.0
        )
        batch_size, sequence_length = precipitation.shape
        store = precipitation.new_full((batch_size,), 0.5) * capacity
        store_series = precipitation.new_zeros((batch_size, sequence_length, 1))
        routed_input_series = torch.zeros_like(store_series)
        evaporation_series = torch.zeros_like(store_series)
        percolation_series = torch.zeros_like(store_series)
        for step in range(sequence_length):
            store, routed_input, evaporation, percolation = gr4j_production_step(
                store,
                precipitation[:, step],
                pet[:, step],
                capacity,
            )
            store_series[:, step, 0] = store
            routed_input_series[:, step, 0] = routed_input
            evaporation_series[:, step, 0] = evaporation
            percolation_series[:, step, 0] = percolation
        return {
            "conceptual_state": torch.cat(
                [
                    store_series,
                    evaporation_series,
                    percolation_series,
                    routed_input_series,
                ],
                dim=-1,
            ),
            "base_flow": None,
            "conceptual_prediction": routed_input_series,
            "generated_runoff": routed_input_series,
            "actual_evapotranspiration": evaporation_series,
            "percolation": percolation_series,
        }


ConceptualBranch = GR4JProductionProcessBranch
