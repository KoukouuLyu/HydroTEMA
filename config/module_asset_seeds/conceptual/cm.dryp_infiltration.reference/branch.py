"""DRYP-derived multi-scale Schaake infiltration/runoff partition."""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from hydroautoscientist.experimentation.feature_aliases import resolve_feature
from hydroautoscientist.experimentation.mechanism_processes import (
    dryp_infiltration_partition_step,
)


class DRYPInfiltrationRunoffBranch(nn.Module):
    """Lumped daily derivation of DRYP Eqs. (9)-(11), not full DRYP."""

    parameter_ranges = {
        "soil_capacity_mm": (10.0, 1000.0),
        "saturated_conductivity_ratio": (0.05, 20.0),
        "reference_kdt_per_day": (0.05, 5.0),
    }

    def __init__(self) -> None:
        super().__init__()
        self.soil_capacity_raw = nn.Parameter(torch.tensor(-1.2))
        self.ksat_ratio_raw = nn.Parameter(torch.tensor(0.0))
        self.kdt_reference_raw = nn.Parameter(torch.tensor(0.0))

    def forward(self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        precipitation = torch.relu(resolve_feature(data["x_d"], "prcp(mm/day)").squeeze(-1))
        batch_size, seq_len = precipitation.shape
        soil_capacity = 10.0 + torch.sigmoid(self.soil_capacity_raw) * 990.0
        ksat_ratio = 0.05 + torch.sigmoid(self.ksat_ratio_raw) * 19.95
        kdt_reference = 0.05 + torch.sigmoid(self.kdt_reference_raw) * 4.95
        kdt = kdt_reference * ksat_ratio

        storage = precipitation.new_full((batch_size,), 0.25) * soil_capacity
        infiltration_steps = []
        runoff_steps = []
        storage_steps = []
        capacity_steps = []
        for step in range(seq_len):
            infiltration, runoff, cumulative_capacity = (
                dryp_infiltration_partition_step(
                    storage,
                    precipitation[:, step],
                    soil_capacity,
                    kdt,
                )
            )
            storage = torch.minimum(
                torch.clamp(storage + infiltration, min=0.0), soil_capacity
            )
            infiltration_steps.append(infiltration)
            runoff_steps.append(runoff)
            storage_steps.append(storage)
            capacity_steps.append(cumulative_capacity)

        infiltration = torch.stack(infiltration_steps, dim=1).unsqueeze(-1)
        runoff = torch.stack(runoff_steps, dim=1).unsqueeze(-1)
        storage_state = torch.stack(storage_steps, dim=1).unsqueeze(-1)
        infiltration_capacity = torch.stack(capacity_steps, dim=1).unsqueeze(-1)
        return {
            "conceptual_state": torch.cat(
                [storage_state, infiltration_capacity, infiltration, runoff], dim=-1
            ),
            "base_flow": None,
            "conceptual_prediction": runoff,
            "infiltration": infiltration,
            "infiltration_excess_runoff": runoff,
        }


ConceptualBranch = DRYPInfiltrationRunoffBranch
