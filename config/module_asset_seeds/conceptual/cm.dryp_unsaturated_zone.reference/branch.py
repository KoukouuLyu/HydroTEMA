"""DRYP-derived daily unsaturated-zone water balance."""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from hydroautoscientist.experimentation.feature_aliases import resolve_feature, resolve_pet
from hydroautoscientist.experimentation.mechanism_processes import (
    dryp_unsaturated_zone_step,
)


class DRYPUnsaturatedZoneBranch(nn.Module):
    """Daily bucket derivation of DRYP Eq. (21), not full DRYP."""

    parameter_ranges = {
        "field_capacity_mm": (20.0, 700.0),
        "total_capacity_mm": (30.0, 1000.0),
        "evapotranspiration_shape": (0.5, 3.0),
    }

    def __init__(self) -> None:
        super().__init__()
        self.field_capacity_raw = nn.Parameter(torch.tensor(-1.2))
        self.total_capacity_raw = nn.Parameter(torch.tensor(-1.2))
        self.et_shape_raw = nn.Parameter(torch.tensor(0.0))

    def forward(self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        dynamic = data["x_d"]
        precipitation = torch.relu(resolve_feature(dynamic, "prcp(mm/day)"))
        try:
            infiltration = torch.relu(resolve_feature(dynamic, "infiltration(mm/day)"))
        except KeyError:
            fallbacks = data.get("mechanism_fallbacks")
            if not isinstance(fallbacks, dict) or not fallbacks.get("dryp_precipitation_as_infiltration"):
                raise KeyError(
                    "DRYP unsaturated-zone component requires infiltration(mm/day); "
                    "precipitation fallback must be explicit"
                )
            infiltration = precipitation
        transmission_loss = torch.relu(
            resolve_feature(dynamic, "transmission_loss(mm/day)", reference=infiltration)
        )
        pet = torch.relu(resolve_pet(dynamic, reference=precipitation))

        batch_size, seq_len, _ = infiltration.shape
        field_capacity = 20.0 + torch.sigmoid(self.field_capacity_raw) * 680.0
        total_capacity = torch.maximum(
            30.0 + torch.sigmoid(self.total_capacity_raw) * 970.0,
            field_capacity + 1.0,
        )
        et_shape = 0.5 + torch.sigmoid(self.et_shape_raw) * 2.5
        storage = infiltration.new_full((batch_size, 1), 0.5) * field_capacity

        storage_steps = []
        aet_steps = []
        recharge_steps = []
        excess_steps = []
        for step in range(seq_len):
            water_input = infiltration[:, step] + transmission_loss[:, step]
            storage, actual_et, recharge, soil_excess = (
                dryp_unsaturated_zone_step(
                    storage,
                    water_input,
                    pet[:, step],
                    field_capacity,
                    total_capacity,
                    et_shape,
                )
            )
            storage_steps.append(storage)
            aet_steps.append(actual_et)
            recharge_steps.append(recharge)
            excess_steps.append(soil_excess)

        storage_state = torch.stack(storage_steps, dim=1)
        actual_et = torch.stack(aet_steps, dim=1)
        diffuse_recharge = torch.stack(recharge_steps, dim=1)
        soil_excess_runoff = torch.stack(excess_steps, dim=1)
        return {
            "conceptual_state": torch.cat(
                [storage_state, actual_et, diffuse_recharge, soil_excess_runoff], dim=-1
            ),
            "base_flow": None,
            "conceptual_prediction": soil_excess_runoff,
            "soil_storage": storage_state,
            "actual_evapotranspiration": actual_et,
            "diffuse_recharge": diffuse_recharge,
            "soil_excess_runoff": soil_excess_runoff,
        }


ConceptualBranch = DRYPUnsaturatedZoneBranch
