"""DRYP-derived lumped infiltration, unsaturated-zone, and channel chain."""

from typing import Dict

import torch
import torch.nn as nn

from hydroautoscientist.experimentation.feature_aliases import (
    resolve_feature,
    resolve_pet,
)
from hydroautoscientist.experimentation.mechanism_processes import (
    dryp_ephemeral_channel_step,
    dryp_infiltration_partition_step,
    dryp_unsaturated_zone_step,
)


class DRYPLumpedCompositeBranch(nn.Module):
    """Mass-conserving daily DRYP-derived process composite.

    The infiltration equation reads the same soil store that the
    unsaturated-zone balance updates. This prevents infiltrated water from
    being counted in two independent stores. Channel transmission loss is
    reported as recharge but is not fed back into the soil store in v1.
    """

    parameter_ranges = {
        "saturated_conductivity_ratio": (0.05, 20.0),
        "reference_kdt_per_day": (0.05, 5.0),
        "field_capacity_mm": (20.0, 700.0),
        "total_capacity_mm": (30.0, 1000.0),
        "evapotranspiration_shape": (0.5, 3.0),
        "residence_time_days": (0.1, 60.0),
        "transmission_loss_fraction": (0.0, 0.95),
        "cumulative_loss_capacity_mm": (0.0, 500.0),
        "focused_recharge_fraction": (0.0, 1.0),
    }

    def __init__(self) -> None:
        super().__init__()
        self.ksat_ratio_raw = nn.Parameter(torch.tensor(0.0))
        self.kdt_reference_raw = nn.Parameter(torch.tensor(0.0))
        self.field_capacity_raw = nn.Parameter(torch.tensor(-1.2))
        self.total_capacity_raw = nn.Parameter(torch.tensor(-1.2))
        self.et_shape_raw = nn.Parameter(torch.tensor(0.0))
        self.residence_time_raw = nn.Parameter(torch.tensor(-3.8))
        self.loss_conductance_raw = nn.Parameter(torch.tensor(-1.0))
        self.loss_capacity_raw = nn.Parameter(torch.tensor(-2.4))
        self.focused_recharge_fraction_raw = nn.Parameter(torch.tensor(-0.5))

    def forward(
        self,
        data: dict[str, torch.Tensor | dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor | None]:
        dynamic = data["x_d"]
        precipitation = torch.relu(
            resolve_feature(dynamic, "prcp(mm/day)").squeeze(-1)
        )
        pet = torch.relu(
            resolve_pet(
                dynamic,
                reference=precipitation.unsqueeze(-1),
            ).squeeze(-1)
        )
        batch_size, sequence_length = precipitation.shape

        field_capacity = 20.0 + torch.sigmoid(self.field_capacity_raw) * 680.0
        total_capacity = torch.maximum(
            30.0 + torch.sigmoid(self.total_capacity_raw) * 970.0,
            field_capacity + 1.0,
        )
        et_shape = 0.5 + torch.sigmoid(self.et_shape_raw) * 2.5
        ksat_ratio = 0.05 + torch.sigmoid(self.ksat_ratio_raw) * 19.95
        kdt_reference = 0.05 + torch.sigmoid(self.kdt_reference_raw) * 4.95
        infiltration_rate = kdt_reference * ksat_ratio
        residence_time = 0.1 + torch.sigmoid(self.residence_time_raw) * 59.9
        routing_fraction = 1.0 - torch.exp(-1.0 / residence_time)
        loss_fraction = torch.sigmoid(self.loss_conductance_raw) * 0.95
        loss_capacity = torch.sigmoid(self.loss_capacity_raw) * 500.0
        focused_fraction = torch.sigmoid(
            self.focused_recharge_fraction_raw
        )

        soil_storage = precipitation.new_full((batch_size,), 0.5) * field_capacity
        channel_storage = precipitation.new_zeros(batch_size)
        remaining_loss_capacity = precipitation.new_full((batch_size,), 1.0) * loss_capacity
        records = {
            name: []
            for name in (
                "soil_storage",
                "infiltration_capacity",
                "infiltration",
                "infiltration_excess_runoff",
                "actual_evapotranspiration",
                "diffuse_recharge",
                "soil_excess_runoff",
                "generated_runoff",
                "channel_storage",
                "transmission_loss",
                "focused_recharge_candidate",
                "routed_discharge",
            )
        }
        for step in range(sequence_length):
            infiltration, infiltration_excess, infiltration_capacity = (
                dryp_infiltration_partition_step(
                    soil_storage,
                    precipitation[:, step],
                    total_capacity,
                    infiltration_rate,
                )
            )
            (
                soil_storage,
                actual_et,
                diffuse_recharge,
                soil_excess,
            ) = dryp_unsaturated_zone_step(
                soil_storage,
                infiltration,
                pet[:, step],
                field_capacity,
                total_capacity,
                et_shape,
            )
            generated_runoff = infiltration_excess + soil_excess
            (
                channel_storage,
                routed_discharge,
                transmission_loss,
                focused_recharge,
                remaining_loss_capacity,
            ) = dryp_ephemeral_channel_step(
                channel_storage,
                generated_runoff,
                remaining_loss_capacity,
                routing_fraction,
                loss_fraction,
                focused_fraction,
            )
            values = {
                "soil_storage": soil_storage,
                "infiltration_capacity": infiltration_capacity,
                "infiltration": infiltration,
                "infiltration_excess_runoff": infiltration_excess,
                "actual_evapotranspiration": actual_et,
                "diffuse_recharge": diffuse_recharge,
                "soil_excess_runoff": soil_excess,
                "generated_runoff": generated_runoff,
                "channel_storage": channel_storage,
                "transmission_loss": transmission_loss,
                "focused_recharge_candidate": focused_recharge,
                "routed_discharge": routed_discharge,
            }
            for name, value in values.items():
                records[name].append(value)

        outputs = {
            name: torch.stack(values, dim=1).unsqueeze(-1)
            for name, values in records.items()
        }
        conceptual_state = torch.cat(
            [
                outputs["soil_storage"],
                outputs["infiltration_capacity"],
                outputs["infiltration"],
                outputs["infiltration_excess_runoff"],
                outputs["actual_evapotranspiration"],
                outputs["diffuse_recharge"],
                outputs["soil_excess_runoff"],
                outputs["channel_storage"],
                outputs["transmission_loss"],
                outputs["focused_recharge_candidate"],
            ],
            dim=-1,
        )
        return {
            "conceptual_state": conceptual_state,
            "base_flow": None,
            "conceptual_prediction": outputs["routed_discharge"],
            **outputs,
        }


ConceptualBranch = DRYPLumpedCompositeBranch
