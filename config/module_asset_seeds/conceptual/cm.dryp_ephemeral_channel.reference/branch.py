"""DRYP-derived ephemeral-channel routing and transmission loss."""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from hydroautoscientist.experimentation.feature_aliases import resolve_feature
from hydroautoscientist.experimentation.mechanism_processes import (
    dryp_ephemeral_channel_step,
)


class DRYPEphemeralChannelBranch(nn.Module):
    """Lumped differentiable channel mass balance derived from DRYP Eqs. (18)-(20)."""

    parameter_ranges = {
        "residence_time_days": (0.1, 60.0),
        "transmission_loss_fraction": (0.0, 0.95),
        "cumulative_loss_capacity_mm": (0.0, 500.0),
        "focused_recharge_fraction": (0.0, 1.0),
    }

    def __init__(self) -> None:
        super().__init__()
        self.residence_time_raw = nn.Parameter(torch.tensor(-3.8))
        self.loss_conductance_raw = nn.Parameter(torch.tensor(-1.0))
        self.loss_capacity_raw = nn.Parameter(torch.tensor(-2.4))
        self.focused_recharge_fraction_raw = nn.Parameter(torch.tensor(-0.5))

    def forward(self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        dynamic = data["x_d"]
        inflow_source = None
        for name in ("upstream_inflow(mm/day)", "generated_runoff(mm/day)"):
            try:
                inflow_source = resolve_feature(dynamic, name)
                break
            except KeyError:
                continue
        if inflow_source is None:
            raise KeyError(
                "DRYP ephemeral-channel component requires upstream inflow or generated runoff"
            )
        inflow = torch.relu(inflow_source.squeeze(-1))
        batch_size, seq_len = inflow.shape
        residence_time = 0.1 + torch.sigmoid(self.residence_time_raw) * 59.9
        routing_fraction = 1.0 - torch.exp(-1.0 / residence_time)
        loss_fraction = torch.sigmoid(self.loss_conductance_raw) * 0.95
        loss_capacity = torch.sigmoid(self.loss_capacity_raw) * 500.0
        focused_fraction = torch.sigmoid(self.focused_recharge_fraction_raw)

        storage = inflow.new_zeros(batch_size)
        remaining_loss_capacity = inflow.new_full((batch_size,), 1.0) * loss_capacity
        outflow_steps = []
        storage_steps = []
        loss_steps = []
        recharge_steps = []
        for step in range(seq_len):
            (
                storage,
                outflow,
                transmission_loss,
                focused_recharge,
                remaining_loss_capacity,
            ) = dryp_ephemeral_channel_step(
                storage,
                inflow[:, step],
                remaining_loss_capacity,
                routing_fraction,
                loss_fraction,
                focused_fraction,
            )
            outflow_steps.append(outflow)
            storage_steps.append(storage)
            loss_steps.append(transmission_loss)
            recharge_steps.append(focused_recharge)

        outflow = torch.stack(outflow_steps, dim=1).unsqueeze(-1)
        channel_storage = torch.stack(storage_steps, dim=1).unsqueeze(-1)
        transmission_loss = torch.stack(loss_steps, dim=1).unsqueeze(-1)
        focused_recharge = torch.stack(recharge_steps, dim=1).unsqueeze(-1)
        return {
            "conceptual_state": torch.cat(
                [channel_storage, transmission_loss, focused_recharge], dim=-1
            ),
            "base_flow": None,
            "conceptual_prediction": outflow,
            "channel_storage": channel_storage,
            "transmission_loss": transmission_loss,
            "focused_recharge_candidate": focused_recharge,
        }


ConceptualBranch = DRYPEphemeralChannelBranch
