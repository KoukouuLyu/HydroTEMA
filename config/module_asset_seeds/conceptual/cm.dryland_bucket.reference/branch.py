from typing import Any, Dict

import torch
import torch.nn as nn

from hydroautoscientist.experimentation.feature_aliases import resolve_feature, resolve_pet


class DrylandBucketConceptualBranch(nn.Module):
    """Dryland bucket with infiltration-excess, transmission loss, and intermittent flow."""

    def __init__(self):
        super().__init__()
        self.soil_capacity = nn.Parameter(torch.tensor(80.0))
        self.base_infiltration_capacity = nn.Parameter(torch.tensor(2.0))
        self.conductivity_scale = nn.Parameter(torch.tensor(1.5))
        self.quick_k = nn.Parameter(torch.tensor(0.18))
        self.slow_k = nn.Parameter(torch.tensor(0.025))
        self.percolation_rate = nn.Parameter(torch.tensor(0.45))
        self.transmission_loss = nn.Parameter(torch.tensor(0.18))
        self.intermit_threshold = nn.Parameter(torch.tensor(0.30))

    def forward(self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        dynamic_data = data["x_d"]
        static_data = data.get("x_s") if isinstance(data.get("x_s"), dict) else {}
        precip = resolve_feature(dynamic_data, "prcp(mm/day)")
        pet = resolve_pet(dynamic_data, reference=precip)

        batch_size, seq_len, _ = precip.shape
        aridity = _static_feature(static_data, "aridity", precip, default=2.5)
        soil_conductivity = _static_feature(static_data, "soil_conductivity", precip, default=0.5)

        soil_deficit = precip.new_full((batch_size, 1), 50.0)
        soil_storage = precip.new_full((batch_size, 1), 5.0)
        quick_store = precip.new_full((batch_size, 1), 0.3)
        slow_store = precip.new_full((batch_size, 1), 2.0)
        channel_loss_store = precip.new_zeros((batch_size, 1))

        soil_deficit_state = precip.new_zeros((batch_size, seq_len, 1))
        soil_storage_state = precip.new_zeros((batch_size, seq_len, 1))
        quick_state = precip.new_zeros((batch_size, seq_len, 1))
        slow_state = precip.new_zeros((batch_size, seq_len, 1))
        channel_loss_state = precip.new_zeros((batch_size, seq_len, 1))
        base_flow = precip.new_zeros((batch_size, seq_len, 1))

        soil_capacity = torch.clamp(self.soil_capacity, min=10.0, max=400.0)
        base_capacity = torch.clamp(self.base_infiltration_capacity, min=0.05, max=30.0)
        conductivity_scale = torch.clamp(self.conductivity_scale, min=0.05, max=8.0)
        quick_k = torch.clamp(self.quick_k, min=0.0, max=0.8)
        slow_k = torch.clamp(self.slow_k, min=0.0, max=0.3)
        percolation_rate = torch.clamp(self.percolation_rate, min=0.0, max=8.0)
        transmission_loss = torch.clamp(self.transmission_loss, min=0.0, max=0.95)
        intermit_threshold = torch.clamp(self.intermit_threshold, min=0.0, max=2.0)

        aridity_factor = torch.clamp(aridity / 3.0, min=0.3, max=3.0)
        conductivity_factor = torch.clamp(soil_conductivity, min=0.05, max=5.0)

        for t in range(seq_len):
            p_t = torch.relu(precip[:, t])
            pet_t = torch.relu(pet[:, t])

            soil_deficit = torch.minimum(
                torch.clamp(soil_deficit + torch.relu(pet_t - p_t), min=0.0),
                soil_capacity,
            )
            wetness = 1.0 - torch.clamp(soil_deficit / soil_capacity, min=0.0, max=1.0)
            infiltration_capacity = base_capacity * (0.35 + wetness) * (1.0 + conductivity_scale * conductivity_factor)
            runoff_excess = torch.relu(p_t - infiltration_capacity)
            infiltrated = p_t - runoff_excess

            deficit_refill = torch.minimum(infiltrated, soil_deficit)
            soil_deficit = soil_deficit - deficit_refill
            soil_storage = torch.minimum(
                torch.clamp(soil_storage + infiltrated - deficit_refill, min=0.0),
                soil_capacity,
            )

            evap_factor = torch.clamp(soil_storage / soil_capacity, min=0.0, max=1.0)
            actual_et = torch.minimum(soil_storage, pet_t * evap_factor)
            soil_storage = torch.clamp(soil_storage - actual_et, min=0.0)
            soil_deficit = torch.minimum(torch.clamp(soil_deficit + actual_et, min=0.0), soil_capacity)

            percolation = torch.minimum(soil_storage, percolation_rate * evap_factor)
            soil_storage = soil_storage - percolation
            quick_store = quick_store + runoff_excess
            slow_store = slow_store + percolation

            quick_flow = quick_k * quick_store
            slow_flow = slow_k * slow_store
            quick_store = torch.clamp(quick_store - quick_flow, min=0.0)
            slow_store = torch.clamp(slow_store - slow_flow, min=0.0)

            loss_fraction = torch.clamp(transmission_loss * aridity_factor * (1.0 - wetness), min=0.0, max=0.95)
            channel_loss = quick_flow * loss_fraction
            channel_loss_store = 0.95 * channel_loss_store + channel_loss
            routed = torch.relu(quick_flow - channel_loss + slow_flow)
            # Intermittent-flow gate: suppress flows below the threshold
            # instead of producing negative streamflow.
            flow = torch.clamp(routed - intermit_threshold, min=0.0)

            base_flow[:, t] = flow
            soil_deficit_state[:, t] = soil_deficit
            soil_storage_state[:, t] = soil_storage
            quick_state[:, t] = quick_store
            slow_state[:, t] = slow_store
            channel_loss_state[:, t] = channel_loss_store

        conceptual_state = torch.cat(
            [soil_deficit_state, soil_storage_state, quick_state, slow_state, channel_loss_state],
            dim=-1,
        )
        return {
            "conceptual_state": conceptual_state,
            "base_flow": base_flow,
            "conceptual_prediction": base_flow,
        }


def _static_feature(static_data: Dict[str, Any], name: str, reference: torch.Tensor, *, default: float) -> torch.Tensor:
    value = static_data.get(name)
    if value is None:
        return reference.new_full((reference.shape[0], 1), default)
    if value.dim() == 1:
        value = value.unsqueeze(-1)
    return value.to(device=reference.device, dtype=reference.dtype)


ConceptualBranch = DrylandBucketConceptualBranch
