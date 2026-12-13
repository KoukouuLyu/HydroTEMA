from typing import Dict

import torch
import torch.nn as nn
from hydroautoscientist.experimentation.feature_aliases import resolve_feature, resolve_pet


class DifferentiableHBVConceptualBranch(nn.Module):
    """Differentiable HBV-inspired conceptual branch."""

    def __init__(self):
        super().__init__()
        self.parameter_head = nn.Sequential(
            nn.Linear(5, 16),
            nn.Tanh(),
            nn.Linear(16, 6),
        )

    def forward(self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        dynamic_data = data["x_d"]
        precip = resolve_feature(dynamic_data, "prcp(mm/day)")
        tmax = resolve_feature(dynamic_data, "tmax(C)", reference=precip)
        tmin = resolve_feature(dynamic_data, "tmin(C)", reference=precip)
        srad = resolve_feature(dynamic_data, "srad(W/m2)", reference=precip)
        vp = resolve_feature(dynamic_data, "vp(Pa)", reference=precip)

        climate = torch.cat([precip, tmax, tmin, srad, vp], dim=-1)
        climate_summary = climate.mean(dim=1)
        learned_params = self.parameter_head(climate_summary)

        beta = torch.sigmoid(learned_params[:, 0:1]) * 4.0 + 0.5
        fc = torch.sigmoid(learned_params[:, 1:2]) * 250.0 + 30.0
        k_fast = torch.sigmoid(learned_params[:, 2:3]) * 0.35
        k_slow = torch.sigmoid(learned_params[:, 3:4]) * 0.08
        percolation = torch.sigmoid(learned_params[:, 4:5]) * 4.0
        evap_shape = torch.sigmoid(learned_params[:, 5:6]) * 2.0 + 0.5

        temp = 0.5 * (tmax + tmin)
        pet_proxy = torch.relu(0.0015 * srad + 0.04 * temp - 0.000001 * vp)

        batch_size, seq_len, _ = precip.shape
        soil = precip.new_full((batch_size, 1), 35.0)
        fast_store = precip.new_full((batch_size, 1), 4.0)
        slow_store = precip.new_full((batch_size, 1), 18.0)

        base_flow = precip.new_zeros((batch_size, seq_len, 1))
        soil_state = precip.new_zeros((batch_size, seq_len, 1))
        fast_state = precip.new_zeros((batch_size, seq_len, 1))
        slow_state = precip.new_zeros((batch_size, seq_len, 1))
        fast_flow = precip.new_zeros((batch_size, seq_len, 1))

        for t in range(seq_len):
            p_t = precip[:, t]
            pet_t = pet_proxy[:, t]

            safe_fc = torch.clamp(fc, min=1e-6)
            safe_soil_ratio = torch.clamp(soil / safe_fc, min=1e-6, max=1.0)
            soil_wetness = torch.clamp(safe_soil_ratio ** beta, min=0.0, max=1.0)
            recharge = p_t * soil_wetness
            soil = soil + p_t - recharge

            safe_soil_ratio = torch.clamp(soil / safe_fc, min=1e-6, max=1.0)
            evap_factor = torch.clamp(safe_soil_ratio ** evap_shape, min=0.0, max=1.0)
            evap = torch.minimum(soil, pet_t * evap_factor)
            soil = torch.clamp(soil - evap, min=0.0)

            fast_store = fast_store + recharge
            transfer = torch.minimum(fast_store, percolation)
            fast_store = fast_store - transfer
            slow_store = slow_store + transfer

            q_fast = k_fast * fast_store
            q_slow = k_slow * slow_store
            fast_store = torch.clamp(fast_store - q_fast, min=0.0)
            slow_store = torch.clamp(slow_store - q_slow, min=0.0)

            flow = torch.relu(q_fast + q_slow)
            base_flow[:, t] = flow
            soil_state[:, t] = soil
            fast_state[:, t] = fast_store
            slow_state[:, t] = slow_store
            fast_flow[:, t] = q_fast

        conceptual_state = torch.cat([soil_state, fast_state, slow_state, fast_flow, base_flow], dim=-1)
        return {
            "conceptual_state": conceptual_state,
            "base_flow": base_flow,
            "conceptual_prediction": base_flow,
        }

ConceptualBranch = DifferentiableHBVConceptualBranch
