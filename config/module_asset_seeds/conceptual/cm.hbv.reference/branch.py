from typing import Dict, Optional

import torch
import torch.nn as nn
from hydroautoscientist.experimentation.feature_aliases import resolve_feature, resolve_pet
from hydroautoscientist.experimentation.mechanism_processes import hbv_snow_step


class HBVConceptualBranch(nn.Module):
    """Lightweight differentiable HBV-inspired conceptual branch."""

    dynamic_parameter_names = ("beta", "fc", "k0", "k1", "k2", "lp", "perc", "tt", "cfmax")
    dynamic_parameter_ranges = {
        "beta": (0.5, 6.0),
        "fc": (20.0, 700.0),
        "k0": (0.0, 0.8),
        "k1": (0.0, 0.6),
        "k2": (0.0, 0.3),
        "lp": (0.1, 1.0),
        "perc": (0.0, 5.0),
        "tt": (-3.0, 3.0),
        "cfmax": (0.1, 8.0),
    }
    supports_dynamic_parameterization = True

    def __init__(self):
        super().__init__()
        self.beta = nn.Parameter(torch.tensor(2.0))
        self.fc = nn.Parameter(torch.tensor(180.0))
        self.k0 = nn.Parameter(torch.tensor(0.12))
        self.k1 = nn.Parameter(torch.tensor(0.04))
        self.k2 = nn.Parameter(torch.tensor(0.01))
        self.lp = nn.Parameter(torch.tensor(0.7))
        self.perc = nn.Parameter(torch.tensor(1.5))
        self.tt = nn.Parameter(torch.tensor(0.0))
        self.cfmax = nn.Parameter(torch.tensor(2.5))

    def forward(
        self,
        data: dict[str, torch.Tensor | dict[str, torch.Tensor]],
        dynamic_parameter_logits: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        dynamic_data = data["x_d"]
        precip = resolve_feature(dynamic_data, "prcp(mm/day)")
        tmax = resolve_feature(dynamic_data, "tmax(C)", reference=precip)
        tmin = resolve_feature(dynamic_data, "tmin(C)", reference=precip)
        srad = resolve_feature(dynamic_data, "srad(W/m2)", reference=precip)
        vp = resolve_feature(dynamic_data, "vp(Pa)", reference=precip)

        temp = 0.5 * (tmax + tmin)
        pet_proxy = torch.relu(0.0015 * srad + 0.04 * temp - 0.000001 * vp)

        batch_size, seq_len, _ = precip.shape
        snowpack = precip.new_zeros((batch_size, 1))
        soil = precip.new_full((batch_size, 1), 40.0)
        upper = precip.new_full((batch_size, 1), 5.0)
        lower = precip.new_full((batch_size, 1), 20.0)

        base_flow = precip.new_zeros((batch_size, seq_len, 1))
        total_flow = precip.new_zeros((batch_size, seq_len, 1))
        snow_state = precip.new_zeros((batch_size, seq_len, 1))
        soil_state = precip.new_zeros((batch_size, seq_len, 1))
        upper_state = precip.new_zeros((batch_size, seq_len, 1))
        lower_state = precip.new_zeros((batch_size, seq_len, 1))

        static_values = {
            "beta": torch.clamp(self.beta, min=0.5, max=6.0),
            "fc": torch.clamp(self.fc, min=20.0, max=700.0),
            "k0": torch.clamp(self.k0, min=0.0, max=0.8),
            "k1": torch.clamp(self.k1, min=0.0, max=0.6),
            "k2": torch.clamp(self.k2, min=0.0, max=0.3),
            "lp": torch.clamp(self.lp, min=0.1, max=1.0),
            "perc": torch.clamp(self.perc, min=0.0, max=5.0),
            "tt": torch.clamp(self.tt, min=-3.0, max=3.0),
            "cfmax": torch.clamp(self.cfmax, min=0.1, max=8.0),
        }
        if dynamic_parameter_logits is not None:
            expected = (batch_size, seq_len, len(self.dynamic_parameter_names))
            if tuple(dynamic_parameter_logits.shape) != expected:
                raise ValueError(f"HBV dynamic_parameter_logits must have shape {expected}")
            parameters = {}
            for index, name in enumerate(self.dynamic_parameter_names):
                lower_bound, upper_bound = self.dynamic_parameter_ranges[name]
                parameters[name] = lower_bound + torch.sigmoid(dynamic_parameter_logits[..., index]) * (
                    upper_bound - lower_bound
                )
        else:
            parameters = {
                name: value.reshape(1, 1).expand(batch_size, seq_len)
                for name, value in static_values.items()
            }
        parameter_tensor = torch.stack(
            [parameters[name] for name in self.dynamic_parameter_names], dim=-1
        )

        for t in range(seq_len):
            p_t = precip[:, t]
            temp_t = temp[:, t]
            pet_t = pet_proxy[:, t]

            beta = parameters["beta"][:, t].unsqueeze(-1)
            fc = parameters["fc"][:, t].unsqueeze(-1)
            k0 = parameters["k0"][:, t].unsqueeze(-1)
            k1 = parameters["k1"][:, t].unsqueeze(-1)
            k2 = parameters["k2"][:, t].unsqueeze(-1)
            lp = parameters["lp"][:, t].unsqueeze(-1)
            perc = parameters["perc"][:, t].unsqueeze(-1)
            tt = parameters["tt"][:, t].unsqueeze(-1)
            cfmax = parameters["cfmax"][:, t].unsqueeze(-1)

            snowpack, to_soil, _, _ = hbv_snow_step(
                snowpack, p_t, temp_t, tt, cfmax
            )

            soil_wetness = torch.clamp((soil / fc) ** beta, min=0.0, max=1.0)
            recharge = to_soil * soil_wetness
            soil = soil + to_soil - recharge

            evap_factor = torch.clamp(soil / (fc * lp), min=0.0, max=1.0)
            evap = torch.minimum(soil, pet_t * evap_factor)
            soil = torch.clamp(soil - evap, min=0.0)

            upper = upper + recharge
            percolation = torch.minimum(upper, perc)
            upper = upper - percolation
            lower = lower + percolation

            quick = k0 * torch.relu(upper - 1.0) + k1 * upper
            slow = k2 * lower
            upper = torch.clamp(upper - quick, min=0.0)
            lower = torch.clamp(lower - slow, min=0.0)

            flow = torch.relu(quick + slow)
            base_flow[:, t] = slow
            total_flow[:, t] = flow
            snow_state[:, t] = snowpack
            soil_state[:, t] = soil
            upper_state[:, t] = upper
            lower_state[:, t] = lower

        conceptual_state = torch.cat([snow_state, soil_state, upper_state, lower_state, base_flow], dim=-1)
        conceptual_prediction = total_flow
        return {
            "conceptual_state": conceptual_state,
            "base_flow": base_flow,
            "conceptual_prediction": conceptual_prediction,
            "conceptual_parameters": parameter_tensor,
        }

ConceptualBranch = HBVConceptualBranch
