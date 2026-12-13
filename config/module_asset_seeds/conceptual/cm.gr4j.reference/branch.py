from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from hydroautoscientist.experimentation.feature_aliases import resolve_feature, resolve_pet
from hydroautoscientist.experimentation.mechanism_processes import gr4j_production_step


class GR4JConceptualBranch(nn.Module):
    """Differentiable GR4J process branch for hybrid assembly.

    The branch implements the standard GR4J production/routing structure and
    returns NH-compatible batch-first auxiliary outputs.
    """

    dynamic_parameter_names = ("x1", "x2", "x3", "x4")
    dynamic_parameter_ranges = {
        "x1": (1.0, 2000.0),
        "x2": (-5.0, 5.0),
        "x3": (1.0, 500.0),
        "x4": (0.5, 10.0),
    }
    supports_dynamic_parameterization = True

    def __init__(self):
        super().__init__()
        self.x1_raw = nn.Parameter(torch.tensor(300.0))
        self.x2_raw = nn.Parameter(torch.tensor(0.0))
        self.x3_raw = nn.Parameter(torch.tensor(100.0))
        self.x4_raw = nn.Parameter(torch.tensor(1.0))
        self.max_uh_lag = 60

    def forward(
        self,
        data: dict[str, torch.Tensor | dict[str, torch.Tensor]],
        dynamic_parameter_logits: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        dynamic_data = data["x_d"]
        precip = resolve_feature(dynamic_data, "prcp(mm/day)").squeeze(-1)
        pet = resolve_pet(dynamic_data, reference=precip.unsqueeze(-1)).squeeze(-1)

        batch_size, seq_len = precip.shape
        device = precip.device
        dtype = precip.dtype

        static_values = {
            "x1": torch.clamp(F.softplus(self.x1_raw) + 1.0, max=2000.0),
            "x2": torch.tanh(self.x2_raw) * 5.0,
            "x3": torch.clamp(F.softplus(self.x3_raw) + 1.0, max=500.0),
            "x4": torch.clamp(F.softplus(self.x4_raw) + 0.5, max=10.0),
        }
        if dynamic_parameter_logits is not None:
            expected = (batch_size, seq_len, len(self.dynamic_parameter_names))
            if tuple(dynamic_parameter_logits.shape) != expected:
                raise ValueError(f"GR4J dynamic_parameter_logits must have shape {expected}")
            parameters = {}
            for index, name in enumerate(self.dynamic_parameter_names):
                lower, upper = self.dynamic_parameter_ranges[name]
                parameters[name] = lower + torch.sigmoid(dynamic_parameter_logits[..., index]) * (
                    upper - lower
                )
        else:
            parameters = {
                name: value.reshape(1, 1).expand(batch_size, seq_len)
                for name, value in static_values.items()
            }
        parameter_tensor = torch.stack(
            [parameters[name] for name in self.dynamic_parameter_names], dim=-1
        )

        production = torch.full((batch_size,), 0.5, device=device, dtype=dtype) * parameters["x1"][:, 0]
        routing = torch.full((batch_size,), 0.5, device=device, dtype=dtype) * parameters["x3"][:, 0]
        uh1_buffer = torch.zeros(batch_size, self.max_uh_lag, device=device, dtype=dtype)
        uh2_buffer = torch.zeros(batch_size, self.max_uh_lag, device=device, dtype=dtype)

        q_total = torch.zeros(batch_size, seq_len, 1, device=device, dtype=dtype)
        routing_flow = torch.zeros_like(q_total)
        production_state = torch.zeros_like(q_total)
        routing_state = torch.zeros_like(q_total)
        uh1_state = torch.zeros_like(q_total)
        uh2_state = torch.zeros_like(q_total)

        eps = torch.finfo(dtype).eps
        for t in range(seq_len):
            x1 = parameters["x1"][:, t]
            x2 = parameters["x2"][:, t]
            x3 = parameters["x3"][:, t]
            x4 = parameters["x4"][:, t]
            uh1_weights = self._unit_hydrograph_weights(
                x4, self.max_uh_lag, scale=1.0, device=device, dtype=dtype
            )
            uh2_weights = self._unit_hydrograph_weights(
                x4, self.max_uh_lag, scale=2.0, device=device, dtype=dtype
            )
            p_t = torch.clamp(precip[:, t], min=0.0)
            e_t = torch.clamp(pet[:, t], min=0.0)

            production, water_to_route, _, _ = gr4j_production_step(
                production, p_t, e_t, x1
            )

            uh1_buffer = torch.cat([0.9 * water_to_route.unsqueeze(1), uh1_buffer[:, :-1]], dim=1)
            uh2_buffer = torch.cat([0.1 * water_to_route.unsqueeze(1), uh2_buffer[:, :-1]], dim=1)
            q9 = (uh1_buffer * uh1_weights).sum(dim=1)
            q1 = (uh2_buffer * uh2_weights).sum(dim=1)

            routing_ratio = torch.clamp(routing / (x3 + eps), min=0.0)
            exchange = x2 * routing_ratio.pow(3.5)
            routing = torch.clamp(routing + q9 + exchange, min=0.0)
            routing_ratio = torch.clamp(routing / (x3 + eps), min=0.0)
            qr = routing * (1.0 - (1.0 + routing_ratio.pow(4.0)).pow(-0.25))
            routing = torch.clamp(routing - qr, min=0.0)
            qd = torch.clamp(q1 + exchange, min=0.0)
            flow = torch.clamp(qr + qd, min=0.0)

            q_total[:, t, 0] = flow
            routing_flow[:, t, 0] = qr
            production_state[:, t, 0] = production
            routing_state[:, t, 0] = routing
            uh1_state[:, t, 0] = q9
            uh2_state[:, t, 0] = q1

        conceptual_state = torch.cat([production_state, routing_state, uh1_state, uh2_state], dim=-1)
        return {
            "conceptual_state": conceptual_state,
            "base_flow": None,
            "conceptual_prediction": q_total,
            "conceptual_parameters": parameter_tensor,
            "routing_flow": routing_flow,
        }


    @staticmethod
    def _unit_hydrograph_weights(
        x4: torch.Tensor,
        max_lag: int,
        *,
        scale: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        t = torch.arange(0, max_lag + 1, device=device, dtype=dtype)
        duration = torch.clamp(x4 * scale, min=1e-6).unsqueeze(-1)
        t = t.unsqueeze(0)
        s_curve = torch.where(
            t <= 0,
            torch.zeros_like(t),
            torch.where(t < duration, (t / duration).pow(2.5), torch.ones_like(t)),
        )
        weights = torch.clamp(s_curve[:, 1:] - s_curve[:, :-1], min=0.0)
        return weights / torch.clamp(weights.sum(dim=1, keepdim=True), min=1e-6)

ConceptualBranch = GR4JConceptualBranch
