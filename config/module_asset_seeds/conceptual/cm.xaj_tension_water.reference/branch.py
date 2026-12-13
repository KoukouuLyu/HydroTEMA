from typing import Dict

import torch
import torch.nn as nn

from hydroautoscientist.experimentation.feature_aliases import resolve_feature, resolve_pet
from hydroautoscientist.experimentation.mechanism_processes import xaj_tension_water_step


class XAJTensionWaterProcessBranch(nn.Module):
    """XAJ three-layer evapotranspiration and saturation-excess component."""

    parameter_ranges = {
        "Kc": (0.5, 1.5),
        "WUM": (5.0, 30.0),
        "WLM": (60.0, 120.0),
        "WDM_ratio": (0.05, 0.35),
        "B": (0.1, 1.0),
        "C": (0.05, 0.25),
    }

    def __init__(self) -> None:
        super().__init__()
        self.raw_parameters = nn.ParameterDict(
            {name: nn.Parameter(torch.tensor(0.0)) for name in self.parameter_ranges}
        )

    def _decoded_parameters(self) -> Dict[str, torch.Tensor]:
        return {
            name: lower + torch.sigmoid(self.raw_parameters[name]) * (upper - lower)
            for name, (lower, upper) in self.parameter_ranges.items()
        }

    def forward(
        self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]
    ) -> Dict[str, torch.Tensor | None]:
        dynamic = data["x_d"]
        precipitation = resolve_feature(dynamic, "prcp(mm/day)").squeeze(-1)
        pet = resolve_pet(dynamic, reference=precipitation.unsqueeze(-1)).squeeze(-1)
        parameters = self._decoded_parameters()
        batch_size, sequence_length = precipitation.shape
        upper = parameters["WUM"].expand(batch_size).clone()
        lower = (0.5 * parameters["WLM"]).expand(batch_size).clone()
        deep_capacity = (
            (parameters["WUM"] + parameters["WLM"])
            * parameters["WDM_ratio"]
        )
        deep = (0.3 * deep_capacity).expand(batch_size).clone()
        upper_series = precipitation.new_zeros((batch_size, sequence_length, 1))
        lower_series = torch.zeros_like(upper_series)
        deep_series = torch.zeros_like(upper_series)
        runoff_series = torch.zeros_like(upper_series)
        evaporation_series = torch.zeros_like(upper_series)
        for step in range(sequence_length):
            upper, lower, deep, runoff, evaporation = xaj_tension_water_step(
                upper,
                lower,
                deep,
                precipitation[:, step],
                pet[:, step],
                parameters,
            )
            upper_series[:, step, 0] = upper
            lower_series[:, step, 0] = lower
            deep_series[:, step, 0] = deep
            runoff_series[:, step, 0] = runoff
            evaporation_series[:, step, 0] = evaporation
        return {
            "conceptual_state": torch.cat(
                [
                    upper_series,
                    lower_series,
                    deep_series,
                    evaporation_series,
                    runoff_series,
                ],
                dim=-1,
            ),
            "base_flow": None,
            "conceptual_prediction": runoff_series,
            "generated_runoff": runoff_series,
            "actual_evapotranspiration": evaporation_series,
        }


ConceptualBranch = XAJTensionWaterProcessBranch
