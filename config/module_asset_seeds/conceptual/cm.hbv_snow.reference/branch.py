from typing import Dict

import torch
import torch.nn as nn

from hydroautoscientist.experimentation.feature_aliases import resolve_feature
from hydroautoscientist.experimentation.mechanism_processes import hbv_snow_step


class HBVSnowProcessBranch(nn.Module):
    """HBV threshold snowfall and degree-day melt process component."""

    def __init__(self) -> None:
        super().__init__()
        self.threshold_temperature_raw = nn.Parameter(torch.tensor(0.0))
        self.degree_day_factor_raw = nn.Parameter(torch.tensor(0.0))

    def forward(
        self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]
    ) -> Dict[str, torch.Tensor | None]:
        dynamic = data["x_d"]
        precipitation = resolve_feature(dynamic, "prcp(mm/day)")
        maximum_temperature = resolve_feature(
            dynamic, "tmax(C)", reference=precipitation
        )
        minimum_temperature = resolve_feature(
            dynamic, "tmin(C)", reference=precipitation
        )
        temperature = 0.5 * (maximum_temperature + minimum_temperature)
        threshold = -3.0 + 6.0 * torch.sigmoid(
            self.threshold_temperature_raw
        )
        degree_day_factor = 0.1 + 7.9 * torch.sigmoid(
            self.degree_day_factor_raw
        )

        batch_size, sequence_length, _ = precipitation.shape
        snowpack = precipitation.new_zeros((batch_size, 1))
        snowpack_series = torch.zeros_like(precipitation)
        liquid_series = torch.zeros_like(precipitation)
        snowfall_series = torch.zeros_like(precipitation)
        melt_series = torch.zeros_like(precipitation)
        for step in range(sequence_length):
            snowpack, liquid, snowfall, melt = hbv_snow_step(
                snowpack,
                precipitation[:, step],
                temperature[:, step],
                threshold,
                degree_day_factor,
            )
            snowpack_series[:, step] = snowpack
            liquid_series[:, step] = liquid
            snowfall_series[:, step] = snowfall
            melt_series[:, step] = melt
        return {
            "conceptual_state": torch.cat(
                [snowpack_series, snowfall_series, melt_series, liquid_series],
                dim=-1,
            ),
            "base_flow": None,
            "conceptual_prediction": liquid_series,
            "liquid_input": liquid_series,
            "snowfall": snowfall_series,
            "snowmelt": melt_series,
        }


ConceptualBranch = HBVSnowProcessBranch
