from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from hydroautoscientist.experimentation.feature_aliases import resolve_feature


class SnowProcessConceptualBranch(nn.Module):
    """Differentiable temperature-index snow accumulation and melt branch.

    Implements a SNOW-17-style temperature-index snowpack with an optional
    radiation modulation of the melt factor:

    - Precipitation phase is partitioned by mean temperature: below ``T_snow``
      all precipitation is snow, above ``T_rain`` all is rain, with a linear
      transition in between.
    - Snow water equivalent accumulates snowfall and releases melt water:
        melt = DDF * max(0, T_mean - T_base) * radiation_modulation
      where DDF is the degree-day melt factor and radiation_modulation is a
      saturating function of incoming shortwave radiation when available.
    - Liquid input to the catchment is ``rainfall + actual_melt``. The module
      has no groundwater store, so it does not fabricate a baseflow output.

    References:
    - Anderson (2006), Snow Accumulation and Ablation Model (SNOW-17),
      NOAA Technical Report NWS 19.
    - Hock (2003), Temperature index melt modelling in mountain areas,
      Journal of Hydrology 282(1-4), 104-115.
    - Feng et al. (2023), Enhancing streamflow forecast and extracting
      insights by coupling physics-informed models with machine learning,
      Water Resources Research 59(12), e2023WR035883 (differentiable snow
      routines in hybrid hydrological modelling).

    SCIENTIFIC_ASSUMPTIONS:
    - A single lumped snowpack per basin; no elevation bands.
    - No refreezing/sublimation (kept minimal; they can be added later).
    - Without shortwave radiation the branch degrades to a pure
      degree-day model (radiation_modulation = 1).
    - No soil-moisture accounting in this branch; it is meant to complement
      production-store concepts (GR4J/HBV/XAJ/dryland bucket).
    """

    parameter_ranges = {
        "t_snow_degC": (-5.0, 2.0),
        "t_rain_degC": (-1.0, 5.0),
        "degree_day_factor_mm_per_degC_day": (0.1, 10.0),
        "melt_base_temperature_degC": (-3.0, 3.0),
        "radiation_reference_W_m2": (10.0, 500.0),
    }

    def __init__(self) -> None:
        super().__init__()
        # Phase-partition thresholds in Celsius.
        self.t_snow_raw = nn.Parameter(torch.tensor(-0.5))   # -> [-5, 2]
        self.t_rain_raw = nn.Parameter(torch.tensor(1.5))    # -> [-1, 5]
        # Degree-day melt factor DDF (mm/degC/day) in [0.1, 10].
        self.log_ddf = nn.Parameter(torch.tensor(0.8))
        # Melt base temperature in [-3, 3] degC.
        self.t_base_raw = nn.Parameter(torch.tensor(0.0))
        # Radiation saturation reference (W/m2), softplus + 10.
        self.log_srad_ref = nn.Parameter(torch.tensor(4.0))

    def forward(self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        dynamic_data = data["x_d"]
        precip = resolve_feature(dynamic_data, "prcp(mm/day)")
        tmax = resolve_feature(dynamic_data, "tmax(C)", reference=precip)
        tmin = resolve_feature(dynamic_data, "tmin(C)", reference=precip)
        srad = resolve_feature(dynamic_data, "srad(W/m2)", reference=precip)

        batch_size, seq_len, _ = precip.shape
        device = precip.device
        dtype = precip.dtype

        t_snow = torch.sigmoid(self.t_snow_raw) * 7.0 - 5.0
        t_rain = torch.sigmoid(self.t_rain_raw) * 6.0 - 1.0
        t_rain = torch.clamp(t_rain, min=t_snow + 0.5)
        ddf = 0.1 + 9.9 * torch.sigmoid(self.log_ddf)
        t_base = torch.tanh(self.t_base_raw) * 3.0
        srad_ref = 10.0 + 490.0 * torch.sigmoid(self.log_srad_ref)

        tmean = 0.5 * (tmax + tmin)  # [batch, seq, 1]
        p = torch.relu(precip)

        # Linear phase partition between T_snow and T_rain.
        phase_span = torch.clamp(t_rain - t_snow, min=1e-6)
        snow_frac = torch.clamp((t_rain - tmean) / phase_span, min=0.0, max=1.0)
        snowfall = p * snow_frac
        rainfall = p * (1.0 - snow_frac)

        # Radiation modulation: saturating function of shortwave radiation.
        srad_eff = torch.clamp(srad, min=0.0)
        radiation_modulation = srad_eff / (srad_eff + srad_ref)
        radiation_modulation = torch.where(
            srad_eff > 0.0,
            radiation_modulation,
            torch.ones_like(radiation_modulation),
        )

        swe = p.new_zeros((batch_size, 1))
        swe_state = p.new_zeros((batch_size, seq_len, 1))
        melt_state = p.new_zeros((batch_size, seq_len, 1))
        snowfall_state = p.new_zeros((batch_size, seq_len, 1))
        rainfall_state = p.new_zeros((batch_size, seq_len, 1))
        liquid_input_state = p.new_zeros((batch_size, seq_len, 1))

        for t in range(seq_len):
            swe = swe + snowfall[:, t]
            melt_potential = ddf * torch.relu(tmean[:, t] - t_base) * radiation_modulation[:, t]
            actual_melt = torch.minimum(melt_potential, swe)
            swe = swe - actual_melt
            liquid_input = rainfall[:, t] + actual_melt

            swe_state[:, t] = swe
            melt_state[:, t] = actual_melt
            snowfall_state[:, t] = snowfall[:, t]
            rainfall_state[:, t] = rainfall[:, t]
            liquid_input_state[:, t] = liquid_input

        conceptual_state = torch.cat(
            [swe_state, melt_state, snowfall_state, rainfall_state, liquid_input_state],
            dim=-1,
        )
        return {
            "conceptual_state": conceptual_state,
            "base_flow": None,
            "conceptual_prediction": liquid_input_state,
        }


ConceptualBranch = SnowProcessConceptualBranch
