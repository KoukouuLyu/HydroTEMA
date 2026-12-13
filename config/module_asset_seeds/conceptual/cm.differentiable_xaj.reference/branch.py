"""Differentiable Xinanjiang (δXAJ) conceptual branch with learned parameter head.

Reference: This follows the differentiable parameter learning (dPL) framework:
  Tsai et al. (2021) "From calibration to parameter learning..."
  Feng et al. (2022) "Differentiable, learnable, regionalized process-based
  models with multiphysical outputs can approach state-of-the-art hydrologic
  prediction accuracy", WRR.
  Lian et al. (2024) "Identification of Time-Varying Conceptual Hydrological
  Model Parameters with Differentiable Parameter Learning", Water.
  Yin et al. (2025) "A differentiable, physics-based hydrological model and
  its evaluation for data-limited basins", J. Hydrology.

Instead of storing 15 trainable scalar parameters, a small MLP (parameter
head) maps per-basin climate statistics to XAJ parameters.  This enables:
- Regionalised learning across multiple basins simultaneously.
- Dynamic parameters that respond to climate regime.
- End-to-end gradient-based training without pre-calibration.

The XAJ hydrological process is identical to `cm.xaj.reference` — the only
difference is how parameters are sourced.

Architecture contract (ConceptualBranch):
- forward(self, data) reads named tensors from data["x_d"].
- Returns {"conceptual_state", "base_flow", "conceptual_prediction"}.
- state_size = 5.
"""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from hydroautoscientist.experimentation.feature_aliases import resolve_feature, resolve_pet


class DifferentiableXAJConceptualBranch(nn.Module):
    """Differentiable XAJ branch — MLP parameter head → XAJ process."""

    # Climate features used by the parameter head
    CLIMATE_FEATURE_COUNT = 9
    # precip_mean, precip_std, temp_mean, temp_range, srad_mean,
    # aridity_index, seasonality_index, latitude_proxy, elevation_proxy

    def __init__(self):
        super().__init__()
        # Parameter head: climate stats → 16 physical parameters
        self.parameter_head = nn.Sequential(
            nn.Linear(self.CLIMATE_FEATURE_COUNT, 32),
            nn.Tanh(),
            nn.Linear(32, 48),
            nn.Tanh(),
            nn.Linear(48, 16),
        )

        self.max_lag = 15

    # ------------------------------------------------------------------
    # Climate feature extraction
    # ------------------------------------------------------------------

    def _extract_climate_features(
        self,
        precip: torch.Tensor,
        tmax: torch.Tensor,
        tmin: torch.Tensor,
        srad: torch.Tensor,
    ) -> torch.Tensor:
        """Extract per-basin climate statistics for the parameter head.

        Input tensors: [batch, seq, 1].
        Returns: [batch, CLIMATE_FEATURE_COUNT].
        """
        # Flatten to [batch, seq]
        p = precip.squeeze(-1)
        tx = tmax.squeeze(-1)
        tn = tmin.squeeze(-1)
        sr = srad.squeeze(-1)

        temp = 0.5 * (tx + tn)
        temp_range = tx - tn

        precip_mean = p.mean(dim=1)
        precip_std = p.std(dim=1)
        temp_mean = temp.mean(dim=1)
        temp_range_mean = temp_range.mean(dim=1)
        srad_mean = sr.mean(dim=1)

        # Aridity index proxy: precip_mean / (srad-based PET proxy)
        pet_proxy = torch.relu(0.0023 * srad_mean * torch.clamp(temp_mean + 17.8, min=0.0))
        aridity = precip_mean / (pet_proxy + 1e-6)

        # Seasonality index: precip CV across the time dimension
        seasonality = precip_std / (precip_mean + 1e-6)

        # Latitude proxy: day-length variation (approximate)
        # Uses the fact that temp_range correlates with latitude
        lat_proxy = temp_range_mean / (temp_range_mean.mean() + 1e-6)

        # Elevation proxy: temp_mean deviation from global mean
        elev_proxy = (temp_mean.mean() - temp_mean) / (temp_mean.std() + 1e-6)

        features = torch.stack(
            [
                precip_mean,
                precip_std,
                temp_mean,
                temp_range_mean,
                srad_mean,
                aridity,
                seasonality,
                lat_proxy,
                elev_proxy,
            ],
            dim=1,
        )  # [batch, 9]
        return features

    # ------------------------------------------------------------------
    # Parameter decoding (head outputs → physically valid ranges)
    # ------------------------------------------------------------------

    def _decode_params(self, raw: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Decode the 16 head outputs into physically constrained parameters.

        raw: [batch, 16] — raw head outputs.
        """
        # Indices 0-14 → XAJ process parameters, index 15 → impervious fraction
        return {
            "Kc":       torch.sigmoid(raw[:, 0]) * 1.0 + 0.5,                         # [0.5, 1.5]
            "WUM":      torch.sigmoid(raw[:, 1]) * 25.0 + 5.0,                         # [5, 30]
            "WLM":      torch.sigmoid(raw[:, 2]) * 60.0 + 60.0,                        # [60, 120]
            "WDM_ratio": torch.sigmoid(raw[:, 3]) * 0.30 + 0.05,                       # [0.05, 0.35]
            "B":        torch.sigmoid(raw[:, 4]) * 0.9 + 0.1,                          # [0.1, 1.0]
            "C":        torch.sigmoid(raw[:, 5]) * 0.20 + 0.05,                        # [0.05, 0.25]
            "SM":       torch.sigmoid(raw[:, 6]) * 55.0 + 5.0,                         # [5, 60]
            "EX":       torch.sigmoid(raw[:, 7]) * 1.5 + 0.5,                          # [0.5, 2.0]
            "KI":       torch.sigmoid(raw[:, 8]) * 0.4 + 0.1,                          # [0.1, 0.5]
            "KG":       torch.sigmoid(raw[:, 9]) * 0.30 + 0.05,                        # [0.05, 0.35]
            "KSS":      torch.sigmoid(raw[:, 10]) * 0.45 + 0.05,                       # [0.05, 0.5]
            "CS":       torch.sigmoid(raw[:, 11]) * 0.79 + 0.01,                       # [0.01, 0.8]
            "CI":       torch.sigmoid(raw[:, 12]) * 0.49 + 0.5,                        # [0.5, 0.99]
            "CG":       torch.sigmoid(raw[:, 13]) * 0.099 + 0.9,                       # [0.9, 0.999]
            "L":        torch.sigmoid(raw[:, 14]) * 10.0,                              # [0, 10]
            "IMP":      torch.sigmoid(raw[:, 15]) * 0.09 + 0.01,                       # [0.01, 0.10]
        }

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        dynamic_data = data["x_d"]
        precip = resolve_feature(dynamic_data, "prcp(mm/day)")
        tmax = resolve_feature(dynamic_data, "tmax(C)", reference=precip)
        tmin = resolve_feature(dynamic_data, "tmin(C)", reference=precip)
        srad = resolve_feature(dynamic_data, "srad(W/m2)", reference=precip)

        pet = resolve_pet(dynamic_data, reference=precip)
        precip_s = precip.squeeze(-1)
        pet_s = pet.squeeze(-1)

        batch_size, seq_len = precip_s.shape
        device = precip_s.device
        dtype = precip_s.dtype
        eps = torch.finfo(dtype).eps

        # --- Parameter head ---
        climate = self._extract_climate_features(precip, tmax, tmin, srad)
        raw_head = self.parameter_head(climate)  # [batch, 16]
        params = self._decode_params(raw_head)

        # Expand scalar parameters to [batch] shape if they aren't already
        for key in params:
            p = params[key]
            if p.dim() == 0:
                params[key] = p.expand(batch_size)
            elif p.shape[0] == 1:
                params[key] = p.expand(batch_size)

        # --- State initialisation ---
        WUM_val = params["WUM"]
        WLM_val = params["WLM"]
        WDM_ratio_val = params["WDM_ratio"]
        WM = WUM_val + WLM_val + (WUM_val + WLM_val) * WDM_ratio_val

        WU = WUM_val.clone()
        WL = WLM_val * 0.5
        WD = (WUM_val + WLM_val) * WDM_ratio_val * 0.3
        W = WU + WL + WD

        S = params["SM"] * 0.3

        QI_storage = torch.zeros(batch_size, device=device, dtype=dtype)
        QG_storage = torch.zeros(batch_size, device=device, dtype=dtype)
        QS_buffer = torch.zeros(batch_size, self.max_lag, device=device, dtype=dtype)

        q_total = torch.zeros(batch_size, seq_len, 1, device=device, dtype=dtype)
        base_flow = torch.zeros_like(q_total)
        wu_state = torch.zeros_like(q_total)
        wl_state = torch.zeros_like(q_total)
        s_state = torch.zeros_like(q_total)
        qi_state = torch.zeros_like(q_total)
        qg_state = torch.zeros_like(q_total)

        IMP = params["IMP"]
        FR = 1.0 - IMP
        L_float = torch.clamp(params["L"], max=float(self.max_lag - 1))

        for t in range(seq_len):
            p_t = torch.clamp(precip_s[:, t], min=0.0)
            e_t = torch.clamp(pet_s[:, t], min=0.0)

            # ---- 1. PET adjustment ----
            pe = e_t * params["Kc"]

            # ---- 2. Three-layer evapotranspiration ----
            eu = torch.minimum(pe, WU)
            WU = WU - eu
            pe_rem = pe - eu

            wl_ratio = torch.clamp(WL / (WLM_val + eps), min=0.0, max=1.0)
            el = torch.minimum(pe_rem * wl_ratio, WL)
            WL = WL - el
            pe_rem = pe_rem - el

            ed = torch.minimum(pe_rem * params["C"], WD)
            WD = torch.clamp(WD - ed, min=0.0)

            W = WU + WL + WD

            # ---- 3. Runoff generation ----
            net_p = eu + el + ed  # total ET
            net_p = p_t - net_p
            net_p = torch.clamp(net_p, min=0.0)

            WMM = WM * (1.0 + params["B"])
            safe_w_ratio = torch.clamp(W / (WM + eps), min=0.0, max=1.0 - eps)
            A = WMM * (1.0 - (1.0 - safe_w_ratio) ** (1.0 / (1.0 + params["B"])))

            safe_ratio = torch.clamp((net_p + A) / (WMM + eps), max=1.0 - eps)
            R_sat = net_p - WM + W + WM * (1.0 - safe_ratio) ** (1.0 + params["B"])
            R_sat = torch.clamp(R_sat, min=0.0)

            R_full = net_p - (WM - W)
            R_full = torch.clamp(R_full, min=0.0)

            exceed = (net_p + A) >= WMM
            R = torch.where(exceed, R_full, R_sat)

            W = W + net_p - R
            W = torch.minimum(torch.clamp(W, min=0.0), WM)
            w_frac = torch.clamp(W / (WM + eps), max=1.0)
            WU = w_frac * WUM_val
            WL = w_frac * WLM_val
            WD = w_frac * ((WUM_val + WLM_val) * WDM_ratio_val)

            # ---- 4. Runoff separation ----
            RS_imp = IMP * R
            R_perv = FR * R

            S = S + R_perv
            RS_free = params["KSS"] * S
            RI_out = params["KI"] * S
            RG_out = params["KG"] * S
            S = torch.clamp(S - RS_free - RI_out - RG_out, min=0.0)

            # ---- 5. Flow routing ----
            QI_storage = QI_storage * params["CI"] + RI_out * (1.0 - params["CI"])
            QI = QI_storage * (1.0 - params["CI"])

            QG_storage = QG_storage * params["CG"] + RG_out * (1.0 - params["CG"])
            QG = QG_storage * (1.0 - params["CG"])

            RS_total = RS_imp + RS_free
            QS_buffer = torch.cat([RS_total.unsqueeze(1), QS_buffer[:, :-1]], dim=1)
            # Lag routing with fractional interpolation
            L_floor = L_float.long().clamp(0, self.max_lag - 1)
            L_ceil = (L_floor + 1).clamp(0, self.max_lag - 1)
            L_frac = (L_float - L_floor.float()).clamp(0.0, 1.0)

            QS_floor = QS_buffer[torch.arange(batch_size), L_floor]
            QS_ceil = QS_buffer[torch.arange(batch_size), L_ceil]
            QS_routed = (1.0 - L_frac) * QS_floor + L_frac * QS_ceil
            QS = QS_routed * params["CS"]

            flow = torch.clamp(QS + QI + QG, min=0.0)

            q_total[:, t, 0] = flow
            base_flow[:, t, 0] = QG
            wu_state[:, t, 0] = WU
            wl_state[:, t, 0] = WL
            s_state[:, t, 0] = S
            qi_state[:, t, 0] = QI_storage
            qg_state[:, t, 0] = QG_storage

        conceptual_state = torch.cat(
            [wu_state, wl_state, s_state, qi_state, qg_state], dim=-1
        )
        return {
            "conceptual_state": conceptual_state,
            "base_flow": base_flow,
            "conceptual_prediction": q_total,
        }

    # ------------------------------------------------------------------
    # PET inference from meteorological forcings
    # ------------------------------------------------------------------

ConceptualBranch = DifferentiableXAJConceptualBranch
