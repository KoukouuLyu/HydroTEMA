"""Xinanjiang (XAJ) conceptual rainfall-runoff model branch.

The Xinanjiang model (also known as the XAJ model) was developed by Zhao
Renjun in the 1970s-80s for humid and semi-humid regions of China.  It is one
of the most widely used conceptual hydrological models in the world.

The model operates in four layers:
1. **PET adjustment**: potential evapotranspiration scaled by Kc.
2. **Evapotranspiration** (3-layer): upper (WU) → lower (WL) → deep (WD)
   tension water stores, each with a capacity threshold.
3. **Runoff generation** (saturation excess): a tension-water storage-capacity
   distribution curve (exponent B) controls the fraction of the basin that
   becomes saturated and produces runoff R.
4. **Runoff separation** (3-source): a free-water reservoir (SM) with its own
   distribution curve (exponent EX) partitions R into surface (RS),
   interflow (RI), and groundwater (RG) components via outflow coefficients.
5. **Flow routing**: surface runoff routed through a lag-and-route linear
   reservoir; interflow and groundwater each routed through single linear
   reservoirs — then summed to total flow.

Parameters (15):
  Kc        PET correction factor                          [0.5, 1.5]
  WUM       Upper tension water capacity (mm)              [5, 30]
  WLM       Lower tension water capacity (mm)              [60, 120]
  WDM_ratio Deep tension water capacity ratio of (WUM+WLM) [0.05, 0.35]
  B         Tension water storage distribution exponent    [0.1, 1.0]
  C         Deep evapotranspiration coefficient            [0.05, 0.25]
  SM        Free water storage capacity (mm)               [5, 60]
  EX        Free water distribution curve exponent         [0.5, 2.0]
  KI        Interflow outflow coefficient (1/day)          [0.1, 0.5]
  KG        Groundwater outflow coefficient (1/day)        [0.05, 0.35]
  CS        Surface water recession constant               [0.01, 0.8]
  CI        Interflow recession constant                   [0.5, 0.99]
  CG        Groundwater recession constant                 [0.9, 0.999]
  L         Surface routing lag (time steps)               [0, 10]

Architecture contract (ConceptualBranch):
- forward(self, data) reads named tensors from data["x_d"].
- Each forcing tensor is [batch, seq, 1].
- Returns {"conceptual_state", "base_flow", "conceptual_prediction"}.
- state_size = 5.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from hydroautoscientist.experimentation.feature_aliases import resolve_feature, resolve_pet
from hydroautoscientist.experimentation.mechanism_processes import xaj_tension_water_step


class _TimeParameterView:
    """Expose one time slice while retaining the full differentiable tensor."""

    def __init__(self, values: Dict[str, torch.Tensor]):
        self.values = values
        self.step = 0

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.values[name][:, self.step]


class XAJConceptualBranch(nn.Module):
    """Standard Xinanjiang (XAJ) conceptual branch with 15 parameters."""

    dynamic_parameter_names = (
        "Kc", "WUM", "WLM", "WDM_ratio", "B", "C", "SM", "EX",
        "KI", "KG", "CS", "CI", "CG", "L", "IMP",
    )
    dynamic_parameter_ranges = {
        "Kc": (0.5, 1.5), "WUM": (5.0, 30.0), "WLM": (60.0, 120.0),
        "WDM_ratio": (0.05, 0.35), "B": (0.1, 1.0), "C": (0.05, 0.25),
        "SM": (5.0, 60.0), "EX": (0.5, 2.0), "KI": (0.1, 0.5),
        "KG": (0.05, 0.35), "CS": (0.01, 0.8),
        "CI": (0.5, 0.99), "CG": (0.9, 0.999), "L": (0.0, 10.0),
        "IMP": (0.01, 0.10),
    }
    supports_dynamic_parameterization = True

    def __init__(self):
        super().__init__()
        # --- PET correction ---
        self.Kc_raw = nn.Parameter(torch.tensor(0.0))  # mapped to [0.5, 1.5]

        # --- Tension water capacities (mm) ---
        self.WUM_raw = nn.Parameter(torch.tensor(0.0))  # mapped to [5, 30]
        self.WLM_raw = nn.Parameter(torch.tensor(0.0))  # mapped to [60, 120]
        self.WDM_ratio_raw = nn.Parameter(torch.tensor(0.0))  # mapped to [0.05, 0.35]

        # --- Tension water distribution exponent ---
        self.B_raw = nn.Parameter(torch.tensor(0.0))  # mapped to [0.1, 1.0]

        # --- Deep evapotranspiration coefficient ---
        self.C_raw = nn.Parameter(torch.tensor(0.0))  # mapped to [0.05, 0.25]

        # --- Free water storage capacity (mm) ---
        self.SM_raw = nn.Parameter(torch.tensor(0.0))  # mapped to [5, 60]

        # --- Free water distribution exponent ---
        self.EX_raw = nn.Parameter(torch.tensor(0.0))  # mapped to [0.5, 2.0]

        # --- Outflow coefficients (1/day) ---
        self.KI_raw = nn.Parameter(torch.tensor(0.0))  # mapped to [0.1, 0.5]
        self.KG_raw = nn.Parameter(torch.tensor(0.0))  # mapped to [0.05, 0.35]
        # --- Recession constants ---
        self.CS_raw = nn.Parameter(torch.tensor(0.0))  # mapped to [0.01, 0.8]
        self.CI_raw = nn.Parameter(torch.tensor(0.0))  # mapped to [0.5, 0.99]
        self.CG_raw = nn.Parameter(torch.tensor(0.0))  # mapped to [0.9, 0.999]

        # --- Surface routing lag ---
        self.L_raw = nn.Parameter(torch.tensor(0.0))  # mapped to [0, 10]

        # --- Impervious fraction (small, fixed) ---
        # SCIENTIFIC_ASSUMPTION: a small impervious fraction (1-5 %) is typical
        # for humid basins.  We include a learnable fraction bounded in [0.01, 0.10].
        self.IMP_raw = nn.Parameter(torch.tensor(0.0))  # mapped to [0.01, 0.10]

        self.max_lag = 15  # max surface routing lag steps

    # ------------------------------------------------------------------
    # Parameter decoding (raw → physically valid ranges)
    # ------------------------------------------------------------------

    def _decode_params(
        self,
        batch_size: int,
        seq_len: int,
        dynamic_parameter_logits: Optional[torch.Tensor],
    ) -> tuple[_TimeParameterView, torch.Tensor]:
        """Map raw parameters to physically valid ranges."""
        static_values = {
            "Kc": torch.sigmoid(self.Kc_raw) * 1.0 + 0.5,                    # [0.5, 1.5]
            "WUM": torch.sigmoid(self.WUM_raw) * 25.0 + 5.0,                # [5, 30]
            "WLM": torch.sigmoid(self.WLM_raw) * 60.0 + 60.0,               # [60, 120]
            "WDM_ratio": torch.sigmoid(self.WDM_ratio_raw) * 0.30 + 0.05,   # [0.05, 0.35]
            "B": torch.sigmoid(self.B_raw) * 0.9 + 0.1,                     # [0.1, 1.0]
            "C": torch.sigmoid(self.C_raw) * 0.20 + 0.05,                   # [0.05, 0.25]
            "SM": torch.sigmoid(self.SM_raw) * 55.0 + 5.0,                  # [5, 60]
            "EX": torch.sigmoid(self.EX_raw) * 1.5 + 0.5,                   # [0.5, 2.0]
            "KI": torch.sigmoid(self.KI_raw) * 0.4 + 0.1,                   # [0.1, 0.5]
            "KG": torch.sigmoid(self.KG_raw) * 0.30 + 0.05,                 # [0.05, 0.35]
            "CS": torch.sigmoid(self.CS_raw) * 0.79 + 0.01,                 # [0.01, 0.8]
            "CI": torch.sigmoid(self.CI_raw) * 0.49 + 0.5,                  # [0.5, 0.99]
            "CG": torch.sigmoid(self.CG_raw) * 0.099 + 0.9,                 # [0.9, 0.999]
            "L": torch.sigmoid(self.L_raw) * 10.0,                          # [0, 10]
            "IMP": torch.sigmoid(self.IMP_raw) * 0.09 + 0.01,               # [0.01, 0.10]
        }
        if dynamic_parameter_logits is not None:
            expected = (batch_size, seq_len, len(self.dynamic_parameter_names))
            if tuple(dynamic_parameter_logits.shape) != expected:
                raise ValueError(f"XAJ dynamic_parameter_logits must have shape {expected}")
            values = {}
            for index, name in enumerate(self.dynamic_parameter_names):
                lower, upper = self.dynamic_parameter_ranges[name]
                values[name] = lower + torch.sigmoid(dynamic_parameter_logits[..., index]) * (
                    upper - lower
                )
        else:
            values = {
                name: value.reshape(1, 1).expand(batch_size, seq_len)
                for name, value in static_values.items()
            }
        tensor = torch.stack([values[name] for name in self.dynamic_parameter_names], dim=-1)
        return _TimeParameterView(values), tensor

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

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
        eps = torch.finfo(dtype).eps

        params, parameter_tensor = self._decode_params(
            batch_size, seq_len, dynamic_parameter_logits
        )

        # --- State initialisation ---
        WU = params["WUM"].clone()  # upper tension water (mm)
        WL = params["WLM"].clone() * 0.5  # lower tension water (~half full)
        WD = (params["WUM"] + params["WLM"]) * params["WDM_ratio"] * 0.3  # deep

        S = params["SM"] * 0.3  # free water storage (mm), starts low

        QI_storage = torch.zeros(batch_size, device=device, dtype=dtype)  # interflow (m³/s eq)
        QG_storage = torch.zeros(batch_size, device=device, dtype=dtype)  # groundwater
        QS_buffer = torch.zeros(batch_size, self.max_lag, device=device, dtype=dtype)

        # Output accumulators
        q_total = torch.zeros(batch_size, seq_len, 1, device=device, dtype=dtype)
        base_flow = torch.zeros_like(q_total)
        # States: WU, WL, S, QI_storage, QG_storage
        wu_state = torch.zeros_like(q_total)
        wl_state = torch.zeros_like(q_total)
        s_state = torch.zeros_like(q_total)
        qi_state = torch.zeros_like(q_total)
        qg_state = torch.zeros_like(q_total)

        for t in range(seq_len):
            params.step = t
            IMP = params["IMP"]
            FR = 1.0 - IMP
            L_float = params["L"].clamp(0, self.max_lag - 1)
            p_t = torch.clamp(precip[:, t], min=0.0)
            e_t = torch.clamp(pet[:, t], min=0.0)

            # PET, tension-water storage and saturation-excess runoff use the
            # exact same stateless core as cm.xaj_tension_water.reference.
            WU, WL, WD, R, _ = xaj_tension_water_step(
                WU,
                WL,
                WD,
                p_t,
                e_t,
                {
                    "Kc": params["Kc"],
                    "WUM": params["WUM"],
                    "WLM": params["WLM"],
                    "WDM_ratio": params["WDM_ratio"],
                    "B": params["B"],
                    "C": params["C"],
                },
            )
            # ---- 4. Runoff separation (3-source) ----
            # Impervious area: direct surface runoff
            RS_imp = IMP * R

            # Pervious area: standard XAJ free-water capacity distribution.
            SM = params["SM"]
            EX = params["EX"]
            R_perv = FR * R
            SMM = SM * (1.0 + EX)
            safe_s_ratio = torch.clamp(S / (SM + eps), min=0.0, max=1.0 - eps)
            AU = SMM * (1.0 - (1.0 - safe_s_ratio) ** (1.0 / (1.0 + EX)))
            free_ratio = torch.clamp((R_perv + AU) / (SMM + eps), max=1.0 - eps)
            RS_partial = R_perv - SM + S + SM * (1.0 - free_ratio) ** (1.0 + EX)
            RS_full = R_perv - (SM - S)
            RS_free = torch.where((R_perv + AU) >= SMM, RS_full, RS_partial)
            RS_free = torch.minimum(
                torch.clamp(RS_free, min=0.0),
                S + R_perv,
            )
            S = torch.minimum(
                torch.clamp(S + R_perv - RS_free, min=0.0),
                SM,
            )

            # Remaining free water drains to interflow and groundwater.
            RI_out = params["KI"] * S
            RG_out = params["KG"] * S
            S = torch.clamp(S - RI_out - RG_out, min=0.0)

            # ---- 5. Flow routing ----
            # Interflow: linear reservoir
            QI_storage = QI_storage * params["CI"] + RI_out * (1.0 - params["CI"])
            QI = QI_storage

            # Groundwater: linear reservoir
            QG_storage = QG_storage * params["CG"] + RG_out * (1.0 - params["CG"])
            QG = QG_storage

            # Surface runoff: lag-and-route (fractional interpolation,
            # differentiable — avoids .item() that would break gradients)
            RS_total = RS_imp + RS_free
            QS_buffer = torch.cat([RS_total.unsqueeze(1), QS_buffer[:, :-1]], dim=1)
            L_floor = L_float.long().clamp(0, self.max_lag - 1)
            L_ceil = (L_floor + 1).clamp(0, self.max_lag - 1)
            L_frac = (L_float - L_floor.float()).clamp(0.0, 1.0)
            QS_floor = QS_buffer[torch.arange(batch_size), L_floor]
            QS_ceil = QS_buffer[torch.arange(batch_size), L_ceil]
            QS_routed = (1.0 - L_frac) * QS_floor + L_frac * QS_ceil
            QS = QS_routed * params["CS"]

            # Total flow
            flow = torch.clamp(QS + QI + QG, min=0.0)

            q_total[:, t, 0] = flow
            base_flow[:, t, 0] = QG  # groundwater component as baseflow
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
            "conceptual_parameters": parameter_tensor,
        }

    # ------------------------------------------------------------------
    # PET inference from meteorological forcings (Hargreaves-style proxy)
    # ------------------------------------------------------------------

ConceptualBranch = XAJConceptualBranch
