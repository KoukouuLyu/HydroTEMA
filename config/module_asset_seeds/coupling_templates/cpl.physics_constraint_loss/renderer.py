REQUIRES_DATA_DRIVEN = True
REQUIRES_CONCEPTUAL = False
REQUIRES_PHYSICS = True


def _constraint_name(physics_spec: str) -> str:
    """Return the physics module's constraint name from its spec asset."""
    try:
        from ruamel.yaml import YAML

        spec = YAML(typ="safe").load(physics_spec) or {}
        return str(spec.get("constraint_name") or spec.get("equation_id") or "").strip().lower()
    except Exception:
        return ""


_WATER_BALANCE_PENALTY = '''        dynamic_data = data["x_d"]
        precip = resolve_feature(dynamic_data, "prcp(mm/day)")
        tmax = resolve_feature(dynamic_data, "tmax(C)", reference=precip)
        tmin = resolve_feature(dynamic_data, "tmin(C)", reference=precip)
        srad = resolve_feature(dynamic_data, "srad(W/m2)", reference=precip)
        vp = resolve_feature(dynamic_data, "vp(Pa)", reference=precip)

        temp = 0.5 * (tmax + tmin)
        # SCIENTIFIC_ASSUMPTION: evap_proxy is a simple meteorological proxy,
        # not a calibrated evapotranspiration equation.
        evap_proxy = torch.relu(0.0015 * srad + 0.04 * temp - 0.000001 * vp)
        runoff = torch.relu(self._physical_target(y_hat))
        residual = precip - evap_proxy - runoff
        # Without an explicit storage state, conservation is asserted only
        # over the complete sequence, where terminal storage change is assumed
        # small. It is not a pointwise daily water-balance equation.
        window_residual = residual.mean(dim=1, keepdim=True)
        physics_penalty = window_residual.pow(2).mean(dim=(1, 2), keepdim=True)'''

_WATER_BALANCE_STORAGE_RESIDUAL = '''        dynamic_data = data["x_d"]
        precip = resolve_feature(dynamic_data, "prcp(mm/day)")
        runoff = torch.relu(self._physical_target(y_hat))
        # SCIENTIFIC_ASSUMPTION: ET and percolation are lumped daily proxies.
        # Storage change comes from an independent neural head rather than a
        # finite difference of runoff, so the residual is not algebraically
        # constructed from the same quantity it is meant to check.
        evap_proxy = 0.15 * torch.relu(precip)
        percolation = 0.1 * torch.relu(precip)
        storage_change = self.storage_change_head(neural["sequence_features"])
        storage_change = storage_change * self._physics_target_scale

        residual_terms = {
            "soil_storage_change": storage_change,
            "storage_change": storage_change,
            "precipitation": precip,
            "evapotranspiration_proxy": evap_proxy,
            "percolation": percolation,
            "routed_flow": runoff,
        }
        residual = storage_change - (precip - evap_proxy - percolation - runoff)
        physics_penalty = residual.pow(2).mean(dim=(1, 2), keepdim=True)'''

_BASEFLOW_PENALTY = '''        # ---- Independently predicted baseflow recession ----
        # A separate neural head predicts the baseflow fraction. The physical
        # penalty then checks dry-period recession; it does not construct Qb
        # with the same recurrence that it is supposed to test.
        batch, seq_len, _ = y_hat.shape
        K = 2.0 + torch.sigmoid(self.recession_k_raw) * 118.0  # [2, 120] days
        alpha = torch.exp(-1.0 / K)

        runoff = torch.relu(self._physical_target(y_hat).squeeze(-1))  # [batch, seq]
        baseflow_fraction = torch.sigmoid(
            self.baseflow_fraction_head(neural["sequence_features"]).squeeze(-1)
        )
        baseflow = baseflow_fraction * runoff

        # Weight the recurrence only toward dry periods. The smooth weight
        # avoids a data-dependent hard threshold while keeping storm response
        # largely unconstrained.
        dynamic_data = data["x_d"]
        precip = resolve_feature(dynamic_data, "prcp(mm/day)")
        precip_s = torch.relu(precip.squeeze(-1))
        rain_scale = precip_s.mean(dim=1, keepdim=True).clamp(min=1e-3)
        dry_weight = torch.exp(-precip_s / rain_scale)
        if seq_len > 1:
            expected_recession = baseflow[:, :-1] * alpha
            recession_error = (baseflow[:, 1:] - expected_recession).pow(2)
            physics_penalty = (
                dry_weight[:, 1:] * recession_error
            ).sum(dim=1, keepdim=True) / dry_weight[:, 1:].sum(dim=1, keepdim=True).clamp(min=1.0)
        else:
            physics_penalty = runoff.new_zeros(batch, 1)'''

_MOMENTUM_PENALTY = '''        # ---- Temporal gradient ∂Q/∂t (forward difference) ----
        batch, seq_len, _ = y_hat.shape
        dt = 1.0  # daily time step
        runoff = torch.relu(self._physical_target(y_hat).squeeze(-1))  # [batch, seq]
        if seq_len > 1:
            dQ_dt = (runoff[:, 1:] - runoff[:, :-1]) / dt  # [batch, seq-1]
        else:
            dQ_dt = runoff.new_zeros(batch, 1)

        # ---- Spatial gradient proxy ∂Q/∂x ----
        # For a lumped catchment, ∂Q/∂x ≈ -Q / L with a fixed length scale
        # L ≈ 10 km as a conservative default.
        L = 10.0  # km (characteristic catchment length)
        c0 = torch.sigmoid(self.log_c0) * 4.5 + 0.5  # [0.5, 5.0]
        Q_mean = runoff.mean(dim=1, keepdim=True).clamp(min=1e-6)
        c = c0 * Q_mean.pow(0.4)  # Manning exponent 2/5 = 0.4
        if seq_len > 1:
            dQ_dx = -runoff[:, :-1] / L  # [batch, seq-1]
        else:
            dQ_dx = runoff.new_zeros(batch, 1)

        # ---- Momentum residual ----
        # ∂Q/∂t + c·∂Q/∂x ≈ 0  ⇒  penalty = MSE(∂Q/∂t + c·∂Q/∂x)
        c_for_steps = c.expand(-1, dQ_dx.size(1))
        momentum_residual = dQ_dt + c_for_steps * dQ_dx  # [batch, seq-1]
        residual_penalty = momentum_residual.pow(2)

        # ---- Precipitation-weighted relaxation ----
        dynamic_data = data["x_d"]
        precip = resolve_feature(dynamic_data, "prcp(mm/day)")
        precip_s = precip.squeeze(-1)
        if seq_len > 1:
            precip_for_steps = precip_s[:, :-1]
        else:
            precip_for_steps = precip_s[:, :1]
        p_max = precip_s.max(dim=1, keepdim=True)[0].clamp(min=1e-6)
        p_weight = torch.clamp(1.0 - precip_for_steps / p_max, min=0.1, max=1.0)
        residual_terms = {
            "flow_temporal_gradient": dQ_dt,
            "flow_spatial_gradient_proxy": dQ_dx,
            "wave_celerity_estimate": c,
            "precipitation_intensity": precip_for_steps,
            "momentum_proxy_residual": momentum_residual,
        }
        physics_penalty = (p_weight * residual_penalty).mean(dim=1, keepdim=True).clamp(min=0.0)'''

_PEAK_WEIGHTED_PENALTY = '''        batch, _, _ = y_hat.shape
        if "y" in data:
            y_obs = data["y"].float().squeeze(-1)  # [batch, seq]
            y_pred = y_hat.squeeze(-1)
            # Observation gaps are NaN in data["y"]; exclude them from the
            # quantile threshold, the peak mask and the error normalisation.
            valid = torch.isfinite(y_obs)
            y_safe = torch.where(valid, y_obs, torch.zeros_like(y_obs))
            threshold = torch.quantile(y_safe, q=self.peak_quantile, dim=1, keepdim=True)
            peak_mask = (y_safe >= threshold).float() * valid.float()
            weight = 1.0 + self.peak_boost * peak_mask
            error = torch.where(valid, (y_pred - y_safe).pow(2), torch.zeros_like(y_pred))
            valid_count = valid.sum(dim=1, keepdim=True).clamp(min=1.0)
            physics_penalty = (weight * error).sum(dim=1, keepdim=True) / valid_count
        else:
            physics_penalty = y_hat.new_zeros(batch, 1)'''

_PARAM_BLOCKS = {
    "water_balance_conservation": "",
    "water_balance_residual.storage_conservation": (
        "        # Independent daily storage-change estimate in target water units.\n"
        "        self.storage_change_head = nn.Linear(cfg.hidden_size, 1)"
    ),
    "baseflow_separation_recession": (
        "        # Independent baseflow fraction and bounded recession constant.\n"
        "        self.baseflow_fraction_head = nn.Linear(cfg.hidden_size, 1)\n"
        "        self.recession_k_raw = nn.Parameter(torch.tensor(0.0))"
    ),
    "momentum_conservation_kinematic_wave": (
        "        # Wave celerity coefficient c0 (dimensionless), mapped to "
        "[0.5, 5.0] via sigmoid.\n"
        "        self.log_c0 = nn.Parameter(torch.tensor(0.0))"
    ),
}

_PENALTY_BLOCKS = {
    "water_balance_conservation": _WATER_BALANCE_PENALTY,
    "water_balance_residual.storage_conservation": _WATER_BALANCE_STORAGE_RESIDUAL,
    "baseflow_separation_recession": _BASEFLOW_PENALTY,
    "momentum_conservation_kinematic_wave": _MOMENTUM_PENALTY,
    "peak_flow_weighted_loss": _PEAK_WEIGHTED_PENALTY,
}

_PHYSICAL_TARGET_CONSTRAINTS = {
    "water_balance_conservation",
    "water_balance_residual.storage_conservation",
    "baseflow_separation_recession",
    "momentum_conservation_kinematic_wave",
}

_TARGET_SCALER_INIT = '''        target_center, target_scale = require_physical_target_scaler(cfg)
        self.register_buffer(
            "_physics_target_center",
            torch.tensor(target_center, dtype=torch.float32).view(1, 1, -1),
            persistent=False,
        )
        self.register_buffer(
            "_physics_target_scale",
            torch.tensor(target_scale, dtype=torch.float32).view(1, 1, -1),
            persistent=False,
        )'''

_PHYSICAL_TARGET_METHOD = '''    def _physical_target(self, y_hat: torch.Tensor) -> torch.Tensor:
        """Invert NH target scaling only for the physical constraint branch."""
        if y_hat.size(-1) != self._physics_target_center.size(-1):
            raise ValueError(
                "Prediction width does not match the configured physical target scaler"
            )
        return y_hat * self._physics_target_scale + self._physics_target_center
'''

_CLASS_TEMPLATE = '''from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuralhydrology.modelzoo.basemodel import BaseModel
from neuralhydrology.modelzoo.head import get_head
from neuralhydrology.modelzoo.inputlayer import InputLayer
from neuralhydrology.utils.config import Config
from hydroautoscientist.experimentation.feature_aliases import resolve_feature
from hydroautoscientist.experimentation.mechanism_participation import MechanismParticipationTracker
from hydroautoscientist.experimentation.physical_target_scaler import (
    PHYSICAL_TARGET_SEMANTICS_VERSION,
    require_physical_target_scaler,
)

__DATA_BRANCH__


class __CLASS_NAME__(BaseModel):
    """Asset-assembled physics-guided model with a soft physics-constraint penalty.

    The penalty formula is selected by the physics module spec
    (``constraint_name``) and rendered into this shared coupling template:

    - water_balance_conservation: window-mean precipitation - ET proxy - runoff ≈ 0;
    - baseflow_separation_recession: independently predicted baseflow follows
      exponential recession with learnable K;
    - momentum_conservation_kinematic_wave: lumped routing-consistency proxy;
    - peak_flow_weighted_loss: upper-quantile weighted MSE on observed flow.
    """

    module_parts = ["embedding_net", "data_branch", "head"]

    # Peak-weighted constraint parameters (used only by the peak-weighted formula).
    peak_quantile = 0.9
    peak_boost = 5.0
    physical_target_semantics_version = PHYSICAL_TARGET_SEMANTICS_VERSION

    def __init__(self, cfg: Config):
        super().__init__(cfg=cfg)
        self.embedding_net = InputLayer(cfg)
        self.data_branch = DataDrivenBranch(
            input_size=self.embedding_net.output_size,
            hidden_size=cfg.hidden_size,
            initial_forget_bias=getattr(cfg, "initial_forget_bias", None),
        )
        self.dropout = nn.Dropout(p=cfg.output_dropout)
        self.head = get_head(cfg=cfg, n_in=cfg.hidden_size, n_out=self.output_size)
        self._mechanism_participation = MechanismParticipationTracker(
            cfg,
            mechanism=__MECHANISM_NAME__,
            signal="physics_penalty",
        )
__TARGET_SCALER_INIT__
__PARAM_BLOCK__

__PHYSICAL_TARGET_METHOD__
    def forward(self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        x_d = self.embedding_net(data)
        neural = self.data_branch(x_d)
        head_output = self.head(self.dropout(neural["sequence_features"]))
        y_hat = head_output["y_hat"]  # [batch, seq, 1]

__PENALTY_BLOCK__

        physics_penalty = self._mechanism_participation.record(physics_penalty)

        result = {
            "y_hat": y_hat,
            "h_n": neural.get("h_n"),
            "c_n": neural.get("c_n"),
            "physics_penalty": physics_penalty,
        }
__AUXILIARY_OUTPUTS__
        return result



# Physics spec reference used for this adapter:
_PHYSICS_SPEC = """__PHYSICS_SPEC__"""
'''


def render_model(*, class_name, module_sources, module_specs, blueprint, model_name, architecture):
    data_branch = module_sources["selected_data_driven_module"]["branch.py"]
    physics_spec = module_sources.get("selected_physics_module", {}).get("spec.yaml", "")
    constraint_name = _constraint_name(physics_spec)
    penalty_block = _PENALTY_BLOCKS.get(
        constraint_name,
        _PENALTY_BLOCKS["water_balance_conservation"],
    )
    code = _CLASS_TEMPLATE
    code = code.replace("__DATA_BRANCH__", data_branch)
    code = code.replace("__CLASS_NAME__", class_name)
    code = code.replace("__PARAM_BLOCK__", _PARAM_BLOCKS.get(constraint_name, ""))
    if constraint_name in _PHYSICAL_TARGET_CONSTRAINTS:
        code = code.replace("__TARGET_SCALER_INIT__", _TARGET_SCALER_INIT)
        code = code.replace("__PHYSICAL_TARGET_METHOD__", _PHYSICAL_TARGET_METHOD)
    else:
        code = code.replace("__TARGET_SCALER_INIT__", "")
        code = code.replace("__PHYSICAL_TARGET_METHOD__", "")
    code = code.replace("__PENALTY_BLOCK__", penalty_block)
    if constraint_name == "water_balance_residual.storage_conservation":
        code = code.replace(
            "__AUXILIARY_OUTPUTS__",
            '        result["residual_terms"] = residual_terms',
        )
    elif constraint_name == "momentum_conservation_kinematic_wave":
        code = code.replace(
            "__AUXILIARY_OUTPUTS__",
            '        result["residual_terms"] = residual_terms',
        )
    elif constraint_name == "baseflow_separation_recession":
        code = code.replace(
            "__AUXILIARY_OUTPUTS__",
            '        result["base_flow"] = baseflow.unsqueeze(-1)\n'
            '        result["recession_constant_days"] = K.reshape(1)',
        )
    else:
        code = code.replace("__AUXILIARY_OUTPUTS__", "")
    code = code.replace("__MECHANISM_NAME__", repr(constraint_name))
    code = code.replace("__PHYSICS_SPEC__", physics_spec)
    return code
