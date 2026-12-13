"""Graph-native forms of the frozen legacy formula-constraint computations."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn

from hydroautoscientist.experimentation.feature_aliases import resolve_feature
from hydroautoscientist.experimentation.physical_target_scaler import (
    require_physical_target_scaler,
)


PHYSICAL_TARGET_CONSTRAINTS = frozenset(
    {
        "water_balance_conservation",
        "water_balance_residual.storage_conservation",
        "baseflow_separation_recession",
        "momentum_conservation_kinematic_wave",
    }
)


class LegacyPhysicsConstraintNode(nn.Module):
    """Preserve the current renderer formulas as an explicit T1 graph node."""

    peak_quantile = 0.9
    peak_boost = 5.0

    def __init__(
        self,
        cfg: Any,
        constraint_name: str,
        prediction_domain: str = "standardized",
    ):
        super().__init__()
        self.constraint_name = str(constraint_name).strip() or "water_balance_conservation"
        self.prediction_domain = str(prediction_domain).strip().lower()
        if self.prediction_domain not in {"standardized", "physical"}:
            raise ValueError(
                f"Unsupported physics-constraint prediction domain {prediction_domain!r}"
            )
        if self.constraint_name in PHYSICAL_TARGET_CONSTRAINTS:
            center, scale = require_physical_target_scaler(cfg)
            self.register_buffer(
                "_physics_target_center",
                torch.tensor(center, dtype=torch.float32).view(1, 1, -1),
                persistent=False,
            )
            self.register_buffer(
                "_physics_target_scale",
                torch.tensor(scale, dtype=torch.float32).view(1, 1, -1),
                persistent=False,
            )
        if self.constraint_name == "water_balance_residual.storage_conservation":
            self.storage_change_head = nn.Linear(cfg.hidden_size, 1)
        elif self.constraint_name == "baseflow_separation_recession":
            self.baseflow_fraction_head = nn.Linear(cfg.hidden_size, 1)
            self.recession_k_raw = nn.Parameter(torch.tensor(0.0))
        elif self.constraint_name == "momentum_conservation_kinematic_wave":
            self.log_c0 = nn.Parameter(torch.tensor(0.0))

    def _physical_target(self, y_hat: torch.Tensor) -> torch.Tensor:
        if self.prediction_domain == "physical":
            return y_hat
        if y_hat.size(-1) != self._physics_target_center.size(-1):
            raise ValueError("Prediction width does not match physical target scaler")
        return y_hat * self._physics_target_scale + self._physics_target_center

    def forward(
        self,
        data: dict,
        y_hat: torch.Tensor,
        sequence_features: torch.Tensor,
    ) -> Dict[str, Any]:
        dispatch = {
            "water_balance_conservation": self._water_balance,
            "water_balance_residual.storage_conservation": self._storage_residual,
            "baseflow_separation_recession": self._baseflow,
            "momentum_conservation_kinematic_wave": self._momentum,
            "peak_flow_weighted_loss": self._peak_weighted,
        }
        function = dispatch.get(self.constraint_name, self._water_balance)
        return function(data, y_hat, sequence_features)

    def _water_balance(self, data, y_hat, sequence_features):
        dynamic = data["x_d"]
        precip = resolve_feature(dynamic, "prcp(mm/day)")
        tmax = resolve_feature(dynamic, "tmax(C)", reference=precip)
        tmin = resolve_feature(dynamic, "tmin(C)", reference=precip)
        srad = resolve_feature(dynamic, "srad(W/m2)", reference=precip)
        vp = resolve_feature(dynamic, "vp(Pa)", reference=precip)
        temp = 0.5 * (tmax + tmin)
        evap_proxy = torch.relu(0.0015 * srad + 0.04 * temp - 0.000001 * vp)
        runoff = torch.relu(self._physical_target(y_hat))
        residual = precip - evap_proxy - runoff
        penalty = residual.mean(dim=1, keepdim=True).pow(2).mean(
            dim=(1, 2), keepdim=True
        )
        return {"physics_penalty": penalty}

    def _storage_residual(self, data, y_hat, sequence_features):
        dynamic = data["x_d"]
        precip = resolve_feature(dynamic, "prcp(mm/day)")
        runoff = torch.relu(self._physical_target(y_hat))
        evap_proxy = 0.15 * torch.relu(precip)
        percolation = 0.1 * torch.relu(precip)
        storage_change = self.storage_change_head(sequence_features)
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
        penalty = residual.pow(2).mean(dim=(1, 2), keepdim=True)
        return {"physics_penalty": penalty, "residual_terms": residual_terms}

    def _baseflow(self, data, y_hat, sequence_features):
        batch, seq_len, _ = y_hat.shape
        recession_days = 2.0 + torch.sigmoid(self.recession_k_raw) * 118.0
        alpha = torch.exp(-1.0 / recession_days)
        runoff = torch.relu(self._physical_target(y_hat).squeeze(-1))
        baseflow_fraction = torch.sigmoid(
            self.baseflow_fraction_head(sequence_features).squeeze(-1)
        )
        baseflow = baseflow_fraction * runoff
        precip = resolve_feature(data["x_d"], "prcp(mm/day)")
        precip_s = torch.relu(precip.squeeze(-1))
        rain_scale = precip_s.mean(dim=1, keepdim=True).clamp(min=1e-3)
        dry_weight = torch.exp(-precip_s / rain_scale)
        if seq_len > 1:
            error = (baseflow[:, 1:] - baseflow[:, :-1] * alpha).pow(2)
            penalty = (dry_weight[:, 1:] * error).sum(
                dim=1, keepdim=True
            ) / dry_weight[:, 1:].sum(dim=1, keepdim=True).clamp(min=1.0)
        else:
            penalty = runoff.new_zeros(batch, 1)
        return {
            "physics_penalty": penalty,
            "base_flow": baseflow.unsqueeze(-1),
            "recession_constant_days": recession_days.reshape(1),
        }

    def _momentum(self, data, y_hat, sequence_features):
        batch, seq_len, _ = y_hat.shape
        runoff = torch.relu(self._physical_target(y_hat).squeeze(-1))
        if seq_len > 1:
            temporal = runoff[:, 1:] - runoff[:, :-1]
        else:
            temporal = runoff.new_zeros(batch, 1)
        c0 = torch.sigmoid(self.log_c0) * 4.5 + 0.5
        mean_flow = runoff.mean(dim=1, keepdim=True).clamp(min=1e-6)
        celerity = c0 * mean_flow.pow(0.4)
        if seq_len > 1:
            spatial = -runoff[:, :-1] / 10.0
        else:
            spatial = runoff.new_zeros(batch, 1)
        momentum = temporal + celerity.expand(-1, spatial.size(1)) * spatial
        precip = resolve_feature(data["x_d"], "prcp(mm/day)").squeeze(-1)
        precip_steps = precip[:, :-1] if seq_len > 1 else precip[:, :1]
        p_max = precip.max(dim=1, keepdim=True)[0].clamp(min=1e-6)
        weight = torch.clamp(1.0 - precip_steps / p_max, min=0.1, max=1.0)
        penalty = (weight * momentum.pow(2)).mean(dim=1, keepdim=True).clamp(min=0.0)
        return {
            "physics_penalty": penalty,
            "residual_terms": {
                "flow_temporal_gradient": temporal,
                "flow_spatial_gradient_proxy": spatial,
                "wave_celerity_estimate": celerity,
                "precipitation_intensity": precip_steps,
                "momentum_proxy_residual": momentum,
            },
        }

    def _peak_weighted(self, data, y_hat, sequence_features):
        batch = y_hat.shape[0]
        if "y" not in data:
            return {"physics_penalty": y_hat.new_zeros(batch, 1)}
        observed = data["y"].float().squeeze(-1)
        predicted = y_hat.squeeze(-1)
        valid = torch.isfinite(observed)
        safe = torch.where(valid, observed, torch.zeros_like(observed))
        threshold = torch.quantile(safe, q=self.peak_quantile, dim=1, keepdim=True)
        peak_mask = (safe >= threshold).float() * valid.float()
        weight = 1.0 + self.peak_boost * peak_mask
        error = torch.where(valid, (predicted - safe).pow(2), torch.zeros_like(predicted))
        valid_count = valid.sum(dim=1, keepdim=True).clamp(min=1.0)
        return {"physics_penalty": (weight * error).sum(dim=1, keepdim=True) / valid_count}
