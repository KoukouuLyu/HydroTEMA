REQUIRES_DATA_DRIVEN = True
REQUIRES_CONCEPTUAL = False
REQUIRES_PHYSICS = True


def render_model(*, class_name, module_sources, module_specs, blueprint, model_name, architecture):
    data_branch = module_sources["selected_data_driven_module"]["branch.py"]
    physics_spec = module_sources.get("selected_physics_module", {}).get("spec.yaml", "")
    return f'''from typing import Dict

import torch
import torch.nn as nn

from neuralhydrology.modelzoo.basemodel import BaseModel
from neuralhydrology.modelzoo.head import get_head
from neuralhydrology.modelzoo.inputlayer import InputLayer
from neuralhydrology.utils.config import Config
from hydroautoscientist.experimentation.feature_aliases import resolve_feature
from hydroautoscientist.experimentation.physical_target_scaler import (
    PHYSICAL_TARGET_SEMANTICS_VERSION,
    require_physical_target_scaler,
)

{data_branch}


class {class_name}(BaseModel):
    """Asset-assembled physics-guided model with PDE residual coupling."""

    module_parts = ["embedding_net", "data_branch", "head"]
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
        target_center, target_scale = require_physical_target_scaler(cfg)
        self.register_buffer(
            "_physics_target_center",
            torch.tensor(target_center, dtype=torch.float32).view(1, 1, -1),
            persistent=False,
        )
        self.register_buffer(
            "_physics_target_scale",
            torch.tensor(target_scale, dtype=torch.float32).view(1, 1, -1),
            persistent=False,
        )

    def _physical_target(self, y_hat: torch.Tensor) -> torch.Tensor:
        """Invert NH target scaling only for the physical residual branch."""
        if y_hat.size(-1) != self._physics_target_center.size(-1):
            raise ValueError(
                "Prediction width does not match the configured physical target scaler"
            )
        return y_hat * self._physics_target_scale + self._physics_target_center

    def forward(self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        x_d = self.embedding_net(data)
        neural = self.data_branch(x_d)
        head_output = self.head(self.dropout(neural["sequence_features"]))
        y_hat = head_output["y_hat"]

        dynamic_data = data["x_d"]
        precip = resolve_feature(dynamic_data, "prcp(mm/day)")
        runoff = torch.relu(self._physical_target(y_hat))
        # SCIENTIFIC_ASSUMPTION: evap_proxy is a constrained placeholder term,
        # not a strict evapotranspiration process model.
        evap_proxy = 0.15 * torch.relu(precip)
        percolation = 0.1 * torch.relu(precip)
        soil_storage_change = runoff.new_zeros(runoff.shape)
        if runoff.size(1) > 1:
            soil_storage_change[:, 1:, :] = runoff[:, 1:, :] - runoff[:, :-1, :]

        residual_terms = {{
            "soil_storage_change": soil_storage_change,
            "storage_change": soil_storage_change,
            "precipitation": precip,
            "evapotranspiration_proxy": evap_proxy,
            "percolation": percolation,
            "routed_flow": runoff,
        }}
        storage_change = soil_storage_change
        residual = storage_change - (precip - evap_proxy - percolation - runoff)
        physics_penalty = residual.pow(2).mean(dim=(1, 2), keepdim=True)

        return {{
            "y_hat": y_hat,
            "h_n": neural.get("h_n"),
            "c_n": neural.get("c_n"),
            "physics_penalty": physics_penalty,
            "residual_terms": residual_terms,
                    }}



# Physics spec reference used for this adapter:
_PHYSICS_SPEC = """{physics_spec}"""
'''
