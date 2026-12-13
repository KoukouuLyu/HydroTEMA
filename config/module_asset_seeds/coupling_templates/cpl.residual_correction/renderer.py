REQUIRES_DATA_DRIVEN = True
REQUIRES_CONCEPTUAL = True
REQUIRES_PHYSICS = False


def render_model(*, class_name, module_sources, module_specs, blueprint, model_name, architecture):
    data_branch = module_sources["selected_data_driven_module"]["branch.py"]
    conceptual_branch = module_sources["selected_conceptual_module"]["branch.py"]
    return f'''from typing import Dict

import torch
import torch.nn as nn

from neuralhydrology.modelzoo.basemodel import BaseModel
from neuralhydrology.modelzoo.head import get_head
from neuralhydrology.modelzoo.inputlayer import InputLayer
from neuralhydrology.utils.config import Config
from hydroautoscientist.experimentation.mechanism_participation import MechanismParticipationTracker

{data_branch}

{conceptual_branch}


class {class_name}(BaseModel):
    """Asset-assembled hybrid model using conceptual prediction plus residual correction."""

    module_parts = ["embedding_net", "data_branch", "conceptual_branch", "head"]

    def __init__(self, cfg: Config):
        super().__init__(cfg=cfg)
        self.embedding_net = InputLayer(cfg)
        self.data_branch = DataDrivenBranch(
            input_size=self.embedding_net.output_size,
            hidden_size=cfg.hidden_size,
            initial_forget_bias=cfg.initial_forget_bias,
        )
        self.conceptual_branch = ConceptualBranch()
        self.head = get_head(cfg=cfg, n_in=cfg.hidden_size, n_out=self.output_size)
        self.dropout = nn.Dropout(p=cfg.output_dropout)
        self._mechanism_participation = MechanismParticipationTracker(
            cfg,
            mechanism={(blueprint.get("conceptual_branch") or {}).get("model_type")!r},
            signal="conceptual_prediction",
        )

    def forward(self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        x_d = self.embedding_net(data)
        neural = self.data_branch(x_d)
        self._mechanism_participation.record_parameters(
            self.conceptual_branch.named_parameters()
        )
        conceptual = self.conceptual_branch(data)
        head_output = self.head(self.dropout(neural["sequence_features"]))
        residual = head_output["y_hat"]
        conceptual_prediction = self._mechanism_participation.record(
            conceptual["conceptual_prediction"]
        )
        y_hat = conceptual_prediction + residual
        return {{
            "y_hat": y_hat,
            "h_n": neural["h_n"],
            "c_n": neural["c_n"],
            "conceptual_state": conceptual["conceptual_state"],
            "base_flow": conceptual["base_flow"],
            "conceptual_prediction": conceptual_prediction,
        }}
'''
