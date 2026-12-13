REQUIRES_DATA_DRIVEN = True
REQUIRES_CONCEPTUAL = True
REQUIRES_PHYSICS = False


def render_model(*, class_name, module_sources, module_specs, blueprint, model_name, architecture):
    data_branch = module_sources["selected_data_driven_module"]["branch.py"]
    conceptual_branch = module_sources["selected_conceptual_module"]["branch.py"]
    conceptual_state_size = int(
        ((module_specs.get("selected_conceptual_module") or {}).get("output_contract") or {}).get("state_size") or 4
    )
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
    """Asset-assembled hybrid model with differentiable conceptual embedding."""

    module_parts = ["embedding_net", "data_branch", "conceptual_branch", "conceptual_proj", "head"]

    def __init__(self, cfg: Config):
        super().__init__(cfg=cfg)
        self.embedding_net = InputLayer(cfg)
        self.data_branch = DataDrivenBranch(
            input_size=self.embedding_net.output_size,
            hidden_size=cfg.hidden_size,
            initial_forget_bias=getattr(cfg, "initial_forget_bias", None),
        )
        self.conceptual_branch = ConceptualBranch()
        self.conceptual_proj = nn.Linear({conceptual_state_size}, cfg.hidden_size)
        self.head = get_head(cfg=cfg, n_in=cfg.hidden_size * 2, n_out=self.output_size)
        self.dropout = nn.Dropout(p=cfg.output_dropout)
        self._mechanism_participation = MechanismParticipationTracker(
            cfg,
            mechanism={(blueprint.get("conceptual_branch") or {}).get("model_type")!r},
            signal="conceptual_state",
        )

    def forward(self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        x_d = self.embedding_net(data)
        neural = self.data_branch(x_d)
        self._mechanism_participation.record_parameters(
            self.conceptual_branch.named_parameters()
        )
        conceptual = self.conceptual_branch(data)
        conceptual_state = self._mechanism_participation.record(
            conceptual["conceptual_state"]
        )
        conceptual_embedding = torch.tanh(self.conceptual_proj(conceptual_state))

        fused = torch.cat(
            [neural["sequence_features"], conceptual_embedding],
            dim=-1,
        )
        head_output = self.head(self.dropout(fused))

        return {{
            "y_hat": head_output["y_hat"],
            "h_n": neural.get("h_n"),
            "c_n": neural.get("c_n"),
            "conceptual_state": conceptual_state,
            "base_flow": conceptual["base_flow"],
            "conceptual_prediction": conceptual["conceptual_prediction"],
        }}
'''
