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
from neuralhydrology.modelzoo.inputlayer import InputLayer
from neuralhydrology.utils.config import Config
from hydroautoscientist.experimentation.mechanism_participation import MechanismParticipationTracker

{data_branch}

{conceptual_branch}


class {class_name}(BaseModel):
    """Locally assembled hybrid with neural time-varying conceptual parameters."""

    module_parts = ["embedding_net", "data_branch", "parameter_head", "conceptual_branch"]

    def __init__(self, cfg: Config):
        super().__init__(cfg=cfg)
        if self.output_size != 1:
            raise ValueError("Dynamic conceptual parameterization currently requires one discharge target")
        self.embedding_net = InputLayer(cfg)
        self.data_branch = DataDrivenBranch(
            input_size=self.embedding_net.output_size,
            hidden_size=cfg.hidden_size,
            initial_forget_bias=getattr(cfg, "initial_forget_bias", None),
        )
        self.conceptual_branch = ConceptualBranch()
        parameter_names = getattr(self.conceptual_branch, "dynamic_parameter_names", ())
        if not getattr(self.conceptual_branch, "supports_dynamic_parameterization", False) or not parameter_names:
            raise ValueError(
                "Selected conceptual branch does not implement the dynamic-parameter protocol"
            )
        self.parameter_head = nn.Linear(cfg.hidden_size, len(parameter_names))
        self._mechanism_participation = MechanismParticipationTracker(
            cfg,
            mechanism="dynamic_parameterization",
            signal="conceptual_parameter_logits",
        )

    def forward(self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        embedded = self.embedding_net(data)
        neural = self.data_branch(embedded)
        self._mechanism_participation.record_parameters(
            self.parameter_head.named_parameters()
        )
        parameter_logits = self._mechanism_participation.record(
            self.parameter_head(neural["sequence_features"])
        )
        conceptual = self.conceptual_branch(
            data,
            dynamic_parameter_logits=parameter_logits,
        )
        conceptual_parameters = conceptual["conceptual_parameters"]
        return {{
            "y_hat": conceptual["conceptual_prediction"],
            "h_n": neural.get("h_n"),
            "c_n": neural.get("c_n"),
            "conceptual_state": conceptual["conceptual_state"],
            "base_flow": conceptual.get("base_flow"),
            "conceptual_prediction": conceptual["conceptual_prediction"],
            "conceptual_parameters": conceptual_parameters,
            "parameter_logits": parameter_logits,
        }}
'''
