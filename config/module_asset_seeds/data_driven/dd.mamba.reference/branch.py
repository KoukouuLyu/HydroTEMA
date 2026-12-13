import torch
import torch.nn as nn


class MambaBranch(nn.Module):
    """Reusable gated state-space-style branch used by external hybrid renderers."""

    def __init__(self, input_size: int, hidden_size: int, initial_forget_bias: float | None = None):
        super().__init__()
        self.input_projection = nn.Linear(input_size, hidden_size)
        self.gate = nn.Linear(hidden_size, hidden_size)
        self.depthwise = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=3,
            padding=2,
            groups=hidden_size,
        )
        self.output_projection = nn.Linear(hidden_size, hidden_size)

    def forward(self, sequence: torch.Tensor) -> dict[str, torch.Tensor]:
        projected = self.input_projection(sequence).transpose(0, 1)
        convolved = self.depthwise(projected.transpose(1, 2))[..., : projected.size(1)].transpose(1, 2)
        features = self.output_projection(convolved * torch.sigmoid(self.gate(projected)))
        last_state = features[:, -1:, :]
        return {
            "sequence_features": features,
            "h_n": last_state,
            "c_n": last_state,
        }


DataDrivenBranch = MambaBranch
