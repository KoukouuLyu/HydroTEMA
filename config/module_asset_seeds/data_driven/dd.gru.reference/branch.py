import torch
import torch.nn as nn


class GRUBranch(nn.Module):
    """Reusable GRU branch used by external hybrid renderers."""

    def __init__(self, input_size: int, hidden_size: int, initial_forget_bias: float | None = None):
        super().__init__()
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size)

    def forward(self, sequence: torch.Tensor) -> dict[str, torch.Tensor]:
        gru_output, h_n = self.gru(sequence)
        return {
            "sequence_features": gru_output.transpose(0, 1),
            "h_n": h_n.transpose(0, 1),
            "c_n": h_n.transpose(0, 1),
        }


DataDrivenBranch = GRUBranch
