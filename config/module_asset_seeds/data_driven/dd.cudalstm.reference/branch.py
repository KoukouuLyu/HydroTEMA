import torch
import torch.nn as nn


class CudaLSTMBranch(nn.Module):
    """Reusable LSTM branch used by external hybrid renderers."""

    def __init__(self, input_size: int, hidden_size: int, initial_forget_bias: float | None = None):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size)
        if initial_forget_bias is not None:
            self.lstm.bias_hh_l0.data[hidden_size:2 * hidden_size] = initial_forget_bias

    def forward(self, sequence: torch.Tensor) -> dict[str, torch.Tensor]:
        lstm_output, (h_n, c_n) = self.lstm(sequence)
        return {
            "sequence_features": lstm_output.transpose(0, 1),
            "h_n": h_n.transpose(0, 1),
            "c_n": c_n.transpose(0, 1),
        }


DataDrivenBranch = CudaLSTMBranch
