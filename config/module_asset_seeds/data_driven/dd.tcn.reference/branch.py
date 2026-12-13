import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalTCNBlock(nn.Module):
    """Causal temporal convolution block for sequence-first NH inputs."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()
        self.trim = padding

    def _chomp(self, x: torch.Tensor) -> torch.Tensor:
        if self.trim == 0:
            return x
        return x[..., :-self.trim]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.projection(x)
        out = self._chomp(self.conv1(x))
        out = self.dropout(F.relu(out))
        out = self._chomp(self.conv2(out))
        out = self.dropout(F.relu(out))
        return out + residual


class TCNBranch(nn.Module):
    """Reusable TCN branch used by external hybrid renderers.

    The branch receives NH sequence-first tensors [seq, batch, features] and
    returns batch-first sequence features [batch, seq, hidden].
    """

    def __init__(self, input_size: int, hidden_size: int, initial_forget_bias: float | None = None):
        super().__init__()
        self.input_projection = nn.Linear(input_size, hidden_size)
        self.blocks = nn.Sequential(
            CausalTCNBlock(hidden_size, hidden_size, kernel_size=3, dilation=1, dropout=0.0),
            CausalTCNBlock(hidden_size, hidden_size, kernel_size=3, dilation=2, dropout=0.0),
            CausalTCNBlock(hidden_size, hidden_size, kernel_size=3, dilation=4, dropout=0.0),
        )

    def forward(self, sequence: torch.Tensor) -> dict[str, torch.Tensor]:
        projected = self.input_projection(sequence).transpose(0, 1)
        channels = projected.transpose(1, 2)
        features = self.blocks(channels).transpose(1, 2)
        last_state = features[:, -1:, :]
        return {
            "sequence_features": features,
            "h_n": last_state,
            "c_n": last_state,
        }


DataDrivenBranch = TCNBranch
