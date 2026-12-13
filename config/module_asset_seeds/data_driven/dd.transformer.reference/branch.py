import torch
import torch.nn as nn


class TransformerBranch(nn.Module):
    """Reusable Transformer encoder branch used by external hybrid renderers."""

    def __init__(self, input_size: int, hidden_size: int, initial_forget_bias: float | None = None):
        super().__init__()
        nhead = 4 if hidden_size % 4 == 0 else 1
        self.input_projection = nn.Linear(input_size, hidden_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=nhead,
            dim_feedforward=max(hidden_size * 2, 32),
            dropout=0.0,
            batch_first=False,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)

    def forward(self, sequence: torch.Tensor) -> dict[str, torch.Tensor]:
        encoded = self.encoder(self.input_projection(sequence))
        batch_encoded = encoded.transpose(0, 1)
        last_state = encoded[-1:].transpose(0, 1)
        return {
            "sequence_features": batch_encoded,
            "h_n": last_state,
            "c_n": last_state,
        }


DataDrivenBranch = TransformerBranch
