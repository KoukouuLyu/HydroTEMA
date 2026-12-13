"""Memory-efficient iTransformer branch for multivariate hydrology.

The iTransformer convention treats each input variable as one token and applies
self-attention across variables. The full temporal history is projected into
the token embedding; no [batch, variables, sequence, hidden] tensor is built.

Architecture contract:
- forward(sequence) receives NH sequence-first [seq, batch, features].
- sequence_features is returned batch-first [batch, seq, hidden].
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _clamp_dropout(dropout: float) -> float:
    return max(0.0, min(float(dropout or 0.0), 1.0))


class VariableAttention(nn.Module):
    """Multi-head self-attention across variable tokens [batch, vars, hidden]."""

    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_size = d_model // n_heads
        self.scale = math.sqrt(self.head_size)
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(_clamp_dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_vars, d_model = x.shape
        query = self.w_q(x).reshape(
            batch_size, n_vars, self.n_heads, self.head_size
        ).transpose(1, 2)
        key = self.w_k(x).reshape(
            batch_size, n_vars, self.n_heads, self.head_size
        ).transpose(1, 2)
        value = self.w_v(x).reshape(
            batch_size, n_vars, self.n_heads, self.head_size
        ).transpose(1, 2)

        weights = torch.matmul(query, key.transpose(-2, -1)) / self.scale
        weights = self.dropout(F.softmax(weights, dim=-1))
        attended = torch.matmul(weights, value)
        attended = attended.transpose(1, 2).contiguous().reshape(
            batch_size, n_vars, d_model
        )
        return self.out_proj(attended)


class iTransformerBlock(nn.Module):
    """Variable attention followed by a token-wise feed-forward network."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_ff: int | None = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        d_ff = d_ff or d_model * 4
        self.attn_norm = nn.LayerNorm(d_model)
        self.variable_attn = VariableAttention(d_model, n_heads, dropout)
        self.attn_dropout = nn.Dropout(_clamp_dropout(dropout))
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(_clamp_dropout(dropout)),
            nn.Linear(d_ff, d_model),
            nn.Dropout(_clamp_dropout(dropout)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn_dropout(self.variable_attn(self.attn_norm(x)))
        return x + self.ffn(self.ffn_norm(x))


class VariableEmbedding(nn.Module):
    """Project each variable's complete temporal history into one token."""

    def __init__(self, d_model: int, max_seq_len: int = 512):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.temporal_projection = nn.Linear(max_seq_len, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Convert [batch, variables, sequence] to [batch, variables, hidden]."""
        sequence_length = x.shape[-1]
        if sequence_length > self.max_seq_len:
            projected_history = F.interpolate(
                x,
                size=self.max_seq_len,
                mode="linear",
                align_corners=False,
            )
        elif sequence_length < self.max_seq_len:
            projected_history = F.pad(x, (0, self.max_seq_len - sequence_length))
        else:
            projected_history = x

        mean = projected_history.mean(dim=-1, keepdim=True)
        scale = projected_history.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-5)
        normalized = (projected_history - mean) / scale
        return self.norm(self.temporal_projection(normalized))


class iTransformerBranch(nn.Module):
    """Reusable iTransformer branch without sequence-by-hidden expansion."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        initial_forget_bias: Optional[float] = None,
    ):
        super().__init__()
        d_model = hidden_size
        n_heads = max(1, min(8, d_model // 32 if d_model >= 32 else 1))
        while d_model % n_heads != 0:
            n_heads -= 1

        self.variable_embedding = VariableEmbedding(d_model=d_model)
        self.blocks = nn.ModuleList(
            [
                iTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=max(d_model, d_model * 4),
                    dropout=0.1,
                )
                for _ in range(2)
            ]
        )
        self.local_projection = nn.Linear(input_size, hidden_size)
        self.context_projection = nn.Linear(d_model, hidden_size)

    def forward(self, sequence: torch.Tensor) -> dict[str, torch.Tensor]:
        """Process NH sequence-first input [seq, batch, input_size]."""
        batch_sequence = sequence.transpose(0, 1)
        variable_history = batch_sequence.transpose(1, 2)
        tokens = self.variable_embedding(variable_history)
        for block in self.blocks:
            tokens = block(tokens)

        scale = math.sqrt(max(1, batch_sequence.shape[-1]))
        token_context = torch.einsum(
            "bsf,bfd->bsd",
            batch_sequence,
            tokens,
        ) / scale
        sequence_features = (
            self.local_projection(batch_sequence)
            + self.context_projection(token_context)
        )

        last_state = sequence_features[:, -1:, :]
        return {
            "sequence_features": sequence_features,
            "h_n": last_state,
            "c_n": last_state,
        }


DataDrivenBranch = iTransformerBranch
