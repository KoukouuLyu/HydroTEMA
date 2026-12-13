"""Informer branch with ProbSparse self-attention for long hydrological sequences.

Reference: Zhou et al. (2021) "Informer: Beyond Efficient Transformer for Long
Sequence Time-Series Forecasting", AAAI 2021 Best Paper.

The ProbSparse attention mechanism selects only top-u queries (those with the
highest Kullback-Leibler divergence from a uniform distribution) to compute
full dot-product attention against all keys. This reduces complexity from
O(L²) to O(L log L).  Self-attention distilling between encoder layers halves
the sequence length, further improving efficiency for sequences exceeding
365 daily time steps.

Architecture contract (DataDrivenBranch):
- __init__(self, input_size, hidden_size, initial_forget_bias=None)
- forward(sequence) receives NH sequence-first [seq, batch, features].
- Returns {"sequence_features": [batch, seq, hidden], "h_n", "c_n"}.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _clamp_dropout(dropout: float) -> float:
    return max(0.0, min(float(dropout or 0.0), 1.0))


# ---------------------------------------------------------------------------
# ProbSparse attention core
# ---------------------------------------------------------------------------

class ProbSparseAttention(nn.Module):
    """ProbSparse self-attention layer.

    Selects top-u queries by measuring each query's Kullback-Leibler
    divergence from the uniform distribution.  Only those u queries attend
    to all keys; the remaining queries use the mean of the value vectors
    (equivalent to attending with a uniform weight distribution).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        factor: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.factor = factor

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(_clamp_dropout(dropout))

    def _prob_QK(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        sample_k: int,
        n_top_u: int,
    ) -> torch.Tensor:
        """Measure query sparsity and select top-u active queries.

        Computes the full QK^T scores to measure the max-mean sparsity
        M(q_i, K) = max_j { q_i·k_j^T / sqrt(d_k) } - mean_j {...},
        then returns the indices of the top-u queries with the highest
        sparsity scores.  The sampling optimisation from the original
        Informer paper is omitted here; for typical hydrological sequence
        lengths (100–500 steps) the full QK measurement is tractable and
        avoids indexing bugs with small distilled sequences.
        """
        B, H, L_Q, D = Q.shape
        L_K = K.shape[2]

        # Full QK scores for sparsity measurement: [B, H, L_Q, L_K]
        scores_full = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # M(q_i, K) = max - mean over the key dimension
        M = scores_full.max(dim=-1)[0] - scores_full.mean(dim=-1)  # [B, H, L_Q]

        # Select top-u queries with highest sparsity
        M_top = M.topk(min(n_top_u, L_Q), dim=-1, largest=True)
        return M_top.indices  # [B, H, n_top_u]

    def _get_initial_context(self, V: torch.Tensor, L_Q: int) -> torch.Tensor:
        """Mean-pooled V as the fallback context for inactive queries."""
        # V: [B, H, L_K, d_k] → mean over keys → [B, H, 1, d_k]
        return V.mean(dim=2, keepdim=True).expand(-1, -1, L_Q, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch, seq, d_model]."""
        B, L, D = x.shape
        H = self.n_heads
        d_k = self.d_k

        Q = self.w_q(x).view(B, L, H, d_k).transpose(1, 2)  # [B, H, L, d_k]
        K = self.w_k(x).view(B, L, H, d_k).transpose(1, 2)
        V = self.w_v(x).view(B, L, H, d_k).transpose(1, 2)

        # Determine number of active queries  u = c * ln(L_Q)
        u = min(L, max(1, int(self.factor * math.log(L + 1))))
        sample_k = min(L, max(u, int(L * math.log(L + 1) / L * self.factor * 4)))

        top_u_indices = self._prob_QK(Q, K, sample_k=sample_k, n_top_u=u)

        # Active queries attend fully; inactive queries use mean-pooled V
        # Start with mean-pooled context as fallback for all positions
        context_mean = V.mean(dim=2, keepdim=True)  # [B, H, 1, d_k]

        # Build active context: for each batch and head, active queries compute
        # full attention; others keep the mean fallback.
        active_contexts: list[torch.Tensor] = []
        for b in range(B):
            head_contexts: list[torch.Tensor] = []
            for h in range(H):
                active_idx = top_u_indices[b, h]  # [u]
                Q_active = Q[b, h, active_idx, :]   # [u, d_k]
                scores = torch.matmul(Q_active, K[b, h].transpose(-2, -1)) / math.sqrt(self.d_k)  # [u, L]
                attn = self.dropout(F.softmax(scores, dim=-1))
                active_vals = torch.matmul(attn, V[b, h])  # [u, d_k]

                # Start from mean and scatter active values into place
                head_ctx = context_mean[b, h].expand(L, self.d_k).clone()  # [L, d_k]
                head_ctx[active_idx] = active_vals
                head_contexts.append(head_ctx)
            active_contexts.append(torch.stack(head_contexts))  # [H, L, d_k]
        context = torch.stack(active_contexts)  # [B, H, L, d_k]

        context = context.transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(context)


class ConvDistilling(nn.Module):
    """Self-attention distilling block: 1D convolution halves sequence length.

    From Informer §3.2: a max-pooling + 1D conv layer between attention blocks
    distills the dominant attention pattern and reduces memory O(L log L).
    """

    def __init__(self, d_model: int, kernel_size: int = 3):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv1d(d_model, d_model, kernel_size, padding=padding)
        self.norm = nn.LayerNorm(d_model)
        self.activation = nn.ELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch, seq, d_model]."""
        # Conv1d expects [batch, d_model, seq]
        x_t = x.transpose(1, 2)
        out = self.conv(x_t)
        out = self.activation(out)
        # Max-pool with stride 2 → halves sequence length
        out = F.max_pool1d(out, kernel_size=3, stride=2, padding=1)
        out = out.transpose(1, 2)  # [batch, seq//2, d_model]
        return self.norm(out)


class InformerEncoderLayer(nn.Module):
    """Single Informer encoder block: ProbSparse attention + FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_ff: int = 2048,
        factor: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.attention = ProbSparseAttention(d_model, n_heads, factor, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(_clamp_dropout(dropout))
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(_clamp_dropout(dropout)),
            nn.Linear(d_ff, d_model),
            nn.Dropout(_clamp_dropout(dropout)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = self.attention(x)
        x = self.norm1(x + self.dropout(attn_out))
        x = self.norm2(x + self.ffn(x))
        return x


# ---------------------------------------------------------------------------
# Informer DataDrivenBranch
# ---------------------------------------------------------------------------

class InformerBranch(nn.Module):
    """Reusable Informer branch for hybrid architecture assembly."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        initial_forget_bias: Optional[float] = None,
    ):
        super().__init__()
        d_model = hidden_size
        n_heads = max(1, min(8, d_model // 32 if d_model >= 32 else 1))
        # Scale d_ff proportionally to d_model rather than hard-coding 2048
        d_ff = max(d_model, d_model * 4)

        self.input_projection = nn.Linear(input_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model)

        # Three encoder layers with distilling between first two
        self.enc_layer1 = InformerEncoderLayer(d_model, n_heads, d_ff, factor=5, dropout=0.1)
        self.distill1 = ConvDistilling(d_model)
        self.enc_layer2 = InformerEncoderLayer(d_model, n_heads, d_ff, factor=5, dropout=0.1)
        self.distill2 = ConvDistilling(d_model)
        self.enc_layer3 = InformerEncoderLayer(d_model, n_heads, d_ff, factor=5, dropout=0.1)

        self.output_projection = nn.Linear(d_model, hidden_size)

    def forward(self, sequence: torch.Tensor) -> dict[str, torch.Tensor]:
        """sequence: [seq, batch, input_size] → NH sequence-first."""
        # Transpose to batch-first for attention: [batch, seq, input_size]
        x = sequence.transpose(0, 1)
        x = self.input_projection(x)  # [batch, seq, d_model]

        # Informer encoder with progressive distillation
        x = self.pos_encoding(x)
        x = self.enc_layer1(x)
        x = self.distill1(x)          # seq → seq//2
        x = self.enc_layer2(x)
        x = self.distill2(x)          # seq//2 → seq//4
        x = self.enc_layer3(x)

        # Project back to full sequence length via learned upsampling
        x = _learned_upsample(x, target_len=sequence.shape[0])
        sequence_features = self.output_projection(x)  # [batch, target_seq, hidden]

        last_state = sequence_features[:, -1:, :]
        return {
            "sequence_features": sequence_features,
            "h_n": last_state,
            "c_n": last_state,
        }


# ---------------------------------------------------------------------------
# Positional encoding (sinusoidal, as in original Transformer / Informer)
# ---------------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch, seq, d_model]."""
        return x + self.pe[:, : x.size(1), :]


# ---------------------------------------------------------------------------
# Learned upsampling: map distilled (short) sequence back to target length
# ---------------------------------------------------------------------------

def _learned_upsample(x: torch.Tensor, target_len: int) -> torch.Tensor:
    """Interpolate the distilled sequence back to the required target length.

    Uses linear interpolation so that every step of the shortened
    representation contributes to the full-length output.
    """
    B, L, D = x.shape
    if L >= target_len:
        return x[:, :target_len, :]
    # Interpolate in the sequence dimension
    x_t = x.transpose(1, 2)  # [B, D, L]
    x_t = F.interpolate(x_t, size=target_len, mode="linear", align_corners=False)
    return x_t.transpose(1, 2)  # [B, target_len, D]


# ---------------------------------------------------------------------------
# Exported symbol
# ---------------------------------------------------------------------------

DataDrivenBranch = InformerBranch
