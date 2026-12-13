import torch
import torch.nn as nn


class _DynamicGates(nn.Module):
    """Dynamic gate parameters mirroring NeuralHydrology's EALSTM.

    The input gate is modulated by the static vector (computed once per
    forward); forget, cell-update and output gates come from the dynamic
    sequence, following Kratzert et al. (2019).
    """

    def __init__(self, input_size: int, hidden_size: int, initial_forget_bias: float | None = None):
        super().__init__()
        self.weight_ih = nn.Parameter(torch.empty(input_size, 3 * hidden_size))
        self.weight_hh = nn.Parameter(torch.empty(hidden_size, 3 * hidden_size))
        self.bias = nn.Parameter(torch.empty(3 * hidden_size))
        self._reset_parameters(initial_forget_bias, hidden_size)

    def _reset_parameters(self, initial_forget_bias: float | None, hidden_size: int) -> None:
        nn.init.orthogonal_(self.weight_ih.data)
        eye = torch.eye(hidden_size).repeat(1, 3)
        self.weight_hh.data.copy_(eye)
        nn.init.constant_(self.bias.data, 0.0)
        if initial_forget_bias is not None:
            self.bias.data[:hidden_size] = float(initial_forget_bias)

    def forward(self, h: torch.Tensor, x_d: torch.Tensor) -> torch.Tensor:
        return h @ self.weight_hh + x_d @ self.weight_ih + self.bias


class EALSTMBranch(nn.Module):
    """Reusable entity-aware LSTM branch for the graph runtime.

    The static modulation vector is a learnable constant of width 1 (the
    graph carries no per-basin one-hot), which is information-neutral and
    equivalent to NeuralHydrology's single-basin x_one_hot convention.  The
    gate algebra matches the NH implementation exactly so the branch is a
    faithful graph-native EA-LSTM.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        initial_forget_bias: float | None = None,
        static_size: int = 0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        # static input gate width: 1 information-neutral constant when the
        # graph provides no static features (single-basin runs)
        self._static_width = max(1, int(static_size))
        self.input_gate = nn.Linear(self._static_width, hidden_size)
        self.dynamic_gates = _DynamicGates(
            input_size, hidden_size, initial_forget_bias=initial_forget_bias
        )
        self.static_proxy = nn.Parameter(torch.ones(1, self._static_width))

    def forward(self, sequence: torch.Tensor) -> dict[str, torch.Tensor]:
        # The input gate is computed once with the (learnable) static vector.
        i = torch.sigmoid(self.input_gate(self.static_proxy))
        batch_size = sequence.shape[1]
        h_t = sequence.new_zeros(batch_size, self.hidden_size)
        c_t = sequence.new_zeros(batch_size, self.hidden_size)
        h_n: list[torch.Tensor] = []
        c_n: list[torch.Tensor] = []
        for x_dt in sequence:
            # gates: [forget, output, cell-update] chunk order matches NH
            gates = self.dynamic_gates(h_t, x_dt)
            f, o, g = gates.chunk(3, 1)
            c_t = torch.sigmoid(f) * c_t + i * torch.tanh(g)
            h_t = torch.sigmoid(o) * torch.tanh(c_t)
            h_n.append(h_t)
            c_n.append(c_t)
        h_n_out = torch.stack(h_n, 0).transpose(0, 1)
        c_n_out = torch.stack(c_n, 0).transpose(0, 1)
        return {
            "sequence_features": h_n_out,
            "h_n": h_n_out,
            "c_n": c_n_out,
        }


DataDrivenBranch = EALSTMBranch
