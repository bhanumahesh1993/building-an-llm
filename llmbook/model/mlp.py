"""Feed-forward networks: GELU and SwiGLU.

Chapter 11 (Transformer Blocks).

The FFN holds roughly two thirds of a dense transformer's parameters and is
where most of its factual memory lives. Two variants:

``gelu``
    ``W2(GELU(W1 x))`` — the original, two matrices, hidden width ``4d``.

``swiglu``
    ``W2(SiLU(W1 x) * W3 x)`` — a gated linear unit (Shazeer,
    arXiv:2002.05202), three matrices. The hidden width is shrunk to ``2/3``
    of the equivalent GELU width so that parameter count stays put; that
    correction lives in ``GPTConfig.hidden_dim``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from llmbook.model.config import GPTConfig


class MLP(nn.Module):
    """Two-matrix GELU feed-forward network."""

    def __init__(self, config: GPTConfig, hidden_dim: int | None = None) -> None:
        super().__init__()
        d = config.n_embd
        hidden = hidden_dim if hidden_dim is not None else config.hidden_dim
        self.up_proj = nn.Linear(d, hidden, bias=config.bias)
        self.down_proj = nn.Linear(hidden, d, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.down_proj(F.gelu(self.up_proj(x), approximate="tanh")))


class SwiGLU(nn.Module):
    """Gated feed-forward network with a SiLU gate."""

    def __init__(self, config: GPTConfig, hidden_dim: int | None = None) -> None:
        super().__init__()
        d = config.n_embd
        hidden = hidden_dim if hidden_dim is not None else config.hidden_dim
        self.gate_proj = nn.Linear(d, hidden, bias=config.bias)
        self.up_proj = nn.Linear(d, hidden, bias=config.bias)
        self.down_proj = nn.Linear(hidden, d, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(
            self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        )


class SiTUGLU(nn.Module):
    """Sigmoid-Tanh-Unit GLU, soft-capping both branches. **EXPERIMENTAL**.

    Reported by the Kimi K3 technical report (arXiv:2607.24653) as a way to
    bound activation outliers, which is what makes low-precision quantization
    hard. Both branches are squashed to a fixed range instead of being left
    unbounded as in SwiGLU:

    ``down( beta1 * tanh(gate / beta1) * beta2 * sigmoid(up / beta2) )``

    Single-source and unreplicated at accessible scale. Included so readers
    can measure the outlier claim themselves, not as a recommendation.
    """

    def __init__(
        self,
        config: GPTConfig,
        hidden_dim: int | None = None,
        beta1: float = 4.0,
        beta2: float = 25.0,
    ) -> None:
        super().__init__()
        d = config.n_embd
        hidden = hidden_dim if hidden_dim is not None else config.hidden_dim
        self.beta1 = beta1
        self.beta2 = beta2
        self.gate_proj = nn.Linear(d, hidden, bias=config.bias)
        self.up_proj = nn.Linear(d, hidden, bias=config.bias)
        self.down_proj = nn.Linear(hidden, d, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        gate = self.beta1 * torch.tanh(self.gate_proj(x) / self.beta1)
        up = self.beta2 * torch.sigmoid(self.up_proj(x) / self.beta2)
        return self.dropout(self.down_proj(gate * up))


def build_mlp(config: GPTConfig, hidden_dim: int | None = None) -> nn.Module:
    if config.mlp_impl == "swiglu":
        return SwiGLU(config, hidden_dim)
    if config.mlp_impl == "gelu":
        return MLP(config, hidden_dim)
    raise ValueError(f"unknown mlp_impl {config.mlp_impl!r}")
