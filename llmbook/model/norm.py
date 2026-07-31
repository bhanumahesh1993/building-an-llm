"""Normalization layers.

Chapter 11 (Transformer Blocks).

RMSNorm is LayerNorm with the mean subtraction removed. That single deletion
saves a reduction pass and, empirically, costs nothing in quality — which is
why essentially every model after Llama uses it.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class RMSNorm(nn.Module):
    """Root-mean-square normalization (Zhang & Sennrich, arXiv:1910.07467).

    ``y = x / sqrt(mean(x^2) + eps) * weight``

    The reduction runs in float32 even under autocast. Doing it in bf16 loses
    enough precision on the sum of squares to shift the loss curve, and it is
    cheap to avoid.
    """

    def __init__(self, dim: int, eps: float = 1e-5, bias: bool = False) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

    def _norm(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        # `.float()` would unconditionally *downcast* a float64 input to
        # float32, which is invisible in ordinary training (nothing runs
        # in float64) but silently breaks `torch.autograd.gradcheck`,
        # which needs the forward pass to actually run at the precision
        # its inputs are in. Only lift dtypes that are *below* float32;
        # leave float32 and float64 alone.
        compute_dtype = x.dtype if x.dtype in (torch.float32, torch.float64) else torch.float32
        out = self._norm(x.to(compute_dtype)).type_as(x) * self.weight
        if self.bias is not None:
            out = out + self.bias
        return out

    def extra_repr(self) -> str:
        return f"dim={tuple(self.weight.shape)[0]}, eps={self.eps}"


class LayerNorm(nn.Module):
    """LayerNorm with an optional bias.

    ``nn.LayerNorm`` cannot drop its bias, and bias-free norms are the norm in
    modern LLMs, so the repo carries its own two-line version.
    """

    def __init__(self, dim: int, eps: float = 1e-5, bias: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        return torch.nn.functional.layer_norm(
            x, self.weight.shape, self.weight, self.bias, self.eps
        )

    def extra_repr(self) -> str:
        return f"dim={tuple(self.weight.shape)[0]}, eps={self.eps}"


def build_norm(kind: str, dim: int, eps: float = 1e-5, bias: bool = False) -> nn.Module:
    """Factory used by the block so the choice stays in the config."""
    if kind == "rms":
        return RMSNorm(dim, eps=eps, bias=bias)
    if kind == "layer":
        return LayerNorm(dim, eps=eps, bias=bias)
    raise ValueError(f"unknown norm kind {kind!r}")
