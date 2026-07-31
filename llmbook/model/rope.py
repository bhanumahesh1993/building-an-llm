"""Rotary position embeddings, their long-context scalings, and NoPE.

Chapters 9 (Embeddings and Position) and 45 (Long-Context Models).

RoPE (Su et al., arXiv:2104.09864) rotates each adjacent pair of channels by
an angle proportional to the token's absolute position. The dot product of two
rotated vectors depends only on the *difference* of positions, so attention
sees relative position without a relative bias matrix.

Four scaling schemes are implemented, in increasing order of sophistication:

* ``none``   — no scaling.
* ``linear`` — position interpolation: divide positions by ``factor``.
* ``ntk``    — NTK-aware: raise the base ``theta`` instead, which stretches
               low frequencies more than high ones.
* ``yarn``   — YaRN (Peng et al., arXiv:2309.00071): interpolate only the
               frequency bands whose wavelength exceeds the original context,
               leave high-frequency bands alone, and rescale attention by a
               temperature that compensates for the longer context.

``nope=True`` skips positional encoding entirely. Kimi K3 uses NoPE on its
global attention layers because its linear-attention layers already carry
position; that specific claim is EXPERIMENTAL and single-source.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def _yarn_find_correction_dim(
    num_rotations: float, dim: int, base: float, original_ctx: int
) -> float:
    """The channel index whose RoPE wavelength completes ``num_rotations``."""
    return (dim * math.log(original_ctx / (num_rotations * 2 * math.pi))) / (
        2 * math.log(base)
    )


def _yarn_correction_range(
    low_rot: float,
    high_rot: float,
    dim: int,
    base: float,
    original_ctx: int,
) -> tuple[int, int]:
    low = math.floor(_yarn_find_correction_dim(low_rot, dim, base, original_ctx))
    high = math.ceil(_yarn_find_correction_dim(high_rot, dim, base, original_ctx))
    return max(low, 0), min(high, dim - 1)


def _yarn_linear_ramp(low: float, high: float, dim: int) -> Tensor:
    if low == high:
        high += 1e-3
    ramp = (torch.arange(dim, dtype=torch.float32) - low) / (high - low)
    return ramp.clamp(0.0, 1.0)


def compute_inv_freq(
    head_dim: int,
    theta: float = 10_000.0,
    scaling: str = "none",
    factor: float = 1.0,
    original_ctx: int | None = None,
    *,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    device: torch.device | None = None,
) -> tuple[Tensor, float]:
    """Return ``(inv_freq, attention_scale)`` for the requested scheme.

    ``attention_scale`` is 1.0 for everything except YaRN, which multiplies
    the attention logits by a temperature to keep entropy stable as the
    context grows.
    """
    half = head_dim // 2
    idx = torch.arange(0, half, dtype=torch.float32, device=device)

    if scaling == "ntk":
        # Raise the base so the longest wavelength stretches by `factor`.
        theta = theta * (factor ** (head_dim / (head_dim - 2)))

    inv_freq = 1.0 / (theta ** (2 * idx / head_dim))
    attn_scale = 1.0

    if scaling == "linear":
        inv_freq = inv_freq / factor
    elif scaling == "yarn":
        if original_ctx is None:
            raise ValueError("yarn scaling needs rope_original_block_size")
        low, high = _yarn_correction_range(
            beta_fast, beta_slow, head_dim, theta, original_ctx
        )
        # `_yarn_linear_ramp` is 0 at and below `low` (the fast, local
        # channels -- short wavelength, many rotations per context) and 1
        # at and above `high` (the slow, global channels -- long wavelength,
        # few rotations). Fast channels must be left alone and slow ones
        # interpolated fully, so `ramp` -- not `1 - ramp` -- is the weight on
        # `interpolated`. Getting this backwards (as an earlier version of
        # this function did) silently interpolates exactly the channels YaRN
        # exists to protect: it degrades local relative-position resolution
        # while leaving the long-wavelength channels unextended, which is
        # the opposite of what the scaling is for.
        ramp = _yarn_linear_ramp(low, high, half).to(inv_freq.device)
        interpolated = inv_freq / factor
        inv_freq = interpolated * ramp + inv_freq * (1 - ramp)
        attn_scale = 0.1 * math.log(factor) + 1.0

    return inv_freq, attn_scale


class RotaryEmbedding(nn.Module):
    """Cached cos/sin tables for RoPE.

    The tables are registered as non-persistent buffers: they are derived from
    the config, so writing them into every checkpoint would be waste, and a
    checkpoint trained at one context could otherwise resurrect a stale table.
    """

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        theta: float = 10_000.0,
        scaling: str = "none",
        factor: float = 1.0,
        original_ctx: int | None = None,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE needs an even head_dim, got {head_dim}")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.scaling = scaling
        self.factor = factor
        self.original_ctx = original_ctx

        inv_freq, attn_scale = compute_inv_freq(
            head_dim, theta, scaling, factor, original_ctx
        )
        self.attention_scale = attn_scale
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        cos, sin = self._build_tables(max_seq_len, inv_freq)
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    @staticmethod
    def _build_tables(seq_len: int, inv_freq: Tensor) -> tuple[Tensor, Tensor]:
        t = torch.arange(seq_len, dtype=torch.float32, device=inv_freq.device)
        freqs = torch.outer(t, inv_freq)  # (T, head_dim/2)
        return freqs.cos(), freqs.sin()

    def _maybe_grow(self, needed: int, device: torch.device) -> None:
        if needed <= self.cos_cached.shape[0] and self.cos_cached.device == device:
            return
        new_len = max(needed, self.cos_cached.shape[0] * 2)
        cos, sin = self._build_tables(new_len, self.inv_freq.to(device))
        self.cos_cached = cos
        self.sin_cached = sin
        self.max_seq_len = new_len

    def forward(
        self, seq_len: int, start_pos: int = 0, device: torch.device | None = None
    ) -> tuple[Tensor, Tensor]:
        """Return ``(cos, sin)`` of shape ``(seq_len, head_dim/2)``."""
        device = device or self.inv_freq.device
        self._maybe_grow(start_pos + seq_len, device)
        cos = self.cos_cached[start_pos : start_pos + seq_len]
        sin = self.sin_cached[start_pos : start_pos + seq_len]
        return cos.to(device), sin.to(device)

    def extra_repr(self) -> str:
        return (
            f"head_dim={self.head_dim}, theta={self.theta}, "
            f"scaling={self.scaling}, factor={self.factor}"
        )


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate ``x`` of shape ``(B, H, T, D)`` in adjacent channel pairs.

    The interleaved convention is used: channel ``2i`` and ``2i+1`` form the
    2D vector that gets rotated. This must match between training and
    inference or generation silently degrades — one of the more expensive
    single-line bugs in the field.
    """
    b, h, t, d = x.shape
    if cos.shape[0] != t:
        raise ValueError(f"rope table has {cos.shape[0]} positions, need {t}")
    # As in RMSNorm: only lift dtypes below float32. `.float()` would
    # downcast a float64 caller (gradcheck) to float32 and break it.
    compute_dtype = x.dtype if x.dtype in (torch.float32, torch.float64) else torch.float32
    x_pairs = x.to(compute_dtype).reshape(b, h, t, d // 2, 2)
    x0 = x_pairs[..., 0]
    x1 = x_pairs[..., 1]
    cos_b = cos.view(1, 1, t, d // 2)
    sin_b = sin.view(1, 1, t, d // 2)
    out0 = x0 * cos_b - x1 * sin_b
    out1 = x0 * sin_b + x1 * cos_b
    out = torch.stack((out0, out1), dim=-1).reshape(b, h, t, d)
    return out.type_as(x)


def apply_rope_qk(
    q: Tensor, k: Tensor, cos: Tensor, sin: Tensor
) -> tuple[Tensor, Tensor]:
    """Apply RoPE to queries and keys together, the usual call site."""
    return apply_rope(q, cos, sin), apply_rope(k, cos, sin)


def rope_or_identity(
    q: Tensor,
    k: Tensor,
    rope: RotaryEmbedding | None,
    start_pos: int = 0,
) -> tuple[Tensor, Tensor]:
    """Apply RoPE if configured, otherwise pass through (the NoPE path)."""
    if rope is None:
        return q, k
    cos, sin = rope(q.shape[-2], start_pos=start_pos, device=q.device)
    return apply_rope_qk(q, k, cos, sin)
