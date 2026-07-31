"""Causal self-attention: MHA, GQA, and MLA.

Chapters 10 (Self-Attention from First Principles) and 35 (KV Caching).

Three implementations behind one interface, selected by
``GPTConfig.attn_impl``:

``mha``
    Multi-head attention as published (Vaswani et al., arXiv:1706.03762).
    ``n_head`` query heads, ``n_head`` KV heads.

``gqa``
    Grouped-query attention. ``n_kv_head`` KV heads shared across query heads
    in groups of ``n_head // n_kv_head``. The KV cache shrinks by that ratio,
    which is why every long-context model ships it. At ``n_kv_head == n_head``
    GQA is exactly MHA, and ``tests/test_attention.py`` asserts that.

``mla``
    Multi-head latent attention (DeepSeek-V2/V3, arXiv:2412.19437). K and V
    are projected down to a shared latent of width ``mla_kv_lora_rank`` and
    back up per head, so the cache stores the latent instead of full K and V.
    A small decoupled head carries RoPE, because you cannot rotate a
    compressed latent and still absorb the up-projection into the query.

The reference path is written out with explicit matmuls because the book
derives the scale factor rather than asserting it. ``use_flash`` switches to
``F.scaled_dot_product_attention``, which is the same mathematics with a
memory-efficient schedule (Dao et al., arXiv:2205.14135).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from llmbook.model.config import GPTConfig
from llmbook.model.kv_cache import KVCache
from llmbook.model.rope import RotaryEmbedding, apply_rope


def repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    """Expand ``(B, H_kv, T, D)`` to ``(B, H_kv * n_rep, T, D)``.

    ``expand`` rather than ``repeat`` would avoid the copy, but SDPA wants a
    contiguous tensor and the copy is cheaper than the fallback path.
    """
    if n_rep == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None].expand(b, h, n_rep, t, d).reshape(b, h * n_rep, t, d)


def causal_mask(
    q_len: int, kv_len: int, device: torch.device, dtype: torch.dtype
) -> Tensor:
    """Additive mask: 0 where attention is allowed, ``-inf`` where it is not.

    Query ``i`` sits at absolute position ``kv_len - q_len + i``, so during
    incremental decode (``q_len == 1``) the mask is all zeros — the single new
    token may attend to the entire cached prefix and to itself.
    """
    offset = kv_len - q_len
    q_idx = torch.arange(q_len, device=device).unsqueeze(1) + offset
    k_idx = torch.arange(kv_len, device=device).unsqueeze(0)
    allowed = k_idx <= q_idx
    mask = torch.zeros(q_len, kv_len, device=device, dtype=dtype)
    return mask.masked_fill(~allowed, torch.finfo(dtype).min)


def scaled_dot_product_attention_reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    scale: float | None = None,
    is_causal: bool = True,
    attn_mask: Tensor | None = None,
    dropout_p: float = 0.0,
) -> Tensor:
    """The textbook implementation, materializing the score matrix.

    Kept because Ch10 walks through it line by line, and because the flash
    path must be checkable against something.
    """
    d = q.shape[-1]
    scale = scale if scale is not None else 1.0 / math.sqrt(d)
    scores = (q @ k.transpose(-2, -1)) * scale
    if attn_mask is not None:
        scores = scores + attn_mask
    elif is_causal:
        scores = scores + causal_mask(
            q.shape[-2], k.shape[-2], q.device, scores.dtype
        )
    # Softmax in at least float32 for stability under autocast, same
    # reasoning as RMSNorm. `.float()` alone would downcast a float64
    # caller (gradcheck) to float32 and break it.
    softmax_dtype = scores.dtype if scores.dtype in (torch.float32, torch.float64) else torch.float32
    weights = torch.softmax(scores.to(softmax_dtype), dim=-1).type_as(scores)
    if dropout_p > 0.0:
        weights = F.dropout(weights, p=dropout_p)
    return weights @ v


class CausalSelfAttention(nn.Module):
    """MHA and GQA. ``n_kv_head == n_head`` gives plain MHA."""

    def __init__(self, config: GPTConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_head // self.n_kv_head
        self.dropout = config.dropout
        self.scale = 1.0 / math.sqrt(self.head_dim)

        d = config.n_embd
        self.q_proj = nn.Linear(d, self.n_head * self.head_dim, bias=config.bias)
        self.k_proj = nn.Linear(d, self.n_kv_head * self.head_dim, bias=config.bias)
        self.v_proj = nn.Linear(d, self.n_kv_head * self.head_dim, bias=config.bias)
        self.o_proj = nn.Linear(self.n_head * self.head_dim, d, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: Tensor,
        *,
        rope: RotaryEmbedding | None = None,
        cache: KVCache | None = None,
        start_pos: int = 0,
        attn_mask: Tensor | None = None,
        use_flash: bool | None = None,
    ) -> Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)

        if rope is not None:
            cos, sin = rope(t, start_pos=start_pos, device=x.device)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        if cache is not None:
            k, v = cache.update(self.layer_idx, k, v, start_pos)

        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        scale = self.scale
        if rope is not None and rope.attention_scale != 1.0:
            scale = scale * rope.attention_scale

        y = self._attend(q, k, v, scale, attn_mask, use_flash)
        y = y.transpose(1, 2).contiguous().view(b, t, self.n_head * self.head_dim)
        return self.resid_dropout(self.o_proj(y))

    def _attend(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        scale: float,
        attn_mask: Tensor | None,
        use_flash: bool | None,
    ) -> Tensor:
        flash = self.config.use_flash if use_flash is None else use_flash
        dropout_p = self.dropout if self.training else 0.0
        q_len, kv_len = q.shape[-2], k.shape[-2]
        if flash and hasattr(F, "scaled_dot_product_attention"):
            if attn_mask is not None:
                return F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, scale=scale
                )
            if q_len == kv_len:
                return F.scaled_dot_product_attention(
                    q, k, v, is_causal=True, dropout_p=dropout_p, scale=scale
                )
            # Decode step: SDPA's is_causal assumes a square matrix, which is
            # wrong once a cache is in play. Build the rectangular mask.
            mask = causal_mask(q_len, kv_len, q.device, q.dtype)
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=dropout_p, scale=scale
            )
        return scaled_dot_product_attention_reference(
            q,
            k,
            v,
            scale=scale,
            is_causal=attn_mask is None,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
        )


class MultiHeadLatentAttention(nn.Module):
    """MLA: compress K and V to a shared latent, keep RoPE on a small head.

    Cache accounting (Ch35): MHA stores ``2 * n_head * head_dim`` numbers per
    token per layer; MLA stores ``kv_lora_rank + rope_head_dim``. For the
    book's ``small`` config that is a 6-8x reduction, which is the entire
    reason DeepSeek built it.

    This implementation caches the *decompressed* K and V so it can share the
    ``KVCache`` type with the other paths. The weight-absorption trick that
    lets you cache only the latent is derived in the chapter and left as an
    exercise; caching the latent changes the memory story, not the numerics.
    """

    def __init__(self, config: GPTConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.head_dim = config.head_dim
        self.rope_dim = config.mla_rope_head_dim
        self.nope_dim = self.head_dim - self.rope_dim
        self.kv_rank = config.mla_kv_lora_rank
        self.q_rank = config.mla_q_lora_rank
        self.dropout = config.dropout
        self.scale = 1.0 / math.sqrt(self.head_dim)

        d = config.n_embd
        if self.q_rank:
            self.q_down = nn.Linear(d, self.q_rank, bias=False)
            self.q_norm = nn.LayerNorm(self.q_rank, elementwise_affine=False)
            self.q_up = nn.Linear(self.q_rank, self.n_head * self.head_dim, bias=False)
        else:
            self.q_down = None
            self.q_norm = None
            self.q_up = nn.Linear(d, self.n_head * self.head_dim, bias=False)

        self.kv_down = nn.Linear(d, self.kv_rank, bias=False)
        self.kv_norm = nn.LayerNorm(self.kv_rank, elementwise_affine=False)
        self.kv_up = nn.Linear(
            self.kv_rank, self.n_head * (self.nope_dim + self.head_dim), bias=False
        )
        # Decoupled RoPE key, shared across heads.
        self.k_rope = nn.Linear(d, self.rope_dim, bias=False)
        self.o_proj = nn.Linear(self.n_head * self.head_dim, d, bias=False)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: Tensor,
        *,
        rope: RotaryEmbedding | None = None,
        cache: KVCache | None = None,
        start_pos: int = 0,
        attn_mask: Tensor | None = None,
        use_flash: bool | None = None,
    ) -> Tensor:
        b, t, _ = x.shape
        h, hd = self.n_head, self.head_dim

        q = self.q_down(x) if self.q_down is not None else x
        if self.q_norm is not None:
            q = self.q_norm(q)
        q = self.q_up(q).view(b, t, h, hd).transpose(1, 2)
        q_nope, q_rope = q.split([self.nope_dim, self.rope_dim], dim=-1)

        latent = self.kv_norm(self.kv_down(x))
        kv = self.kv_up(latent).view(b, t, h, self.nope_dim + hd).transpose(1, 2)
        k_nope, v = kv.split([self.nope_dim, hd], dim=-1)
        k_rope = self.k_rope(x).view(b, t, 1, self.rope_dim).transpose(1, 2)

        if rope is not None:
            cos, sin = rope(t, start_pos=start_pos, device=x.device)
            q_rope = apply_rope(q_rope, cos, sin)
            k_rope = apply_rope(k_rope, cos, sin)

        k = torch.cat([k_nope, k_rope.expand(b, h, t, self.rope_dim)], dim=-1)
        q = torch.cat([q_nope, q_rope], dim=-1)

        if cache is not None:
            k, v = cache.update(self.layer_idx, k, v, start_pos)

        dropout_p = self.dropout if self.training else 0.0
        flash = self.config.use_flash if use_flash is None else use_flash
        q_len, kv_len = q.shape[-2], k.shape[-2]
        if flash and attn_mask is None and q_len == kv_len:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=dropout_p, scale=self.scale
            )
        else:
            mask = (
                attn_mask
                if attn_mask is not None
                else causal_mask(q_len, kv_len, q.device, q.dtype)
            )
            y = scaled_dot_product_attention_reference(
                q, k, v, scale=self.scale, attn_mask=mask, dropout_p=dropout_p
            )
        y = y.transpose(1, 2).contiguous().view(b, t, h * hd)
        return self.resid_dropout(self.o_proj(y))


def build_attention(config: GPTConfig, layer_idx: int = 0) -> nn.Module:
    """Attention factory. The block never branches on ``attn_impl`` itself."""
    if config.attn_impl in ("mha", "gqa"):
        return CausalSelfAttention(config, layer_idx)
    if config.attn_impl == "mla":
        return MultiHeadLatentAttention(config, layer_idx)
    raise ValueError(f"unknown attn_impl {config.attn_impl!r}")
