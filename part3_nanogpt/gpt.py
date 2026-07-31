"""A decoder-only GPT in one file, with no abstractions.

Every line the model executes is on this screen. There is no configuration
system, no registry, no dependency injection, and nothing is imported from
`llmbook`. That is the point: read this once, top to bottom, and you have read
a transformer.

`llmbook/model/` is this same model refactored into something installable,
configurable, and tested. The refactor comes *after* the manual implementation,
never before. When the packaged version confuses you, diff it against this file
-- the mechanism is identical, only the packaging differs.

Architecture, matching what the book teaches in Chapters 9 through 12:

    token embedding -> [ pre-norm block ] x n_layer -> RMSNorm -> lm_head

    block(x) = x + attn(rmsnorm(x))
               x + mlp(rmsnorm(x))

with rotary position embeddings, RMSNorm, SwiGLU, causal masking, and weight
tying between the embedding and the output head.

Run it:

    python part3_nanogpt/train_nanogpt.py

Referenced by Chapter 12 and the capstone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 256
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    mlp_ratio: float = 4.0
    rope_theta: float = 10_000.0
    dropout: float = 0.0

    @property
    def head_dim(self) -> int:
        assert self.n_embd % self.n_head == 0
        return self.n_embd // self.n_head


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """LayerNorm without the mean subtraction.

    LayerNorm centres and scales; RMSNorm only scales. Dropping the mean costs
    little in quality and saves a pass over the tensor, which is why every
    recent model uses it. See Chapter 11.
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        # rsqrt(mean(x^2)) in float32, because the mean of squares overflows
        # fp16 for perfectly ordinary activations.
        dtype = x.dtype
        x = x.float()
        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * norm).to(dtype) * self.weight


# ---------------------------------------------------------------------------
# Rotary position embeddings
# ---------------------------------------------------------------------------


def build_rope_cache(
    seq_len: int, head_dim: int, theta: float, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Precompute cos and sin for every position and frequency pair."""
    # Frequencies decay geometrically: early pairs rotate fast (fine position),
    # late pairs rotate slowly (coarse position).
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    )
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)  # (T, head_dim/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate consecutive dimension pairs by an angle set by position.

    Attention sees only dot products between queries and keys. Rotating both by
    an angle proportional to position makes their dot product depend on the
    *difference* of positions, which is how RoPE encodes relative distance
    without ever adding a position vector. See Chapter 9.
    """
    # x is (B, nh, T, hd). Split into even/odd halves of each pair.
    x1, x2 = x[..., 0::2], x[..., 1::2]  # each (B, nh, T, hd/2)
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    rx1 = x1 * cos - x2 * sin
    rx2 = x1 * sin + x2 * cos
    return torch.stack((rx1, rx2), dim=-1).flatten(-2)  # (B, nh, T, hd)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention. See Chapter 10."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        # One fused projection for Q, K, V is three matmuls' worth of work in
        # one call. Split after.
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        b, t, c = x.shape  # (B, T, C)
        q, k, v = self.qkv(x).split(c, dim=2)  # each (B, T, C)

        # (B, T, C) -> (B, nh, T, hd). The transpose is what puts heads on the
        # batch axis so the attention matmul is batched over them.
        q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos[:t], sin[:t])
        k = apply_rope(k, cos[:t], sin[:t])

        # is_causal applies the -inf upper-triangular mask *before* softmax,
        # which is the only correct place for it. Masking after softmax leaves
        # the future's probability mass already distributed. See Chapter 10.
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )  # (B, nh, T, hd)

        y = y.transpose(1, 2).contiguous().view(b, t, c)  # back to (B, T, C)
        return self.proj(y)


# ---------------------------------------------------------------------------
# Feed-forward
# ---------------------------------------------------------------------------


class SwiGLU(nn.Module):
    """Gated feed-forward network. See Chapter 11.

    A plain FFN is `W2(act(W1 x))`. SwiGLU splits the first projection into a
    value path and a gate path and multiplies them, which costs a third
    projection -- so the hidden width is scaled by 2/3 to keep the parameter
    count where a plain FFN would have put it.
    """

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        hidden = int(cfg.mlp_ratio * cfg.n_embd * 2 / 3)
        hidden = 64 * ((hidden + 63) // 64)  # round up for tensor-core shapes
        self.gate = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.up = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.down = nn.Linear(hidden, cfg.n_embd, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


# ---------------------------------------------------------------------------
# Block and model
# ---------------------------------------------------------------------------


class Block(nn.Module):
    """Pre-norm transformer block.

    Pre-norm means the normalization sits *inside* the residual branch, so the
    residual stream itself is never normalized and gradients reach layer 0
    unattenuated. That is why deep models converge with pre-norm and diverge
    with post-norm. See Chapter 11.
    """

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.n_embd)
        self.mlp = SwiGLU(cfg)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class GPT(nn.Module):
    """The whole model. See Chapter 12."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Weight tying: the embedding and the output head are the same matrix.
        # Saves vocab_size * n_embd parameters and usually helps quality.
        self.lm_head.weight = self.wte.weight

        cos, sin = build_rope_cache(
            cfg.block_size, cfg.head_dim, cfg.rope_theta, torch.device("cpu")
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Scale the residual-path output projections by 1/sqrt(2 * n_layer) so
        # the residual stream's variance does not grow with depth.
        scale = 1.0 / math.sqrt(2 * cfg.n_layer)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("down.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 * scale)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.wte.weight.numel()
        return n

    def forward(
        self, idx: Tensor, targets: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        b, t = idx.shape
        assert t <= self.cfg.block_size, f"sequence {t} > block {self.cfg.block_size}"

        x = self.wte(idx)  # (B, T) -> (B, T, C)
        cos = self.rope_cos.to(x.device)
        sin = self.rope_sin.to(x.device)
        for block in self.blocks:
            x = block(x, cos, sin)
        x = self.norm_f(x)
        logits = self.lm_head(x)  # (B, T, V)

        if targets is None:
            return logits, None
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1
        )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> Tensor:
        """Sample continuations. No KV cache -- that is Chapter 35."""
        for _ in range(max_new_tokens):
            # Crop to the context window; the model cannot see further back.
            idx_cond = idx[:, -self.cfg.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, 1)), dim=1)
        return idx
