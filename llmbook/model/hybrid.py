"""Hybrid stacks: cheap constant-state layers plus periodic full attention.

Chapter 49 (Emerging Architectures).

The result that matters in this area is not a new operator. Pure linear-cost
architectures lose exact retrieval from far back in the context, which is most
of what long context is for; pure full attention does not fit the memory
budget at long context. The pattern that wins is mixing them inside one model:
many layers with a fixed-size state, and a few full-attention layers that
restore exact lookup.

The cost consequence is arithmetic and it is the whole argument. In a 3-to-1
hybrid only one layer in four holds a growing KV cache, so Chapter 35's cache
formula runs over ``L / 4`` layers instead of ``L``. At a million tokens that
is the difference between a system you can serve and one you cannot, and it
costs nothing at short context where the cache was never the constraint.

Kimi K3's reported architecture is the concrete instance: three Kimi Delta
Attention layers followed by one gated multi-head latent attention layer,
repeated, with a final global MLA layer and NoPE throughout the global
attention (Kimi Team, arXiv:2607.24653; KDA is from "Kimi Linear",
arXiv:2510.26692). **EXPERIMENTAL** — a single team's self-reported
frontier-scale configuration, unreplicated at accessible scale. What is
checkable at any scale is the cache ratio, and
``tests/test_linear_attn.py::test_kv_cache_scales_with_ratio`` checks it.

The full-attention layers here are ``llmbook/model/attention.py``'s, unchanged,
so setting ``attn_impl="mla"`` gives the MLA path from Chapter 35 with no new
code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import Tensor, nn

from llmbook.model.attention import build_attention
from llmbook.model.config import GPTConfig
from llmbook.model.kv_cache import KVCache
from llmbook.model.linear_attn import GatedDeltaAttention, LinearAttentionConfig
from llmbook.model.mlp import build_mlp
from llmbook.model.norm import RMSNorm
from llmbook.model.rope import RotaryEmbedding

LayerKind = Literal["linear", "full"]


def layer_types(
    n_layer: int, period: int = 4, final_global: bool = True
) -> list[LayerKind]:
    """The layer kind at each depth for a ``(period - 1)``-to-1 hybrid.

    Every ``period``-th layer is full attention, counting from one, so a
    period of 4 gives three linear layers followed by one full layer. With
    ``final_global`` the last layer is forced to full attention, which is a
    no-op whenever ``n_layer`` is a multiple of ``period`` and is the K3
    report's trailing global layer otherwise.

    Args:
        n_layer: Depth of the stack.
        period: One full-attention layer per ``period`` layers. 1 means every
            layer is full attention, which reduces the hybrid to a plain
            transformer and is the right control for any experiment here.
        final_global: Force the last layer to full attention.
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    kinds: list[LayerKind] = [
        "full" if (i + 1) % period == 0 else "linear" for i in range(n_layer)
    ]
    if final_global and n_layer:
        kinds[-1] = "full"
    return kinds


@dataclass
class HybridConfig:
    """A hybrid stack, as a ratio specification over an existing model config.

    Attributes:
        model: The transformer config. Its ``attn_impl`` selects what the full
            layers are (``gqa``, ``mha``, or K3's ``mla``).
        period: One full-attention layer per ``period`` layers.
        final_global: Force a full-attention layer at the end of the stack.
        global_nope: Disable RoPE on the full-attention layers. K3's reported
            argument is that the linear layers carry position implicitly
            through their recurrence, so the global layers do not need it and
            context extends without RoPE rescaling. **EXPERIMENTAL**.
        linear: Shape and decay parameterization of the linear layers. Filled
            in from ``model`` when left at its default.
    """

    model: GPTConfig = field(default_factory=GPTConfig)
    period: int = 4
    final_global: bool = True
    global_nope: bool = True
    linear: LinearAttentionConfig | None = None

    def resolved_linear(self) -> LinearAttentionConfig:
        if self.linear is not None:
            return self.linear
        return LinearAttentionConfig(
            n_embd=self.model.n_embd,
            n_head=self.model.n_head,
            head_dim=self.model.head_dim,
            bias=self.model.bias,
        )

    def kinds(self) -> list[LayerKind]:
        return layer_types(self.model.n_layer, self.period, self.final_global)

    def n_full(self) -> int:
        return sum(1 for kind in self.kinds() if kind == "full")

    def kv_cache_bytes(
        self, seq_len: int, batch: int = 1, dtype_bytes: int = 2
    ) -> int:
        """Cache size for the hybrid, in bytes.

        Only the full-attention layers hold a cache that grows with ``T``.
        The linear layers hold a fixed ``(d_k, d_v)`` matrix per head, which
        does not appear here because it does not scale with the sequence and
        is therefore not what the long-context budget is spent on;
        ``state_bytes`` on the layer reports it.
        """
        per_layer = self.model.kv_cache_bytes(
            seq_len, batch=batch, dtype_bytes=dtype_bytes
        ) // max(self.model.n_layer, 1)
        return per_layer * self.n_full()


class HybridBlock(nn.Module):
    """One layer of the stack: linear-attention or full attention, plus FFN.

    Args:
        config: The hybrid config.
        layer_idx: Depth of this layer.
        cache_idx: Index into the KV cache, or ``-1`` for a linear layer. The
            cache is allocated with one slot per *full* layer, not one per
            layer, because allocating slots a linear layer will never write is
            how a hybrid quietly ends up with a full-attention memory profile.
    """

    def __init__(
        self, config: HybridConfig, layer_idx: int, cache_idx: int
    ) -> None:
        super().__init__()
        model = config.model
        self.layer_idx = layer_idx
        self.cache_idx = cache_idx
        self.kind: LayerKind = "full" if cache_idx >= 0 else "linear"
        self.attn_norm = RMSNorm(model.n_embd, eps=model.norm_eps, bias=model.bias)
        if self.kind == "full":
            self.attn: nn.Module = build_attention(model, cache_idx)
        else:
            self.attn = GatedDeltaAttention(config.resolved_linear())
        self.mlp_norm = RMSNorm(model.n_embd, eps=model.norm_eps, bias=model.bias)
        self.mlp = build_mlp(model)

    def forward(
        self,
        x: Tensor,
        *,
        rope: RotaryEmbedding | None = None,
        cache: KVCache | None = None,
        start_pos: int = 0,
    ) -> Tensor:
        normed = self.attn_norm(x)                   # (B, T, C)
        if self.kind == "full":
            x = x + self.attn(
                normed, rope=rope, cache=cache, start_pos=start_pos
            )
        else:
            # The linear layer carries its own state and never touches the KV
            # cache, which is the point of the whole arrangement.
            x = x + self.attn(normed)                # (B, T, C)
        return x + self.mlp(self.mlp_norm(x))        # (B, T, C)

    def extra_repr(self) -> str:
        return f"layer_idx={self.layer_idx}, kind={self.kind!r}"


class HybridStack(nn.Module):
    """A stack of ``HybridBlock``s built from a ratio specification.

    Deliberately not a new model class. It is the block list a GPT would hold,
    so swapping a transformer's stack for a hybrid one is a config change, and
    the KV-cache accounting is a method on the config rather than a comment.
    """

    def __init__(self, config: HybridConfig) -> None:
        super().__init__()
        self.config = config
        self.kinds = config.kinds()
        cache_idx = 0
        blocks = []
        for i, kind in enumerate(self.kinds):
            if kind == "full":
                blocks.append(HybridBlock(config, i, cache_idx))
                cache_idx += 1
            else:
                blocks.append(HybridBlock(config, i, -1))
        self.blocks = nn.ModuleList(blocks)
        self.n_cache_layers = cache_idx

        model = config.model
        if model.nope or config.global_nope:
            self.rope: RotaryEmbedding | None = None
        else:
            rope_dim = (
                model.mla_rope_head_dim
                if model.attn_impl == "mla"
                else model.head_dim
            )
            self.rope = RotaryEmbedding(
                rope_dim, max_seq_len=model.block_size, theta=model.rope_theta
            )

    def make_cache(
        self,
        batch_size: int,
        max_seq_len: int | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> KVCache:
        """Allocate a cache with one slot per full-attention layer."""
        model = self.config.model
        p = next(self.parameters())
        n_kv = model.n_head if model.attn_impl == "mla" else model.n_kv_heads
        return KVCache(
            n_layer=max(self.n_cache_layers, 1),
            max_batch=batch_size,
            max_seq_len=max_seq_len or model.block_size,
            n_kv_head=n_kv,
            head_dim=model.head_dim,
            dtype=dtype or p.dtype,
            device=device or p.device,
        )

    def forward(
        self, x: Tensor, *, cache: KVCache | None = None, start_pos: int = 0
    ) -> Tensor:
        for block in self.blocks:
            x = block(x, rope=self.rope, cache=cache, start_pos=start_pos)
        return x                                     # (B, T, C)

    def extra_repr(self) -> str:
        return (
            f"period={self.config.period}, full={self.n_cache_layers}"
            f"/{len(self.blocks)}"
        )
