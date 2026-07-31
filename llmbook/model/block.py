"""The pre-norm transformer block.

Chapter 11 (Transformer Blocks).

    x = x + Attn(Norm(x))
    x = x + MLP(Norm(x))

Pre-norm rather than post-norm: the residual stream stays an unnormalized
identity path from embedding to logits, so gradients reach layer 0 without
passing through a normalization at every hop. That is what makes deep stacks
trainable without a warmup-and-pray schedule.

The block is deliberately thin. It owns two norms, an attention module, and a
feed-forward module — and it does not know which attention or which feed-
forward it got. That is the config's job.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from llmbook.model.attention import build_attention
from llmbook.model.config import GPTConfig
from llmbook.model.mlp import build_mlp
from llmbook.model.moe import MoE
from llmbook.model.norm import RMSNorm
from llmbook.model.rope import RotaryEmbedding


class Block(nn.Module):
    """One transformer layer.

    Args:
        config: The model config.
        layer_idx: Position in the stack. Used to index the KV cache and to
            decide whether this layer is dense or MoE.
    """

    def __init__(self, config: GPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.config = config
        self.attn_norm = RMSNorm(config.n_embd, eps=config.norm_eps, bias=config.bias)
        self.attn = build_attention(config, layer_idx)
        self.mlp_norm = RMSNorm(config.n_embd, eps=config.norm_eps, bias=config.bias)
        self.is_moe = config.is_moe_layer(layer_idx)
        self.mlp: nn.Module = MoE(config) if self.is_moe else build_mlp(config)

    def forward(
        self,
        x: Tensor,
        *,
        rope: RotaryEmbedding | None = None,
        cache: object | None = None,
        start_pos: int = 0,
        attn_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Returns ``(hidden_states, aux_loss)``.

        ``aux_loss`` is a zero scalar for dense layers. Returning it
        unconditionally keeps the GPT forward pass free of branches.
        """
        x = x + self.attn(
            self.attn_norm(x),
            rope=rope,
            cache=cache,
            start_pos=start_pos,
            attn_mask=attn_mask,
        )
        normed = self.mlp_norm(x)
        if self.is_moe:
            out, aux = self.mlp(normed)
        else:
            out = self.mlp(normed)
            aux = torch.zeros((), device=x.device, dtype=x.dtype)
        return x + out, aux

    def extra_repr(self) -> str:
        return f"layer_idx={self.layer_idx}, moe={self.is_moe}"
