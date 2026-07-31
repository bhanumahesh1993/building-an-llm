"""Model components (Chapters 9-12, 35, 44, 45)."""

from llmbook.model.attention import (
    CausalSelfAttention,
    MultiHeadLatentAttention,
    build_attention,
    causal_mask,
    repeat_kv,
    scaled_dot_product_attention_reference,
)
from llmbook.model.block import Block
from llmbook.model.config import (
    MEDIUM,
    MOE,
    PRESETS,
    SMALL,
    TINY,
    GPTConfig,
    get_preset,
)
from llmbook.model.gpt import GPT, ModelOutput
from llmbook.model.kv_cache import BlockAllocator, CacheStats, KVCache, PagedKVCache
from llmbook.model.mlp import MLP, SiTUGLU, SwiGLU, build_mlp
from llmbook.model.moe import (
    MoE,
    RouterOutput,
    TopKRouter,
    balance_all,
    load_balance_cv,
)
from llmbook.model.norm import LayerNorm, RMSNorm, build_norm
from llmbook.model.rope import (
    RotaryEmbedding,
    apply_rope,
    apply_rope_qk,
    compute_inv_freq,
)

__all__ = [
    "GPT",
    "MEDIUM",
    "MLP",
    "MOE",
    "PRESETS",
    "SMALL",
    "TINY",
    "Block",
    "BlockAllocator",
    "CacheStats",
    "CausalSelfAttention",
    "GPTConfig",
    "KVCache",
    "LayerNorm",
    "MoE",
    "ModelOutput",
    "MultiHeadLatentAttention",
    "PagedKVCache",
    "RMSNorm",
    "RotaryEmbedding",
    "RouterOutput",
    "SiTUGLU",
    "SwiGLU",
    "TopKRouter",
    "apply_rope",
    "apply_rope_qk",
    "balance_all",
    "build_attention",
    "build_mlp",
    "build_norm",
    "causal_mask",
    "compute_inv_freq",
    "get_preset",
    "load_balance_cv",
    "repeat_kv",
    "scaled_dot_product_attention_reference",
]
