"""Model components (Chapters 9-12, 35, 44, 45, 49)."""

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
from llmbook.model.flash_triton import flash_attn_triton, triton_available
from llmbook.model.gpt import GPT, ModelOutput
from llmbook.model.hybrid import (
    HybridBlock,
    HybridConfig,
    HybridStack,
    layer_types,
)
from llmbook.model.kv_cache import BlockAllocator, CacheStats, KVCache, PagedKVCache
from llmbook.model.linear_attn import (
    GatedDeltaAttention,
    LinearAttentionConfig,
    gated_delta_chunkwise,
    gated_delta_recurrent,
)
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
    "GatedDeltaAttention",
    "HybridBlock",
    "HybridConfig",
    "HybridStack",
    "KVCache",
    "LayerNorm",
    "LinearAttentionConfig",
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
    "flash_attn_triton",
    "gated_delta_chunkwise",
    "gated_delta_recurrent",
    "get_preset",
    "layer_types",
    "load_balance_cv",
    "repeat_kv",
    "scaled_dot_product_attention_reference",
    "triton_available",
]
