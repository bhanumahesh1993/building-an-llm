"""Model configuration.

Chapter 12 (Building a GPT-Style Model).

One dataclass drives the entire repository. Every script, test, and serving
path takes a ``GPTConfig`` and nothing else: if a knob is not on this object,
it does not exist. That is deliberate — the book's argument is that a model is
a configuration plus a forward pass, and hidden global state is how research
code becomes unreproducible.

The parameter-count and memory helpers are exact rather than approximate, so a
reader can predict allocation before allocating.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

AttnImpl = Literal["mha", "gqa", "mla"]
MLPImpl = Literal["swiglu", "gelu"]
RopeScaling = Literal["none", "linear", "ntk", "yarn"]


@dataclass
class GPTConfig:
    """Everything that defines the model.

    Attributes:
        vocab_size: Size of the token vocabulary. Must match the tokenizer.
        block_size: Maximum sequence length the model was trained for.
        n_layer: Number of transformer blocks.
        n_head: Number of query heads.
        n_kv_head: Number of key/value heads. ``None`` means ``n_head`` (MHA).
            A value below ``n_head`` is grouped-query attention (Ch35).
        n_embd: Residual-stream width.
        attn_impl: ``mha``, ``gqa``, or ``mla`` (multi-head latent attention).
        use_flash: Use ``F.scaled_dot_product_attention`` when available.
        dropout: Dropout probability. LLM pretraining generally uses 0.0.
        bias: Add bias terms to linear layers and norms. Modern models do not.
        norm_eps: RMSNorm epsilon.
        rope_theta: RoPE base frequency.
        rope_scaling: Long-context scaling scheme (Ch45).
        rope_scaling_factor: Extension factor for the scheme above.
        rope_original_block_size: Context the model was trained at, used by
            YaRN to work out which frequency bands to interpolate.
        nope: Disable positional encoding entirely (Ch9). Kimi K3 uses NoPE in
            its global attention layers; labelled EXPERIMENTAL in the book.
        mlp_impl: ``swiglu`` or ``gelu``.
        mlp_ratio: Hidden width multiplier before the SwiGLU 2/3 correction.
        moe: Replace the dense MLP with a sparse mixture of experts (Ch44).
        moe_n_expert: Number of routed experts.
        moe_n_shared: Number of always-on shared experts (DeepSeekMoE).
        moe_top_k: Experts activated per token.
        moe_aux_free: Use auxiliary-loss-free bias balancing (DeepSeek-V3)
            instead of an auxiliary load-balancing loss.
        moe_aux_loss_coef: Weight of the auxiliary loss when not aux-free.
        moe_bias_update_rate: Step size for the aux-free bias update.
        moe_layer_freq: Make every ``k``-th layer an MoE layer; 1 means all.
        mla_q_lora_rank: Query down-projection rank for MLA. 0 disables it.
        mla_kv_lora_rank: Key/value latent width for MLA.
        mla_rope_head_dim: Per-head width carrying RoPE in MLA (decoupled).
        tie_embeddings: Share the input embedding with the output head.
        init_std: Standard deviation for the normal init.
        scale_init_by_depth: Divide residual-projection init by sqrt(2*n_layer).
        z_loss_coef: Coefficient of the logit z-loss (stability, Ch17).
    """

    vocab_size: int = 256
    block_size: int = 128

    n_layer: int = 4
    n_head: int = 4
    n_kv_head: int | None = None
    n_embd: int = 128

    attn_impl: AttnImpl = "mha"
    use_flash: bool = True
    dropout: float = 0.0
    bias: bool = False
    norm_eps: float = 1e-5

    rope_theta: float = 10_000.0
    rope_scaling: RopeScaling = "none"
    rope_scaling_factor: float = 1.0
    rope_original_block_size: int | None = None
    nope: bool = False

    mlp_impl: MLPImpl = "swiglu"
    mlp_ratio: float = 4.0

    moe: bool = False
    moe_n_expert: int = 8
    moe_n_shared: int = 0
    moe_top_k: int = 2
    moe_aux_free: bool = True
    moe_aux_loss_coef: float = 0.01
    moe_bias_update_rate: float = 1e-3
    moe_layer_freq: int = 1

    mla_q_lora_rank: int = 0
    mla_kv_lora_rank: int = 32
    mla_rope_head_dim: int = 16

    tie_embeddings: bool = True
    init_std: float = 0.02
    scale_init_by_depth: bool = True
    z_loss_coef: float = 0.0

    # Free-form provenance carried into checkpoints and model cards.
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    # ---------------------------------------------------------------- checks

    def validate(self) -> None:
        """Fail loudly at construction rather than mysteriously at step 400."""
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by "
                f"n_head ({self.n_head})"
            )
        if self.n_kv_head is not None and (
            self.n_kv_head <= 0 or self.n_head % self.n_kv_head != 0
        ):
                raise ValueError(
                    f"n_head ({self.n_head}) must be divisible by "
                    f"n_kv_head ({self.n_kv_head})"
                )
        if self.attn_impl not in ("mha", "gqa", "mla"):
            raise ValueError(f"unknown attn_impl {self.attn_impl!r}")
        if self.mlp_impl not in ("swiglu", "gelu"):
            raise ValueError(f"unknown mlp_impl {self.mlp_impl!r}")
        if self.rope_scaling not in ("none", "linear", "ntk", "yarn"):
            raise ValueError(f"unknown rope_scaling {self.rope_scaling!r}")
        if self.moe and self.moe_top_k > self.moe_n_expert:
            raise ValueError(
                f"moe_top_k ({self.moe_top_k}) exceeds moe_n_expert "
                f"({self.moe_n_expert})"
            )
        if self.attn_impl == "mla" and self.mla_rope_head_dim > self.head_dim:
            raise ValueError(
                "mla_rope_head_dim must not exceed head_dim "
                f"({self.mla_rope_head_dim} > {self.head_dim})"
            )
        if self.vocab_size <= 0 or self.block_size <= 0:
            raise ValueError("vocab_size and block_size must be positive")

    # ------------------------------------------------------------ properties

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @property
    def n_kv_heads(self) -> int:
        """Resolved KV head count. MHA and MLA both cache ``n_head`` heads."""
        if self.attn_impl == "mha" or self.n_kv_head is None:
            return self.n_head
        return self.n_kv_head

    @property
    def hidden_dim(self) -> int:
        """FFN inner width.

        SwiGLU has three matrices instead of two, so the standard practice is
        to shrink the hidden width by 2/3 and then round to a multiple of 256
        to keep parameter count and tensor-core shapes both happy (Ch11).
        """
        raw = int(self.mlp_ratio * self.n_embd)
        if self.mlp_impl == "swiglu":
            raw = int(2 * raw / 3)
        multiple = 256 if self.n_embd >= 512 else 32
        return multiple * ((raw + multiple - 1) // multiple)

    @property
    def n_moe_layers(self) -> int:
        if not self.moe:
            return 0
        return len(
            [i for i in range(self.n_layer) if (i + 1) % self.moe_layer_freq == 0]
        )

    def is_moe_layer(self, layer_idx: int) -> bool:
        return self.moe and (layer_idx + 1) % self.moe_layer_freq == 0

    # ------------------------------------------------------- param accounting

    def param_breakdown(self) -> dict[str, int]:
        """Exact parameter count by component.

        The book asks readers to predict memory before allocating it, so this
        counts real matrices rather than using the 12*n_layer*d^2 shorthand.
        """
        d = self.n_embd
        h = self.head_dim
        bias = 1 if self.bias else 0

        embed = self.vocab_size * d
        head = 0 if self.tie_embeddings else self.vocab_size * d

        if self.attn_impl == "mla":
            q_in = self.mla_q_lora_rank or d
            attn_per_layer = (
                (d * self.mla_q_lora_rank if self.mla_q_lora_rank else 0)
                + q_in * self.n_head * h
                + d * self.mla_kv_lora_rank
                + self.mla_kv_lora_rank * self.n_head * 2 * h
                + d * self.mla_rope_head_dim
                + self.n_head * h * d
            )
        else:
            attn_per_layer = (
                d * self.n_head * h  # q
                + d * self.n_kv_heads * h  # k
                + d * self.n_kv_heads * h  # v
                + self.n_head * h * d  # out
                + bias * (self.n_head * h + 2 * self.n_kv_heads * h + d)
            )

        n_mat = 3 if self.mlp_impl == "swiglu" else 2
        dense_mlp = n_mat * d * self.hidden_dim + bias * (
            self.hidden_dim * (n_mat - 1) + d
        )
        moe_experts = self.moe_n_expert + self.moe_n_shared
        moe_mlp = moe_experts * dense_mlp + d * self.moe_n_expert

        n_moe = self.n_moe_layers
        n_dense = self.n_layer - n_moe
        norms = self.n_layer * 2 * d + d

        total_attn = self.n_layer * attn_per_layer
        total_mlp = n_dense * dense_mlp + n_moe * moe_mlp

        out = {
            "embedding": embed,
            "attention": total_attn,
            "mlp": total_mlp,
            "norm": norms,
            "lm_head": head,
        }
        out["total"] = sum(out.values())
        out["non_embedding"] = out["total"] - embed - head
        # Params actually multiplied per token (MoE routes only top_k experts).
        if self.moe:
            active_mlp = n_dense * dense_mlp + n_moe * (
                (self.moe_top_k + self.moe_n_shared) * dense_mlp
                + d * self.moe_n_expert
            )
            out["active"] = total_attn + active_mlp + norms + embed + head
        else:
            out["active"] = out["total"]
        return out

    def n_params(self, non_embedding: bool = False) -> int:
        b = self.param_breakdown()
        return b["non_embedding"] if non_embedding else b["total"]

    def flops_per_token(self) -> float:
        """Forward+backward FLOPs per token, the 6ND estimate of Ch16.

        Attention's own quadratic term is added separately because at long
        context it stops being a rounding error.
        """
        n_active = self.param_breakdown()["active"]
        dense = 6.0 * n_active
        attn = 12.0 * self.n_layer * self.n_embd * self.block_size
        return dense + attn

    def kv_cache_bytes(self, seq_len: int, batch: int = 1, dtype_bytes: int = 2) -> int:
        """KV cache size, the Ch35 formula, in bytes.

        MLA caches the compressed latent plus the decoupled RoPE head instead
        of full K and V, which is the whole point of it.
        """
        if self.attn_impl == "mla":
            per_token = self.mla_kv_lora_rank + self.mla_rope_head_dim
            return self.n_layer * batch * seq_len * per_token * dtype_bytes
        return (
            2
            * self.n_layer
            * self.n_kv_heads
            * self.head_dim
            * seq_len
            * batch
            * dtype_bytes
        )

    # ---------------------------------------------------------------- serde

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GPTConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown GPTConfig keys: {sorted(unknown)}")
        return cls(**data)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> GPTConfig:
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_yaml(cls, path: str | Path) -> GPTConfig:
        """Load ``configs/model/*.yaml``.

        A ``model:`` top-level key is unwrapped so the same file works as a
        section of a larger training config.
        """
        import yaml

        data = yaml.safe_load(Path(path).read_text()) or {}
        if "model" in data and isinstance(data["model"], dict):
            data = data["model"]
        return cls.from_dict(data)

    def replace(self, **changes: Any) -> GPTConfig:
        merged = {**self.to_dict(), **changes}
        return GPTConfig.from_dict(merged)

    def summary(self) -> str:
        b = self.param_breakdown()

        def m(n: int) -> str:
            return f"{n / 1e6:.2f}M"

        lines = [
            f"GPTConfig  layers={self.n_layer} d={self.n_embd} "
            f"heads={self.n_head}/{self.n_kv_heads} ctx={self.block_size}",
            f"  attention   {self.attn_impl}  mlp {self.mlp_impl}"
            + (f"  moe top{self.moe_top_k}/{self.moe_n_expert}" if self.moe else ""),
            f"  params      total {m(b['total'])}  active {m(b['active'])}  "
            f"non-embedding {m(b['non_embedding'])}",
            f"  kv cache    {self.kv_cache_bytes(self.block_size) / 2**20:.2f} MiB "
            f"@ bf16, batch 1, {self.block_size} tokens",
        ]
        return "\n".join(lines)


# Named presets matching configs/model/*.yaml. Kept in Python as well so the
# tests and notebooks never depend on the YAML files being present.
TINY = GPTConfig(
    vocab_size=256, block_size=64, n_layer=2, n_head=2, n_embd=32, mlp_ratio=2.0
)
SMALL = GPTConfig(
    vocab_size=32_000,
    block_size=1024,
    n_layer=12,
    n_head=12,
    n_embd=768,
    attn_impl="gqa",
    n_kv_head=4,
)
MEDIUM = GPTConfig(
    vocab_size=32_000,
    block_size=2048,
    n_layer=24,
    n_head=16,
    n_embd=1024,
    attn_impl="gqa",
    n_kv_head=4,
)
MOE = GPTConfig(
    vocab_size=32_000,
    block_size=1024,
    n_layer=12,
    n_head=12,
    n_embd=768,
    attn_impl="gqa",
    n_kv_head=4,
    moe=True,
    moe_n_expert=8,
    moe_n_shared=1,
    moe_top_k=2,
)

PRESETS: dict[str, GPTConfig] = {
    "tiny": TINY,
    "small": SMALL,
    "medium": MEDIUM,
    "moe": MOE,
}


def get_preset(name: str) -> GPTConfig:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; have {sorted(PRESETS)}")
    return PRESETS[name].replace()
