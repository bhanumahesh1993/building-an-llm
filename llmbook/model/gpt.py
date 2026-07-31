"""The full decoder-only GPT.

Chapter 12 (Building a GPT-Style Model).

This is the same model as ``part3_nanogpt/gpt.py``, refactored into the
package. Nothing was thrown away: the single-file version is still the one to
read first, and this one is the one to run.

The four tests that must pass before training anything (Ch12):

1. Untrained cross-entropy is approximately ``ln(vocab_size)`` — the model
   knows nothing, so it should be uniformly uncertain.
2. Causality: perturbing token ``t+1`` must not change the logits at ``t``.
3. KV-cache decoding equals full recomputation.
4. A single batch overfits to near-zero loss.

If any of those fails, every number produced afterwards is fiction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from llmbook.model.attention import CausalSelfAttention, MultiHeadLatentAttention
from llmbook.model.block import Block
from llmbook.model.config import GPTConfig
from llmbook.model.kv_cache import KVCache
from llmbook.model.norm import RMSNorm
from llmbook.model.rope import RotaryEmbedding


@dataclass
class ModelOutput:
    """Forward-pass result.

    Attributes:
        logits: ``(B, T, vocab_size)`` unnormalized scores.
        loss: Total loss (LM + auxiliary), or ``None`` without targets.
        lm_loss: The language-modelling term alone, for logging.
        aux_loss: Summed MoE auxiliary loss, zero for dense models.
        hidden_states: Final pre-head activations, when requested.
    """

    logits: Tensor
    loss: Tensor | None = None
    lm_loss: Tensor | None = None
    aux_loss: Tensor | None = None
    hidden_states: Tensor | None = None


class GPT(nn.Module):
    """Decoder-only transformer."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config

        self.embed_tokens = nn.Embedding(config.vocab_size, config.n_embd)
        self.embed_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [Block(config, i) for i in range(config.n_layer)]
        )
        self.norm = RMSNorm(config.n_embd, eps=config.norm_eps, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        if config.nope:
            self.rope: RotaryEmbedding | None = None
        else:
            rope_dim = (
                config.mla_rope_head_dim
                if config.attn_impl == "mla"
                else config.head_dim
            )
            self.rope = RotaryEmbedding(
                rope_dim,
                max_seq_len=config.block_size,
                theta=config.rope_theta,
                scaling=config.rope_scaling,
                factor=config.rope_scaling_factor,
                original_ctx=config.rope_original_block_size or config.block_size,
            )

        self.apply(self._init_weights)
        if config.scale_init_by_depth:
            self._scale_residual_init()
        # Tying is applied last so the scaled init does not touch a shared
        # tensor twice.
        if config.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    # ------------------------------------------------------------------ init

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.init_std
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

    def _scale_residual_init(self) -> None:
        """Shrink the projections that write into the residual stream.

        Each layer adds two writes to the residual stream. Without scaling,
        the stream's variance grows linearly with depth and the logits blow
        up before step one. Dividing by ``sqrt(2 * n_layer)`` holds it flat --
        the GPT-2 trick, still the default.
        """
        scale = 1.0 / math.sqrt(2 * self.config.n_layer)
        for block in self.blocks:
            attn = block.attn
            if isinstance(attn, (CausalSelfAttention, MultiHeadLatentAttention)):
                attn.o_proj.weight.data.mul_(scale)
            mlp = block.mlp
            if hasattr(mlp, "down_proj"):
                mlp.down_proj.weight.data.mul_(scale)
            elif hasattr(mlp, "experts"):
                for expert in mlp.experts:
                    expert.down_proj.weight.data.mul_(scale)
                for expert in mlp.shared_experts:
                    expert.down_proj.weight.data.mul_(scale)

    # --------------------------------------------------------------- forward

    def forward(
        self,
        idx: Tensor,
        targets: Tensor | None = None,
        *,
        cache: KVCache | None = None,
        start_pos: int = 0,
        loss_mask: Tensor | None = None,
        attn_mask: Tensor | None = None,
        return_hidden: bool = False,
        num_logits_to_keep: int = 0,
    ) -> ModelOutput:
        """Run the model.

        Args:
            idx: ``(B, T)`` token ids.
            targets: ``(B, T)`` next-token labels, already shifted by the
                caller. ``-100`` marks positions to ignore.
            cache: KV cache for incremental decoding.
            start_pos: Absolute position of ``idx[:, 0]``. Nonzero during
                decode.
            loss_mask: ``(B, T)`` 1/0 mask multiplied into the per-token loss.
                Used by SFT for assistant-only masking (Ch27).
            attn_mask: Optional additive attention mask.
            return_hidden: Also return the final hidden states.
            num_logits_to_keep: Compute logits only for the last ``k``
                positions. During decode the other ``T-1`` are thrown away,
                and the head is the single biggest matmul in the model.
        """
        b, t = idx.shape
        if t > self.config.block_size and cache is None:
            raise ValueError(
                f"sequence length {t} exceeds block_size "
                f"{self.config.block_size}"
            )

        x = self.embed_dropout(self.embed_tokens(idx))
        aux_total = torch.zeros((), device=x.device, dtype=x.dtype)
        for block in self.blocks:
            x, aux = block(
                x,
                rope=self.rope,
                cache=cache,
                start_pos=start_pos,
                attn_mask=attn_mask,
            )
            aux_total = aux_total + aux
        hidden = self.norm(x)

        if num_logits_to_keep > 0 and targets is None:
            logits = self.lm_head(hidden[:, -num_logits_to_keep:])
        else:
            logits = self.lm_head(hidden)

        loss = lm_loss = None
        if targets is not None:
            lm_loss = self.compute_loss(logits, targets, loss_mask)
            loss = lm_loss + aux_total
            if self.config.z_loss_coef > 0.0:
                # Logit z-loss: penalize the log-partition function so logits
                # cannot drift upward, which is a common source of bf16
                # overflow late in a long run (Ch17).
                z = torch.logsumexp(logits.float(), dim=-1)
                loss = loss + self.config.z_loss_coef * z.pow(2).mean()

        return ModelOutput(
            logits=logits,
            loss=loss,
            lm_loss=lm_loss,
            aux_loss=aux_total,
            hidden_states=hidden if return_hidden else None,
        )

    @staticmethod
    def compute_loss(
        logits: Tensor, targets: Tensor, loss_mask: Tensor | None = None
    ) -> Tensor:
        """Mean cross-entropy over unmasked positions.

        With a ``loss_mask`` the denominator is the number of *unmasked*
        tokens, not the number of tokens. Getting that wrong makes an SFT run
        look like it is learning while the gradient is being diluted by the
        prompt (Ch27).
        """
        vocab = logits.shape[-1]
        flat_logits = logits.reshape(-1, vocab).float()
        flat_targets = targets.reshape(-1)
        if loss_mask is None:
            return F.cross_entropy(flat_logits, flat_targets, ignore_index=-100)
        per_token = F.cross_entropy(
            flat_logits, flat_targets, ignore_index=-100, reduction="none"
        )
        mask = loss_mask.reshape(-1).to(per_token.dtype)
        denom = mask.sum().clamp_min(1.0)
        return (per_token * mask).sum() / denom

    # ------------------------------------------------------------ generation

    def make_cache(
        self,
        batch_size: int,
        max_seq_len: int | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> KVCache:
        """Allocate a cache matching this model's shape."""
        p = next(self.parameters())
        cfg = self.config
        head_dim = cfg.head_dim
        n_kv = cfg.n_head if cfg.attn_impl == "mla" else cfg.n_kv_heads
        return KVCache(
            n_layer=cfg.n_layer,
            max_batch=batch_size,
            max_seq_len=max_seq_len or cfg.block_size,
            n_kv_head=n_kv,
            head_dim=head_dim,
            dtype=dtype or p.dtype,
            device=device or p.device,
        )

    @torch.no_grad()
    def generate(
        self,
        idx: Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        min_p: float | None = None,
        repetition_penalty: float = 1.0,
        eos_id: int | None = None,
        use_cache: bool = True,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Autoregressive sampling (Ch34).

        With ``use_cache=True`` the prompt is prefilled once and each step
        feeds a single token. With ``use_cache=False`` the whole prefix is
        recomputed every step, which is the slow path the cache test compares
        against.
        """
        from llmbook.serve.sampler import SamplingParams, sample_from_logits

        was_training = self.training
        self.eval()
        params = SamplingParams(
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
        )
        cache = self.make_cache(idx.shape[0], self.config.block_size) if use_cache else None
        out = idx
        start_pos = 0
        step_input = idx

        for _ in range(max_new_tokens):
            if cache is None:
                window = out[:, -self.config.block_size :]
                logits = self(window).logits[:, -1]
            else:
                logits = self(
                    step_input, cache=cache, start_pos=start_pos
                ).logits[:, -1]
                start_pos += step_input.shape[1]
            next_token = sample_from_logits(
                logits, params, history=out, generator=generator
            )
            out = torch.cat([out, next_token], dim=1)
            step_input = next_token
            if eos_id is not None and bool((next_token == eos_id).all()):
                break
            if out.shape[1] >= self.config.block_size and cache is not None:
                break

        if was_training:
            self.train()
        return out

    # ------------------------------------------------------------- utilities

    def num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.embed_tokens.weight.numel()
            if not self.config.tie_embeddings:
                n -= self.lm_head.weight.numel()
        return n

    def param_groups(self, weight_decay: float = 0.1) -> list[dict[str, Any]]:
        """Split parameters into decayed and non-decayed groups.

        Matrices decay; biases, norm gains, and embeddings do not. Applying
        weight decay to a norm gain shrinks it toward zero, which is not a
        regularizer, it is a bug (Ch15).
        """
        decay, no_decay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.dim() >= 2 and "embed" not in name:
                decay.append(p)
            else:
                no_decay.append(p)
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def estimate_mfu(self, tokens_per_step: int, dt: float, peak_flops: float) -> float:
        """Model FLOPs utilization (Ch16)."""
        flops = self.config.flops_per_token() * tokens_per_step
        return (flops / dt) / peak_flops if dt > 0 and peak_flops > 0 else 0.0

    def crop_block_size(self, block_size: int) -> None:
        """Shrink the usable context (nanoGPT's trick for cheap fine-tunes)."""
        if block_size > self.config.block_size:
            raise ValueError("crop_block_size can only shrink the context")
        self.config.block_size = block_size

    def save_pretrained(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.config.save(d / "config.json")
        torch.save(self.state_dict(), d / "model.pt")

    @classmethod
    def from_pretrained(
        cls, directory: str | Path, device: torch.device | str = "cpu"
    ) -> GPT:
        d = Path(directory)
        config = GPTConfig.load(d / "config.json")
        model = cls(config)
        state = torch.load(d / "model.pt", map_location=device, weights_only=True)
        model.load_state_dict(state)
        return model.to(device)

    def __repr__(self) -> str:
        return (
            f"GPT({self.num_params(non_embedding=False) / 1e6:.2f}M params, "
            f"{self.config.n_layer}L/{self.config.n_embd}d/"
            f"{self.config.n_head}h, {self.config.attn_impl})"
        )
