"""The pooling projector: the only randomly initialized module in the system.

Chapter 46 (Multimodal Language Models).

A language model is a function from a sequence of vectors to a sequence of
vectors. The embedding table turns token identifiers into vectors of width C,
and every layer after that reads and writes a residual stream of shape
``(B, T, C)`` without ever asking where those vectors came from.

That is the entire trick. If you can produce a vector of width C that means
"this region of an image", you can put it in the stream, and the model will
attend to it exactly as it attends to a word. Multimodality is not a change to
the transformer. It is a change to what fills the first ``(B, T, C)`` tensor.

The projector does two jobs and it is worth separating them. **Pooling**
reduces the token count by a spatial factor s, so ``N`` becomes ``N/s^2``.
**Projection** maps the encoder's width ``d_v`` to the language model's width
``C``. Pooling first is deliberate: it is cheaper to project 256 vectors than
1,024.

**Concatenating the s^2 pooled vectors rather than averaging them is the
choice that matters.** Averaging discards the sub-grid arrangement;
concatenation keeps it and lets the projector decide what to do with it, at
the cost of a wider first linear layer.

And this module is the reason the training schedule looks the way it does. Two
of the three parameter groups arrive pretrained; this one arrives random. A
randomly initialized projector produces garbage vectors, those vectors enter
the residual stream of a language model that has spent a great deal of compute
learning what its residual stream means, and if the language model is
trainable at that moment the first few hundred steps of gradient descent will
damage it. See ``stages.py``.

Sources:
    Shazeer, "GLU Variants Improve Transformer" — arXiv:2002.05202. The MLP
    structure the projector and the encoder share.
    Zhang and Sennrich, "Root Mean Square Layer Normalization" —
    arXiv:1910.07467.
    Kimi Team, "Kimi K3: Open Frontier Intelligence" — arXiv:2607.24653.
    Source for MoonViT-V2, a 27-layer ~0.4B vision encoder trained from
    scratch with next-token prediction rather than SigLIP-initialized,
    justified by gradient-norm stability. A single-source frontier-scale claim
    [EXPERIMENTAL], recorded for the question it raises about objective
    mismatch at the encoder-projector seam, not as a recipe.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


class Projector(nn.Module):
    """Pool encoder patches spatially, then map d_v -> C."""

    def __init__(self, d_v: int, c: int, grid: int, s: int = 2):
        super().__init__()
        self.grid, self.s = grid, s
        self.net = nn.Sequential(
            nn.Linear(d_v * s * s, c), nn.GELU(), nn.Linear(c, c)
        )

    def forward(self, h: Tensor) -> Tensor:
        b, n, d = h.shape  # (B, grid*grid, d_v)
        g, s = self.grid, self.s
        x = h.view(b, g // s, s, g // s, s, d)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(
            b, (g // s) ** 2, d * s * s
        )  # (B, N/s^2, d_v*s*s)
        return self.net(x)  # (B, N/s^2, C)


class MeanPoolProjector(nn.Module):
    """The averaging variant, for the ablation the chapter's argument implies.

    Here so the concatenation claim can be measured rather than asserted. It
    is cheaper — the first linear layer is ``s^2`` times narrower — and it
    discards the sub-grid arrangement, so a model built on it cannot
    distinguish "the digit is in the top-left of this 2x2 group" from "the
    digit is in the bottom-right". On a document-reading task that is exactly
    the information you need.
    """

    def __init__(self, d_v: int, c: int, grid: int, s: int = 2) -> None:
        super().__init__()
        self.grid, self.s = grid, s
        self.net = nn.Sequential(nn.Linear(d_v, c), nn.GELU(), nn.Linear(c, c))

    def forward(self, h: Tensor) -> Tensor:
        b, n, d = h.shape  # (B, grid*grid, d_v)
        g, s = self.grid, self.s
        x = h.view(b, g // s, s, g // s, s, d)  # (B, g/s, s, g/s, s, d_v)
        x = x.mean(dim=(2, 4)).reshape(b, (g // s) ** 2, d)  # (B, N/s^2, d_v)
        return self.net(x)  # (B, N/s^2, C)


@dataclass
class VisionConfig:
    """The encoder and projector geometry, in one place.

    Every field here is part of the model contract. A checkpoint shipped
    without them cannot be loaded correctly by anyone, because the number of
    image tokens a placeholder expands to is not recoverable from the weights.
    """

    image_size: int = 448
    patch_size: int = 14
    d_v: int = 384
    n_layer: int = 6
    n_head: int = 6
    pooling: int = 2
    c: int = 512  # the language model's residual width
    placeholder_id: int = 0
    resample: str = "area"
    max_tiles: int = 6
    include_thumbnail: bool = True

    @property
    def grid(self) -> int:
        if self.image_size % self.patch_size:
            raise ValueError(
                f"image_size {self.image_size} is not divisible by patch_size "
                f"{self.patch_size}"
            )
        return self.image_size // self.patch_size

    @property
    def n_patch(self) -> int:
        return self.grid * self.grid

    @property
    def tokens_per_image(self) -> int:
        """What one image costs in the sequence. Part of the contract."""
        return self.n_patch // (self.pooling * self.pooling)

    def as_card_fields(self) -> dict[str, object]:
        """The preprocessing parameters the model card must publish.

        Chapter 46's eleventh comparability field: resize algorithm, target
        resolution, tiling policy and its cap, pooling factor, and the
        normalization constants. Two harnesses that agree on all ten text
        fields and disagree on the resize algorithm produce different numbers
        on any document-reading benchmark.
        """
        return {
            "image_size": self.image_size,
            "patch_size": self.patch_size,
            "resample": self.resample,
            "pooling_factor": self.pooling,
            "max_tiles": self.max_tiles,
            "include_thumbnail": self.include_thumbnail,
            "placeholder_id": self.placeholder_id,
            "tokens_per_image": self.tokens_per_image,
        }


class VisionEncoder(nn.Module):
    """A small bidirectional transformer over patches, with 2D positions.

    The same architecture as the language model's blocks with bidirectional
    rather than causal attention, since an image has no reading order to
    preserve. Position is injected with row and column embeddings, because a
    patch's row and column both matter and a 1D index throws one of them away.

    Deliberately small and untrained: at the scale a reader can run, the right
    move is to download a contrastively pretrained encoder and freeze it. This
    exists so the *splice* — the part the chapter actually teaches — can be
    built, tested, and read end to end on a laptop.
    """

    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.config = config
        patch_dim = 3 * config.patch_size * config.patch_size
        self.proj = nn.Linear(patch_dim, config.d_v)
        self.row_pos = nn.Parameter(torch.zeros(config.grid, config.d_v))
        self.col_pos = nn.Parameter(torch.zeros(config.grid, config.d_v))
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_v,
            nhead=config.n_head,
            dim_feedforward=4 * config.d_v,
            batch_first=True,
            norm_first=True,
            dropout=0.0,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=config.n_layer)
        self.norm = nn.LayerNorm(config.d_v)

    def forward(self, patches: Tensor) -> Tensor:
        b, n, _ = patches.shape  # (B, N, 3*p*p)
        g = self.config.grid
        x = self.proj(patches)  # (B, N, d_v)
        pos = (
            self.row_pos.unsqueeze(1) + self.col_pos.unsqueeze(0)
        ).reshape(1, g * g, -1)  # (1, N, d_v)
        x = x + pos[:, :n]  # (B, N, d_v)
        return self.norm(self.blocks(x))  # (B, N, d_v)


class VisionTower(nn.Module):
    """Encoder plus projector: pixels in, language-model-width vectors out."""

    def __init__(
        self, config: VisionConfig, *, mean_pool: bool = False
    ) -> None:
        super().__init__()
        self.config = config
        self.encoder = VisionEncoder(config)
        projector_cls = MeanPoolProjector if mean_pool else Projector
        self.projector = projector_cls(
            d_v=config.d_v, c=config.c, grid=config.grid, s=config.pooling
        )

    def forward(self, patches: Tensor) -> Tensor:
        h = self.encoder(patches)  # (B, N, d_v)
        return self.projector(h)  # (B, N/s^2, C)

    def encode_images(self, px: Tensor) -> Tensor:
        """Pixels to image tokens, flattened across the batch. (B*N/s^2, C)

        Flattened because that is the shape ``splice`` wants: one row per
        placeholder position, in order.
        """
        from llmbook.multimodal.patchify import patchify

        patches = patchify(px, self.config.patch_size)  # (B, N, 3*p*p)
        tokens = self.forward(patches)  # (B, N/s^2, C)
        return tokens.reshape(-1, tokens.shape[-1])  # (B*N/s^2, C)


def gradient_norms(tower: VisionTower, language_model: nn.Module) -> dict[str, float]:
    """Per-group gradient norms, which is how you find the seam.

    Chapter 46's debugging checklist item six: print the gradient norm of the
    projector, the encoder, and the language model separately during stage 2.
    A projector norm orders of magnitude above the others means stage 1 did
    not converge, and you are about to damage a pretrained model with noise.

    This is also the measurement behind the MoonViT-V2 argument. Joining two
    independently pretrained towers with a randomly initialized projector
    joins three modules optimized under three objectives with three natural
    gradient scales, and the projector sits at that seam absorbing the
    mismatch. Whether training the encoder under the same objective removes
    the seam is a question this number lets you ask on your own model.
    """
    return {
        "encoder": _grad_norm(tower.encoder),
        "projector": _grad_norm(tower.projector),
        "language_model": _grad_norm(language_model),
    }


def _grad_norm(module: nn.Module) -> float:
    total = 0.0
    for param in module.parameters():
        if param.grad is not None:
            total += float(param.grad.detach().pow(2).sum())
    return total**0.5
