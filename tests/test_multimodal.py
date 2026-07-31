"""Multimodal shapes and staged unfreezing. Part III, Chapter 46.

The architecture is not the hard part; the shapes are. And the patch budget
is the cost nobody plans for: one image can occupy more context than the
question about it.
"""

from __future__ import annotations

import torch

from llmbook.multimodal.patchify import (
    kv_cache_bytes,
    n_image_tokens,
    n_patches,
    patchify,
    plan_tiles,
)
from llmbook.multimodal.projector import Projector
from llmbook.multimodal.stages import apply_stage, get_stage


def test_patch_count_matches_the_arithmetic() -> None:
    """224 at patch 14 is 16x16 = 256 patches. Pin it."""
    assert n_patches(224, 224, p=14) == 256
    assert n_patches(448, 448, p=14) == 1024


def test_pooling_reduces_the_token_count() -> None:
    """Pooling is how a 1024-patch image stops eating the context window."""
    raw = n_patches(448, 448, p=14)
    pooled = n_image_tokens(448, 448, p=14, s=2)
    assert pooled < raw
    assert pooled == raw // 4, "2x2 pooling should quarter the tokens"


def test_patchify_produces_the_promised_shape() -> None:
    px = torch.randn(2, 3, 224, 224)
    out = patchify(px, p=14)
    assert out.shape[0] == 2
    assert out.shape[1] == 256          # (B, n_patches, patch_dim)
    assert out.shape[2] == 3 * 14 * 14


def test_projector_maps_vision_width_to_model_width() -> None:
    """The projector is the only place the two widths have to agree."""
    grid = 224 // 14
    proj = Projector(d_v=384, c=512, grid=grid, s=2)
    vis = torch.randn(2, grid * grid, 384)
    out = proj(vis)
    assert out.shape[0] == 2
    assert out.shape[-1] == 512, "projector must emit the language model width"


def test_image_tokens_dominate_the_kv_cache() -> None:
    """Chapter 46's warning, as arithmetic rather than adjective."""
    image = kv_cache_bytes(n_image_tokens(448, 448))
    question = kv_cache_bytes(32)
    assert image > 5 * question


def test_tile_planning_caps_the_budget() -> None:
    """A very large image must not silently expand the context."""
    grid = plan_tiles(4000, 3000, tile=448, max_tiles=6)
    assert grid.rows * grid.cols <= 6
    assert grid.capped is True


def test_stage_freezes_exactly_what_it_claims() -> None:
    """Staged unfreezing is a claim about which parameters move."""
    encoder = torch.nn.Linear(8, 8)
    projector = torch.nn.Linear(8, 8)
    language_model = torch.nn.Linear(8, 8)

    stage = get_stage("stage1-alignment")
    report = apply_stage(
        stage, encoder=encoder, projector=projector,
        language_model=language_model,
    )
    assert report.trainable_params > 0
    for module, should_train in (
        (encoder, stage.train_encoder),
        (projector, stage.train_projector),
        (language_model, stage.train_language_model),
    ):
        for p in module.parameters():
            assert p.requires_grad is should_train
