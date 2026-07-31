"""Multimodal language models (Chapter 46).

Multimodality changes what fills the first ``(B, T, C)`` tensor, not the
transformer that consumes it. So the whole mechanism is three small pieces —
patchify, project, splice — and the fourth module is the training schedule
that protects two pretrained parameter groups from the one that arrives
random.

Start by running ``pytest tests/test_multimodal.py -k identity``, because a
multimodal build that changes text behaviour is broken before it is evaluated.
"""

from llmbook.multimodal.collate import (
    MultimodalBatch,
    MultimodalCollator,
    MultimodalModel,
    assert_placeholder_registered,
    count_placeholders,
    expand_placeholders,
    splice,
)
from llmbook.multimodal.patchify import (
    DEFAULT_MAX_TILES,
    DEFAULT_PATCH,
    DEFAULT_TILE,
    RESAMPLE_METHODS,
    UNSAFE_RESAMPLE,
    TileGrid,
    glyph_pixels_after_resize,
    kv_cache_bytes,
    n_image_tokens,
    n_patches,
    patchify,
    plan_tiles,
    resize,
    resolution_report,
    tile_image,
)
from llmbook.multimodal.projector import (
    MeanPoolProjector,
    Projector,
    VisionConfig,
    VisionEncoder,
    VisionTower,
    gradient_norms,
)
from llmbook.multimodal.stages import (
    MIN_TEXT_FRACTION,
    SCHEDULE,
    STAGE_0,
    STAGE_1,
    STAGE_2,
    STAGE_3,
    FreezeReport,
    StageConfig,
    apply_stage,
    get_stage,
    mixture_check,
    param_groups,
    schedule_report,
)

__all__ = [
    "DEFAULT_MAX_TILES",
    "DEFAULT_PATCH",
    "DEFAULT_TILE",
    "MIN_TEXT_FRACTION",
    "RESAMPLE_METHODS",
    "SCHEDULE",
    "STAGE_0",
    "STAGE_1",
    "STAGE_2",
    "STAGE_3",
    "UNSAFE_RESAMPLE",
    "FreezeReport",
    "MeanPoolProjector",
    "MultimodalBatch",
    "MultimodalCollator",
    "MultimodalModel",
    "Projector",
    "StageConfig",
    "TileGrid",
    "VisionConfig",
    "VisionEncoder",
    "VisionTower",
    "apply_stage",
    "assert_placeholder_registered",
    "count_placeholders",
    "expand_placeholders",
    "get_stage",
    "glyph_pixels_after_resize",
    "gradient_norms",
    "kv_cache_bytes",
    "mixture_check",
    "n_image_tokens",
    "n_patches",
    "param_groups",
    "patchify",
    "plan_tiles",
    "resize",
    "resolution_report",
    "schedule_report",
    "splice",
    "tile_image",
]
