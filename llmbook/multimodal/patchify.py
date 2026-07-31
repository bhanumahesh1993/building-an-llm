"""Patch and tile geometry, with the cap that stops a 40-megapixel upload.

Chapter 46 (Multimodal Language Models).

The chapter opens with a model that described a latency dashboard correctly
and read 2,400 as 240. The image was resized to 448 by 448 before the encoder
ever saw it. In the original, the axis label occupied about 34 pixels of width;
after the resize it occupied 8. At a patch size of 14 that entire label sat
inside a single patch, one of 1,024, and the vision stack then pooled patches
in 2 by 2 groups, so the patch containing the label was averaged with three
neighbours into one vector.

There is no stage after the resize at which the missing pixels come back. The
model was not hallucinating; it was reading a smear and reporting the most
plausible number a smear of that shape could be.

So this module is arithmetic, and the arithmetic is the point.

**Token count grows with the square of linear resolution.** ``N = (H/p)^2``.
Doubling the resolution quadruples the tokens, and since attention is
quadratic in sequence length past the crossover, doubling image resolution can
multiply the attention cost of an image-heavy sequence by roughly sixteen.

**Every image token is a full token.** It occupies a position, it costs the
same in every matmul in every layer, and it occupies a KV-cache slot for the
entire conversation. ``kv_cache_bytes`` makes that a number: the pooling factor
is a capacity knob that happens to affect quality, not the other way round.

**Tiling is the standard answer, and three details decide whether it works.**
Tile boundaries cut things in half, so a line of text crossing one is split
across two independently encoded regions — check what your loader does at the
seams before you tune anything else. The thumbnail is not optional; without a
global view the model sees six unrelated crops. And the tile count must be
bounded, or a user uploading a 40-megapixel photograph produces a five-figure
token count and a request that costs more than the rest of your day.

**The resize interpolation is invisible and it matters.** Nearest-neighbour
sampling drops pixels outright and produces exactly the aliased digits above.
Area or Lanczos resampling averages them, preserving stroke presence even when
stroke shape is lost. Fix the method in your preprocessing config and treat it
as part of the model contract, in the same way Chapter 7 treated the
tokenizer: change it and every evaluation number you have is invalid.

Sources:
    Vaswani et al., "Attention Is All You Need" — NeurIPS 2017,
    arXiv:1706.03762. The encoder reused, with bidirectional attention, as the
    vision tower.
    Kwon et al., "Efficient Memory Management for LLM Serving with
    PagedAttention" — SOSP 2023, arXiv:2309.06180. The KV-cache accounting
    applied to image tokens.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

DEFAULT_PATCH = 14
DEFAULT_TILE = 448
DEFAULT_MAX_TILES = 6

# Resampling filters, ordered by how much of a thin stroke survives them.
# "nearest" is here to be refused, not to be offered: it is what produced the
# chapter's opening bug, and naming it in a config is how it gets chosen.
RESAMPLE_METHODS = ("area", "bilinear", "bicubic", "lanczos", "nearest")
UNSAFE_RESAMPLE = ("nearest",)


def patchify(px: Tensor, p: int = 14) -> Tensor:
    """Cut an image batch into flattened non-overlapping patches.

    px: (B, 3, H, W) with H and W divisible by p.
    """
    b, c, h, w = px.shape
    x = px.unfold(2, p, p).unfold(3, p, p)  # (B,3,H/p,W/p,p,p)
    x = x.permute(0, 2, 3, 1, 4, 5)  # (B,H/p,W/p,3,p,p)
    return x.reshape(b, (h // p) * (w // p), c * p * p)


def n_patches(height: int, width: int | None = None, p: int = DEFAULT_PATCH) -> int:
    """``(H/p) * (W/p)``. Assert this in a test before building on it.

    At 448 square with p=14 it is 32 x 32 = 1,024. At 896 it is 4,096. The
    ratio is the whole resolution argument.
    """
    w = width if width is not None else height
    if height % p or w % p:
        raise ValueError(
            f"{height}x{w} is not divisible by patch size {p}; patchify would "
            "silently drop the remainder rows and columns, which is a crop "
            "you did not ask for"
        )
    return (height // p) * (w // p)


def n_image_tokens(
    height: int, width: int | None = None, p: int = DEFAULT_PATCH, s: int = 2
) -> int:
    """Patches after spatial pooling by factor ``s``. This is what costs you."""
    total = n_patches(height, width, p)
    if s < 1:
        raise ValueError("pooling factor must be at least 1")
    if total % (s * s):
        raise ValueError(
            f"{total} patches do not divide evenly by s^2={s * s}; the grid "
            "and the pooling factor have to agree or the pool drops a row"
        )
    return total // (s * s)


def kv_cache_bytes(
    n_tokens: int,
    *,
    n_layer: int = 32,
    n_kv_head: int = 8,
    head_dim: int = 128,
    dtype_bytes: int = 2,
) -> int:
    """``2 * L * H_kv * d_h * T * bytes``. Linear in T, no image discount.

    On a 32-layer model with 8 KV heads of dimension 128 in BF16, each token
    costs 131,072 bytes, or 128 KiB. One 256-token image is therefore 32 MiB
    of KV cache per concurrent request, and sixty concurrent users with three
    images each consume 5.6 GiB of an 80 GiB card on images alone.
    """
    return 2 * n_layer * n_kv_head * head_dim * n_tokens * dtype_bytes


@dataclass(frozen=True)
class TileGrid:
    """The tiling plan for one image: a grid, a thumbnail, and a cap.

    ``capped`` is not decoration. Log when the cap fires and put it in the
    API's documented limits, because a user who uploads a large photograph and
    gets a quietly degraded answer has no way to find out why.
    """

    rows: int
    cols: int
    tile: int
    include_thumbnail: bool = True
    capped: bool = False
    original_hw: tuple[int, int] = (0, 0)

    @property
    def n_tiles(self) -> int:
        return self.rows * self.cols + (1 if self.include_thumbnail else 0)

    def n_tokens(self, p: int = DEFAULT_PATCH, s: int = 2) -> int:
        return self.n_tiles * n_image_tokens(self.tile, self.tile, p, s)

    def render(self) -> str:
        note = "  [CAPPED]" if self.capped else ""
        return (
            f"{self.rows}x{self.cols} tiles of {self.tile}px"
            + (" + thumbnail" if self.include_thumbnail else "")
            + f" = {self.n_tiles} encoder pass(es){note}"
        )


def plan_tiles(
    height: int,
    width: int,
    *,
    tile: int = DEFAULT_TILE,
    max_tiles: int = DEFAULT_MAX_TILES,
    include_thumbnail: bool = True,
) -> TileGrid:
    """Choose a tile grid for an image, bounded by ``max_tiles``.

    A 1,344 by 896 screenshot at a 448-pixel tile splits into 3 x 2 = 6 tiles
    plus one thumbnail: 7 encoder passes, 1,792 tokens at s=2. The axis label
    that was 8 pixels wide after a naive resize is 34 pixels wide inside its
    tile, spanning three patches, and is legible.

    The aspect ratio is preserved by choosing the grid closest to it that fits
    the cap, rather than by tiling the whole image and truncating — truncating
    drops the bottom of a document, which is a failure that looks like the
    model not reading carefully.
    """
    if height <= 0 or width <= 0:
        raise ValueError("image dimensions must be positive")
    aspect = width / height
    best: tuple[int, int] | None = None
    best_error = float("inf")
    for rows in range(1, max_tiles + 1):
        for cols in range(1, max_tiles + 1):
            if rows * cols > max_tiles:
                continue
            error = abs(math.log((cols / rows) / aspect))
            # Prefer more tiles on a tie: detail is the reason to tile at all,
            # and the cap is what bounds the cost.
            if error < best_error - 1e-9 or (
                abs(error - best_error) < 1e-9
                and best is not None
                and rows * cols > best[0] * best[1]
            ):
                best_error, best = error, (rows, cols)
    rows, cols = best or (1, 1)
    natural = math.ceil(height / tile) * math.ceil(width / tile)
    return TileGrid(
        rows=rows,
        cols=cols,
        tile=tile,
        include_thumbnail=include_thumbnail,
        capped=natural > max_tiles,
        original_hw=(height, width),
    )


def tile_image(px: Tensor, grid: TileGrid) -> Tensor:
    """Cut a batch of images into tiles, thumbnail last.

    px: (B, 3, H, W). Returns (B, n_tiles, 3, tile, tile).

    The thumbnail goes last so a model reading positionally sees detail before
    context, and so a debugging print of "the final image token" shows the
    global view. Ordering is a contract either way; pick one and document it.
    """
    b, c, h, w = px.shape
    del h, w
    tiles: list[Tensor] = []
    for r in range(grid.rows):
        for col in range(grid.cols):
            crop = _crop(px, r, col, grid)  # (B, 3, tile, tile)
            tiles.append(crop)
    if grid.include_thumbnail:
        tiles.append(resize(px, grid.tile))  # (B, 3, tile, tile)
    stacked = torch.stack(tiles, dim=1)  # (B, n_tiles, 3, tile, tile)
    return stacked.reshape(b, len(tiles), c, grid.tile, grid.tile)


def _crop(px: Tensor, row: int, col: int, grid: TileGrid) -> Tensor:
    """One tile, resized to the encoder's native size. (B, 3, tile, tile)"""
    _, _, h, w = px.shape
    top, bottom = row * h // grid.rows, (row + 1) * h // grid.rows
    left, right = col * w // grid.cols, (col + 1) * w // grid.cols
    return resize(px[:, :, top:bottom, left:right], grid.tile)


def resize(px: Tensor, size: int, method: str = "area") -> Tensor:
    """Resample to ``size`` x ``size``. ``method`` is part of the model contract.

    ``nearest`` is refused rather than supported. It drops pixels outright,
    which is what turned a legible "2,400" into a smear, and a config option
    that produces that failure is a config option somebody will select.
    """
    if method in UNSAFE_RESAMPLE:
        raise ValueError(
            f"{method!r} resampling drops pixels rather than averaging them, "
            "which destroys thin strokes and produces the aliased-digit "
            "failure this module's docstring describes. Use 'area' or "
            "'bicubic'."
        )
    if method not in RESAMPLE_METHODS:
        raise ValueError(f"unknown resample method {method!r}")
    mode = {"area": "area", "bilinear": "bilinear", "bicubic": "bicubic",
            "lanczos": "bicubic"}[method]
    kwargs: dict[str, object] = {"size": (size, size), "mode": mode}
    if mode != "area":
        kwargs["align_corners"] = False
    return torch.nn.functional.interpolate(px, **kwargs)  # type: ignore[arg-type]


def glyph_pixels_after_resize(
    original_px: float, original_dim: int, target_dim: int
) -> float:
    """How many pixels a glyph occupies after a resize. The two-second check.

    Chapter 46's debugging checklist item two: measure the pixel height of the
    smallest glyph your task requires, *after* preprocessing. Under about ten
    pixels, expect failure regardless of model quality — a model that cannot
    see a digit cannot reason about it.
    """
    return original_px * target_dim / original_dim


def resolution_report(
    height: int,
    width: int,
    *,
    p: int = DEFAULT_PATCH,
    pooling: tuple[int, ...] = (1, 2, 4),
    tile: int = DEFAULT_TILE,
    max_tiles: int = DEFAULT_MAX_TILES,
) -> str:
    """The table Chapter 46's exercise one asks for, printed.

    Token count and KV-cache bytes for one image at several pooling factors,
    plus the tiled alternative. State which cell you would ship.
    """
    lines = [f"image {height}x{width}, patch {p}"]
    naive = min(height, width)
    naive -= naive % p
    lines.append(f"  naive resize to {naive}x{naive}: {n_patches(naive, naive, p)} patches")
    for s in pooling:
        try:
            tokens = n_image_tokens(naive, naive, p, s)
        except ValueError:
            continue
        mib = kv_cache_bytes(tokens) / 2**20
        lines.append(f"    s={s}: {tokens:>6} tokens   {mib:>7.1f} MiB KV per request")
    grid = plan_tiles(height, width, tile=tile, max_tiles=max_tiles)
    lines.append(f"  tiled: {grid.render()}")
    for s in pooling:
        try:
            tokens = grid.n_tokens(p, s)
        except ValueError:
            continue
        mib = kv_cache_bytes(tokens) / 2**20
        lines.append(f"    s={s}: {tokens:>6} tokens   {mib:>7.1f} MiB KV per request")
    return "\n".join(lines)
