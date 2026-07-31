"""RoPE's defining property, and what happens when you stretch it.

Chapter 9 (Embeddings and Position).

Four assertions, the ones Chapter 9 names for `tests/test_rope.py`:

  * **Relative-offset invariance**, the property the whole derivation exists
    for: for random q and k and any shift s, the dot product of
    `apply_rope(q, m)` and `apply_rope(k, n)` matches that of
    `apply_rope(q, m+s)` and `apply_rope(k, n+s)` to within 1e-5. This fails
    immediately if the pairing convention or the rotation's sign is wrong.
  * **Norm preservation** -- a rotation cannot change a vector's length.
  * **Position zero is the identity** -- no rotation at all.
  * **Cached decode matches a full forward pass**: rotating one new token at
    its absolute position must equal the rotation that token would have
    gotten inside a full-sequence forward pass.

A fifth group checks the long-context scalings (Ch45's config lives here
already, since it is two fields on the same `RotaryEmbedding`): NTK and YaRN
both stretch the slow-varying channels monotonically with the scaling
factor.
"""

from __future__ import annotations

import pytest
import torch

from llmbook.model.rope import RotaryEmbedding, apply_rope, compute_inv_freq

# ---------------------------------------------------------------------------
# The defining property
# ---------------------------------------------------------------------------


def test_relative_offset_invariance() -> None:
    """Only the gap m - n matters, not the absolute positions."""
    torch.manual_seed(0)
    head_dim = 16
    rope = RotaryEmbedding(head_dim=head_dim, max_seq_len=512)
    q = torch.randn(1, 1, 1, head_dim)
    k = torch.randn(1, 1, 1, head_dim)

    def rotated_dot(pos_q: int, pos_k: int) -> float:
        cos_q, sin_q = rope(1, start_pos=pos_q)
        cos_k, sin_k = rope(1, start_pos=pos_k)
        qr = apply_rope(q, cos_q, sin_q)
        kr = apply_rope(k, cos_k, sin_k)
        return float((qr * kr).sum())

    m, n, s = 5, 30, 47
    base = rotated_dot(m, n)
    shifted = rotated_dot(m + s, n + s)
    assert base == pytest.approx(shifted, abs=1e-5)


def test_dot_product_depends_only_on_relative_position() -> None:
    """The same property, checked across many offsets and start positions at
    once: every (query, key) pair separated by a fixed offset must score
    identically, regardless of where in the sequence the pair sits.
    """
    torch.manual_seed(1)
    head_dim, seq = 32, 24
    rope = RotaryEmbedding(head_dim=head_dim, max_seq_len=64)
    cos, sin = rope(seq)

    q = torch.randn(1, 1, 1, head_dim).expand(1, 1, seq, head_dim).contiguous()
    k = torch.randn(1, 1, 1, head_dim).expand(1, 1, seq, head_dim).contiguous()
    qr, kr = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

    for offset in (1, 3, 7):
        scores = [
            float((qr[0, 0, i + offset] * kr[0, 0, i]).sum())
            for i in range(seq - offset)
        ]
        assert max(scores) - min(scores) < 1e-4, (
            f"offset {offset}: score drifts with absolute position"
        )


# ---------------------------------------------------------------------------
# Norm preservation
# ---------------------------------------------------------------------------


def test_rotation_preserves_norm() -> None:
    """A rotation is length-preserving by definition; the code must be too."""
    torch.manual_seed(2)
    head_dim = 8
    rope = RotaryEmbedding(head_dim=head_dim, max_seq_len=64)
    x = torch.randn(2, 3, 20, head_dim)
    cos, sin = rope(20, start_pos=0)
    y = apply_rope(x, cos, sin)
    torch.testing.assert_close(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Identity at position zero
# ---------------------------------------------------------------------------


def test_position_zero_is_identity() -> None:
    """No rotation has happened yet at the first position."""
    torch.manual_seed(3)
    head_dim = 8
    rope = RotaryEmbedding(head_dim=head_dim, max_seq_len=64)
    x = torch.randn(1, 2, 1, head_dim)
    cos0, sin0 = rope(1, start_pos=0)
    y = apply_rope(x, cos0, sin0)
    torch.testing.assert_close(x, y)


# ---------------------------------------------------------------------------
# Cached decode == full forward pass
# ---------------------------------------------------------------------------


def test_start_pos_shifts_the_angles() -> None:
    """Incremental decode must continue the rotation, not restart it."""
    rope = RotaryEmbedding(head_dim=16, max_seq_len=32)
    full_cos, full_sin = rope(8)
    tail_cos, tail_sin = rope(4, start_pos=4)
    torch.testing.assert_close(full_cos[4:], tail_cos)
    torch.testing.assert_close(full_sin[4:], tail_sin)


def test_incremental_rotation_matches_full_forward() -> None:
    """Rotating one token at a time at its absolute position is the same as
    rotating the whole sequence at once. This is the property the KV cache
    (Ch35) depends on: cached keys are rotated once, at their true position,
    and never re-rotated.
    """
    torch.manual_seed(4)
    head_dim = 8
    rope = RotaryEmbedding(head_dim=head_dim, max_seq_len=64)
    t = 12
    x = torch.randn(1, 2, t, head_dim)

    cos_full, sin_full = rope(t, start_pos=0)
    full = apply_rope(x, cos_full, sin_full)

    stepwise = []
    for pos in range(t):
        cos_t, sin_t = rope(1, start_pos=pos)
        stepwise.append(apply_rope(x[:, :, pos : pos + 1], cos_t, sin_t))
    incremental = torch.cat(stepwise, dim=2)

    torch.testing.assert_close(full, incremental)


# ---------------------------------------------------------------------------
# Base frequencies
# ---------------------------------------------------------------------------


def test_inv_freq_is_monotonically_decreasing() -> None:
    """Early pairs rotate fast (fine position), late pairs slow (coarse)."""
    inv, _ = compute_inv_freq(head_dim=64, theta=10_000.0)
    assert torch.all(inv[:-1] > inv[1:])


def test_larger_theta_slows_rotation() -> None:
    """Raising theta is how context extension buys a longer usable range."""
    base, _ = compute_inv_freq(head_dim=64, theta=10_000.0)
    scaled, _ = compute_inv_freq(head_dim=64, theta=1_000_000.0)
    assert torch.all(scaled <= base + 1e-12)
    assert float(scaled.sum()) < float(base.sum())


# ---------------------------------------------------------------------------
# Long-context scaling is monotonic
# ---------------------------------------------------------------------------


def test_linear_scaling_shrinks_inv_freq_monotonically() -> None:
    """Position interpolation divides every frequency by `factor`.

    A larger factor must stretch every channel further, i.e. shrink every
    entry of `inv_freq`, never grow one back -- growing one back would mean
    the model sees two different training-time positions as identical.
    """
    head_dim = 32
    prev: torch.Tensor | None = None
    for factor in (1.0, 2.0, 4.0, 8.0):
        inv_freq, scale = compute_inv_freq(head_dim, scaling="linear", factor=factor)
        assert scale == 1.0  # linear scaling touches frequencies only
        if prev is not None:
            assert torch.all(inv_freq <= prev + 1e-12)
        prev = inv_freq


def test_ntk_scaling_stretches_the_slowest_channel_monotonically() -> None:
    """NTK raises the base instead of dividing, which stretches the slow
    (long-wavelength) channels more than the fast ones. The slowest channel
    is the clearest signal: it must shrink monotonically with `factor`.
    """
    head_dim = 32
    prev: float | None = None
    for factor in (1.0, 2.0, 4.0, 8.0):
        inv_freq, scale = compute_inv_freq(head_dim, scaling="ntk", factor=factor)
        assert scale == 1.0  # NTK, unlike YaRN, does not touch attention scale
        slowest = float(inv_freq[-1])
        if prev is not None:
            assert slowest <= prev + 1e-12
        prev = slowest


def test_yarn_attention_temperature_increases_monotonically() -> None:
    """YaRN's `attention_scale` compensates for the longer context; the
    compensation must grow as the context is stretched further, or it is
    solving less of the problem at a larger factor than at a smaller one.
    """
    head_dim = 32
    prev: float | None = None
    for factor in (1.0, 2.0, 4.0, 8.0):
        _, scale = compute_inv_freq(
            head_dim, scaling="yarn", factor=factor, original_ctx=64
        )
        if prev is not None:
            assert scale >= prev - 1e-12
        prev = scale


def test_yarn_reduces_to_identity_at_factor_one() -> None:
    """Factor 1.0 is "no extension"; YaRN must agree with unscaled RoPE."""
    head_dim = 32
    plain, plain_scale = compute_inv_freq(head_dim, scaling="none")
    yarn, yarn_scale = compute_inv_freq(
        head_dim, scaling="yarn", factor=1.0, original_ctx=64
    )
    torch.testing.assert_close(plain, yarn)
    assert plain_scale == pytest.approx(yarn_scale)
