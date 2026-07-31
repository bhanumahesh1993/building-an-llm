"""Long-context extension, Chapter 45: RoPE scaling, masking, and the cache.

Chapter 45's own words on this file (line 270 of the chapter source):

    "The test is `tests/test_long_context.py` and it asserts four things.
    That every scaling scheme reduces to plain RoPE at `factor=1.0`, which
    proves each is a strict generalization. That YaRN's frequencies are
    unchanged on the fast channels and divided by the factor on the slow
    ones, checked against the rotation thresholds. That a windowed forward
    pass matches a full one exactly when the window is at least the sequence
    length, which pins the mask construction. And that sliding-window
    attention with a rolling cache produces logits identical to a full
    recompute over the same window, which is the cache-equivalence
    assertion from Chapter 35 applied to the bounded cache."

The chapter names the modules: `llmbook/model/rope.py` for the scaling
schemes, `llmbook/model/attention.py` for `sliding_window_mask` and
`block_sparse_mask`, and a bounded rolling cache in `llmbook/model/kv_cache.py`.

Only the first two properties have code to test. `sliding_window_mask`,
`block_sparse_mask`, and a bounded/rolling KV cache (as opposed to the
unbounded `KVCache` and the block-paged `PagedKVCache` that exist today) are
not present anywhere in `llmbook/model/`, `README.md`'s "Complete" status for
`llmbook/model/` notwithstanding. The two tests below for those properties
are `pytest.skip`, not omitted and not faked, so the gap stays visible in
every CI run instead of silently passing or silently disappearing from the
suite. Do not delete them if the mask/cache functions are added later without
checking they turn green.

`test_yarn_matches_the_rotation_thresholds` exists because building it caught
a real bug: the ramp blending `interpolated` and unmodified `inv_freq` was
inverted, so the *fast* (local, short-wavelength) channels were being
interpolated and the *slow* (global) channels were being left alone --
backwards from both this module's own docstring and the YaRN paper, and
exactly the kind of defect a rotation-threshold check catches and a
"does it run" check does not.
"""

from __future__ import annotations

import pytest
import torch

from llmbook.model.rope import (
    RotaryEmbedding,
    _yarn_correction_range,
    apply_rope_qk,
    compute_inv_freq,
)

HEAD_DIM = 64
THETA = 10_000.0


# ---------------------------------------------------------------------------
# Property 1: every scaling scheme reduces to plain RoPE at factor=1.0
# ---------------------------------------------------------------------------


def test_none_scaling_is_the_reference() -> None:
    inv_freq, scale = compute_inv_freq(HEAD_DIM, THETA, "none", 1.0)
    assert scale == 1.0
    assert inv_freq.shape == (HEAD_DIM // 2,)


@pytest.mark.parametrize("scaling", ["linear", "ntk", "yarn"])
def test_every_scaling_scheme_reduces_to_plain_rope_at_factor_one(
    scaling: str,
) -> None:
    """A strict generalization: turning the knob to its identity setting
    must reproduce the unscaled table exactly, not approximately by luck."""
    none_freq, _ = compute_inv_freq(HEAD_DIM, THETA, "none", 1.0)
    kwargs = {"original_ctx": 512} if scaling == "yarn" else {}
    scaled_freq, _ = compute_inv_freq(HEAD_DIM, THETA, scaling, 1.0, **kwargs)
    torch.testing.assert_close(scaled_freq, none_freq)


def test_rotary_embedding_module_agrees_at_factor_one() -> None:
    """The same property, through the `nn.Module` wrapper the model actually
    uses, not just the free function."""
    plain = RotaryEmbedding(HEAD_DIM, max_seq_len=64, theta=THETA, scaling="none")
    linear = RotaryEmbedding(
        HEAD_DIM, max_seq_len=64, theta=THETA, scaling="linear", factor=1.0
    )
    cos_p, sin_p = plain(seq_len=64)
    cos_l, sin_l = linear(seq_len=64)
    torch.testing.assert_close(cos_p, cos_l)
    torch.testing.assert_close(sin_p, sin_l)


# ---------------------------------------------------------------------------
# Property 2: YaRN leaves fast channels alone, interpolates slow ones
# ---------------------------------------------------------------------------


def test_yarn_matches_the_rotation_thresholds() -> None:
    """Channels below the low-rotation threshold (fast, local, short
    wavelength) must be bit-for-bit unchanged; channels above the
    high-rotation threshold (slow, global, long wavelength) must be divided
    by the scaling factor exactly, matching linear interpolation there.

    This is the test that would have caught the ramp-direction bug: with it
    inverted, this assertion fails outright rather than passing on a
    plausible-looking number.
    """
    original_ctx = 512
    factor = 4.0
    beta_fast, beta_slow = 32.0, 1.0
    low, high = _yarn_correction_range(
        beta_fast, beta_slow, HEAD_DIM, THETA, original_ctx
    )
    assert 0 <= low < high < HEAD_DIM // 2, "the thresholds must bracket real channels"

    none_freq, _ = compute_inv_freq(HEAD_DIM, THETA, "none", 1.0)
    yarn_freq, attn_scale = compute_inv_freq(
        HEAD_DIM, THETA, "yarn", factor, original_ctx,
        beta_fast=beta_fast, beta_slow=beta_slow,
    )

    # Fast channels (index <= low): left alone.
    torch.testing.assert_close(yarn_freq[: low + 1], none_freq[: low + 1])
    # Slow channels (index >= high): divided by the factor, same as `linear`.
    torch.testing.assert_close(yarn_freq[high:], none_freq[high:] / factor)
    # YaRN's attention temperature only engages when there is real scaling
    # to compensate for.
    assert attn_scale > 1.0


def test_yarn_ramp_is_monotonic_between_the_thresholds() -> None:
    """Between the two thresholds the scaling transitions smoothly from
    "unchanged" to "fully interpolated" -- a real ramp, not a step that
    happens to land in the right place at the two ends tested above."""
    original_ctx, factor = 512, 8.0
    none_freq, _ = compute_inv_freq(HEAD_DIM, THETA, "none", 1.0)
    yarn_freq, _ = compute_inv_freq(HEAD_DIM, THETA, "yarn", factor, original_ctx)
    ratio = none_freq / yarn_freq  # 1.0 where unchanged, `factor` where interpolated
    diffs = ratio[1:] - ratio[:-1]
    assert torch.all(diffs >= -1e-6), "the ramp must not reverse direction"
    assert ratio.min() == pytest.approx(1.0, abs=1e-4)
    assert ratio.max() == pytest.approx(factor, abs=1e-3)


def test_yarn_at_factor_one_cannot_reveal_the_ramp_direction() -> None:
    """Documents why property 1 alone would not have caught the ramp bug:
    at `factor=1.0`, `interpolated == inv_freq`, so *any* blend of the two
    -- ramp, `1 - ramp`, or garbage -- returns the same tensor. The
    rotation-threshold test above is the one doing the real work."""
    freq_factor_one, _ = compute_inv_freq(HEAD_DIM, THETA, "yarn", 1.0, 512)
    none_freq, _ = compute_inv_freq(HEAD_DIM, THETA, "none", 1.0)
    torch.testing.assert_close(freq_factor_one, none_freq)


def test_yarn_requires_an_original_context() -> None:
    with pytest.raises(ValueError, match="rope_original_block_size"):
        compute_inv_freq(HEAD_DIM, THETA, "yarn", 4.0, original_ctx=None)


def test_apply_rope_qk_uses_the_yarn_table_consistently() -> None:
    """Sanity check that the corrected table still produces unit rotations
    (RoPE must not change vector norms) once it reaches `apply_rope_qk`."""
    rope = RotaryEmbedding(
        HEAD_DIM, max_seq_len=64, theta=THETA, scaling="yarn", factor=4.0,
        original_ctx=32,
    )
    cos, sin = rope(seq_len=64)
    q = torch.randn(1, 2, 64, HEAD_DIM)
    k = torch.randn(1, 2, 64, HEAD_DIM)
    q_rot, k_rot = apply_rope_qk(q, k, cos, sin)
    torch.testing.assert_close(q_rot.norm(dim=-1), q.norm(dim=-1), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(k_rot.norm(dim=-1), k.norm(dim=-1), rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# Property 3: a windowed forward pass matches a full one when window >= T
# ---------------------------------------------------------------------------


def test_windowed_forward_matches_full_when_window_covers_the_sequence() -> None:
    pytest.skip(
        "no sliding-window mask exists to test: `llmbook/model/attention.py` "
        "has no `sliding_window_mask` or `block_sparse_mask` (only the dense "
        "causal mask in `CausalSelfAttention` and the MLA path exist). "
        "Chapter 45 (line 270) names this test asserting that a windowed "
        "forward pass matches a full one exactly when the window is at "
        "least the sequence length; there is currently no windowed forward "
        "pass to compare against one. See the module docstring."
    )


# ---------------------------------------------------------------------------
# Property 4: sliding-window attention with a rolling cache == full recompute
# ---------------------------------------------------------------------------


def test_sliding_window_cache_matches_full_recompute_over_the_same_window() -> None:
    pytest.skip(
        "no bounded/rolling KV cache exists to test: `llmbook/model/kv_cache.py` "
        "has `KVCache` (unbounded, up to `max_seq_len`) and `PagedKVCache` "
        "(block-paged, for serving) but nothing that evicts the oldest "
        "entries to stay within a fixed window. Chapter 45 (line 270) names "
        "this test as the cache-equivalence assertion from Chapter 35 "
        "applied to a bounded cache; there is no bounded cache to apply it "
        "to. See the module docstring."
    )
