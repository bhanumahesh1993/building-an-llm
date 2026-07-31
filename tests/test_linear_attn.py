"""Linear attention: the chunkwise form must be the recurrence.

Chapter 49 (Emerging Architectures).

An optimized linear-attention path that does not match its own reference
implementation is the most common failure in this area and the easiest to
miss: the loss barely moves, so training looks fine, and the deployed model
produces different text. So the equivalence is a test rather than an argument,
checked in float64 across several chunk lengths, and chunk length 1 has to
reduce exactly to the sequential form.

Two further properties, both of which the architecture's case rests on: the
state does not grow with the sequence, and the delta rule *overwrites* a
repeated key rather than accumulating on it.
"""

from __future__ import annotations

import pytest
import torch

from llmbook.model import GPTConfig
from llmbook.model.hybrid import HybridConfig, HybridStack, layer_types
from llmbook.model.linear_attn import (
    GatedDeltaAttention,
    LinearAttentionConfig,
    gated_delta_chunkwise,
    gated_delta_recurrent,
)


def make_inputs(
    t: int = 48, dk: int = 8, dv: int = 6, decay: str = "mild", seed: int = 0
) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(seed)
    b, h = 2, 3
    kw = {"dtype": torch.float64}
    q = torch.randn(b, h, t, dk, **kw)
    k = torch.nn.functional.normalize(torch.randn(b, h, t, dk, **kw), dim=-1)
    v = torch.randn(b, h, t, dv, **kw)
    if decay == "mild":
        g = torch.rand(b, h, t, dk, **kw) * 0.4 + 0.6
    else:
        # The bounded scaled-sigmoid parameterization: log-decay in (-5, 0),
        # so a factor of up to e**-5 per step. This is the range that
        # underflows fp32 if the chunkwise form divides by the cumulative
        # product instead of subtracting logs.
        g = torch.exp(-5.0 * torch.rand(b, h, t, dk, **kw))
    beta = torch.rand(b, h, t, 1, **kw)
    return q, k, v, g, beta


@pytest.mark.parametrize("chunk", [1, 16, 64])
def test_chunkwise_equals_recurrent(chunk: int) -> None:
    q, k, v, g, beta = make_inputs()
    want = gated_delta_recurrent(q, k, v, g, beta)
    got = gated_delta_chunkwise(q, k, v, g, beta, chunk=chunk)
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, rtol=0, atol=1e-10)


@pytest.mark.parametrize("chunk", [1, 7, 16])
def test_chunkwise_equals_recurrent_under_strong_decay(chunk: int) -> None:
    """The bounded parameterization is where the dynamic range bites."""
    q, k, v, g, beta = make_inputs(decay="strong")
    want = gated_delta_recurrent(q, k, v, g, beta)
    got = gated_delta_chunkwise(q, k, v, g, beta, chunk=chunk)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-10)


def test_ragged_last_chunk() -> None:
    """A sequence length that is not a multiple of the chunk still matches."""
    q, k, v, g, beta = make_inputs(t=37)
    want = gated_delta_recurrent(q, k, v, g, beta)
    got = gated_delta_chunkwise(q, k, v, g, beta, chunk=16)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-10)


def test_state_is_constant_in_t() -> None:
    """The state is a (dk, dv) matrix per head, whatever T is.

    That is the entire memory argument for the family, so it is checked
    against the layer's own accounting rather than against a peak-memory
    measurement, which on CPU is dominated by allocator behaviour and would
    make the test flaky for reasons that have nothing to do with the claim.
    """
    layer = GatedDeltaAttention(
        LinearAttentionConfig(n_embd=32, n_head=2, head_dim=16, chunk=16)
    ).eval()
    short = layer.state_bytes()
    with torch.no_grad():
        layer(torch.randn(1, 512, 32))
        layer(torch.randn(1, 2048, 32))
    assert layer.state_bytes() == short
    assert short == 1 * 2 * 16 * 16 * 2


def test_delta_overwrites() -> None:
    """Write two values at one key; the second retrieval is the second value.

    Additive linear attention returns their sum, which is the failure the
    delta rule exists to fix. With no decay and a write strength of 1, the
    update is a projection: it removes exactly what the key already retrieves
    before writing.
    """
    torch.manual_seed(0)
    b, h, dk, dv = 1, 1, 4, 3
    key = torch.nn.functional.normalize(torch.randn(1, dk, dtype=torch.float64), dim=-1)
    v1 = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    v2 = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64)

    k = key.repeat(3, 1).reshape(b, h, 3, dk)              # (1,1,3,dk)
    v = torch.cat([v1, v2, torch.zeros_like(v1)]).reshape(b, h, 3, dv)
    q = k.clone()                                          # query the same key
    g = torch.ones(b, h, 3, dk, dtype=torch.float64)       # no decay
    # Full write for the two writes, zero for the third step, which is
    # therefore a pure read of whatever the state holds.
    beta = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64).reshape(b, h, 3, 1)

    out = gated_delta_recurrent(q, k, v, g, beta)          # (1,1,3,dv)
    read_back = out[0, 0, 2]                               # after both writes
    torch.testing.assert_close(read_back, v2[0], rtol=0, atol=1e-10)
    # The additive form would have returned v1 + v2 here.
    assert not torch.allclose(read_back, (v1 + v2)[0])


def test_decay_parameterizations_stay_in_range() -> None:
    """The bounded form confines the per-step factor; the unbounded one does not.

    Chapter 49's transferable lesson is that a parameterization choice can be
    a kernel-performance decision in disguise, and this is the measurement
    that makes it checkable at any scale.
    """
    torch.manual_seed(0)
    x = torch.randn(1, 64, 32) * 6.0
    bounded = GatedDeltaAttention(
        LinearAttentionConfig(n_embd=32, n_head=2, head_dim=16, decay_param="sigmoid")
    ).eval()
    with torch.no_grad():
        g = bounded.decay(x)
    assert float(g.min()) >= torch.exp(torch.tensor(-5.0)) - 1e-6
    assert float(g.max()) <= 1.0

    unbounded = GatedDeltaAttention(
        LinearAttentionConfig(n_embd=32, n_head=2, head_dim=16, decay_param="softplus")
    ).eval()
    with torch.no_grad():
        g2 = unbounded.decay(x)
    assert float(g2.max()) <= 1.0
    assert float(g2.min()) >= 0.0


def test_layer_forward_shape_and_paths_agree() -> None:
    layer = GatedDeltaAttention(
        LinearAttentionConfig(n_embd=32, n_head=2, head_dim=16, chunk=8)
    ).eval().double()
    x = torch.randn(2, 24, 32, dtype=torch.float64)
    with torch.no_grad():
        fast = layer(x, use_chunkwise=True)
        slow = layer(x, use_chunkwise=False)
    assert fast.shape == (2, 24, 32)
    torch.testing.assert_close(fast, slow, rtol=0, atol=1e-9)


# ---------------------------------------------------------------------------
# The hybrid stack (Chapter 49's actual result)
# ---------------------------------------------------------------------------


def test_layer_types_place_one_full_layer_per_period() -> None:
    kinds = layer_types(12, period=4, final_global=True)
    assert kinds.count("full") == 3
    assert [i for i, kind in enumerate(kinds) if kind == "full"] == [3, 7, 11]


def test_kv_cache_scales_with_ratio() -> None:
    """A 3-to-1 hybrid's KV cache is one quarter of full attention's.

    This is the claim the whole architecture is built on, and unlike
    everything else in Chapter 49 it is checkable at any scale, because it is
    arithmetic rather than a measurement.
    """
    model = GPTConfig(
        vocab_size=97, block_size=1024, n_layer=12, n_head=4, n_embd=64
    )
    hybrid = HybridConfig(model=model, period=4, final_global=True)
    assert hybrid.n_full() == 3
    full_bytes = model.kv_cache_bytes(1024)
    assert hybrid.kv_cache_bytes(1024) == pytest.approx(full_bytes / 4)
    # The control: period 1 is a plain transformer and must cost the same.
    dense = HybridConfig(model=model, period=1)
    assert dense.kv_cache_bytes(1024) == full_bytes


def test_hybrid_stack_allocates_cache_slots_only_for_full_layers() -> None:
    """A cache with one slot per layer would give a hybrid a full-attention
    memory profile while the config still claimed a quarter."""
    model = GPTConfig(
        vocab_size=97, block_size=64, n_layer=8, n_head=2, n_embd=32,
        use_flash=False,
    )
    stack = HybridStack(HybridConfig(model=model, period=4)).eval()
    assert stack.n_cache_layers == 2
    cache = stack.make_cache(1, 64)
    assert cache.n_layer == 2


def test_hybrid_stack_forward_and_decode() -> None:
    model = GPTConfig(
        vocab_size=97, block_size=64, n_layer=8, n_head=2, n_embd=32,
        use_flash=False,
    )
    stack = HybridStack(HybridConfig(model=model, period=4)).eval()
    x = torch.randn(2, 16, 32)
    with torch.no_grad():
        out = stack(x)
    assert out.shape == (2, 16, 32)

    cache = stack.make_cache(2, 64)
    with torch.no_grad():
        stack(x[:, :8], cache=cache, start_pos=0)
        step = stack(x[:, 8:9], cache=cache, start_pos=8)
    assert step.shape == (2, 1, 32)
