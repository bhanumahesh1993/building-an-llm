"""Tiled attention must equal the reference. Part II, Chapter 21.

FlashAttention is not a different function. It computes exactly what naive
attention computes and wins on memory traffic. A tiled kernel that disagrees
with the reference is not an optimization; it is a different model, and the
difference will not show up as an error.
"""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from llmbook.model.flash_triton import (
    flash_attn_triton,
    scaled_dot_product_attention_reference,
    triton_available,
)


def test_reference_matches_pytorch_sdpa() -> None:
    """The book's reference must agree with the framework it explains."""
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 48, 16, dtype=torch.float64) for _ in range(3))
    ours = scaled_dot_product_attention_reference(q, k, v, is_causal=True)
    theirs = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(ours, theirs, rtol=1e-6, atol=1e-6)


def test_non_causal_also_matches() -> None:
    torch.manual_seed(1)
    q, k, v = (torch.randn(1, 2, 32, 16, dtype=torch.float64) for _ in range(3))
    ours = scaled_dot_product_attention_reference(q, k, v, is_causal=False)
    theirs = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    torch.testing.assert_close(ours, theirs, rtol=1e-6, atol=1e-6)


def test_dispatch_agrees_with_reference_on_this_machine() -> None:
    """Whatever path `flash_attn_triton` takes here, it must be correct.

    On CUDA with Triton this exercises the kernel; everywhere else it
    exercises the documented fallback. Either way the answer is pinned.
    """
    torch.manual_seed(2)
    dtype = torch.float32
    q, k, v = (torch.randn(2, 2, 32, 16, dtype=dtype) for _ in range(3))
    got = flash_attn_triton(q, k, v, causal=True)
    ref = scaled_dot_product_attention_reference(q, k, v, is_causal=True)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


def test_reference_is_stable_on_large_logits() -> None:
    """The running-max trick is what keeps a tiled softmax finite."""
    torch.manual_seed(3)
    q = torch.randn(1, 1, 16, 8, dtype=torch.float64) * 50
    k = torch.randn(1, 1, 16, 8, dtype=torch.float64) * 50
    v = torch.randn(1, 1, 16, 8, dtype=torch.float64)
    out = scaled_dot_product_attention_reference(q, k, v, is_causal=True)
    assert torch.isfinite(out).all()


def test_causality_holds_in_the_reference() -> None:
    """A tiled implementation is an easy place to lose the mask."""
    torch.manual_seed(4)
    q, k, v = (torch.randn(1, 1, 12, 8, dtype=torch.float64) for _ in range(3))
    base = scaled_dot_product_attention_reference(q, k, v, is_causal=True)
    k2, v2 = k.clone(), v.clone()
    k2[:, :, 6:] += 10.0
    v2[:, :, 6:] += 10.0
    after = scaled_dot_product_attention_reference(q, k2, v2, is_causal=True)
    torch.testing.assert_close(base[:, :, :6], after[:, :, :6])


@pytest.mark.skipif(
    not triton_available(), reason="Triton and a CUDA device are required"
)
def test_triton_kernel_matches_reference_on_gpu() -> None:
    torch.manual_seed(5)
    q, k, v = (torch.randn(2, 4, 64, 32, device="cuda") for _ in range(3))
    fused = flash_attn_triton(q, k, v, causal=True)
    ref = scaled_dot_product_attention_reference(q, k, v, is_causal=True)
    torch.testing.assert_close(fused, ref, rtol=1e-2, atol=1e-2)
