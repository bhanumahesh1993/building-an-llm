"""The gradient test: analytic backward against finite differences.

Chapters 3 (Deep Learning Foundations), 4 (PyTorch for LLM Development), and
11 (Transformer Blocks).

`torch.autograd.gradcheck` compares a layer's analytic gradients against
numerical ones computed by finite differences. It has one requirement people
miss: it must run in float64, because the finite-difference step in float32
is swamped by rounding error and the comparison becomes meaningless.

It is applied here to every hand-derived-backward module the book asks for:
RMSNorm, RoPE's rotation, and the reference attention matmul. All three
modules deliberately upcast low-precision inputs to at least float32 for
numerical stability (Ch2), and that upcast used to be an unconditional
`.float()` -- which silently *downcast* a float64 caller to float32 and
broke exactly this test. The fix (guard the cast so float64 stays float64)
lives in `llmbook/model/norm.py`, `rope.py`, and `attention.py`; this file is
what would have caught the regression.

Two more properties round out the file: the residual stream in `Block` is a
true identity when its two projections are zeroed (Ch11), and a residual
stack's gradient reaches its first layer at full strength while a plain
stack's has vanished by several orders of magnitude at depth 24 (Ch3) --
the empirical reason every model in this book is pre-norm with residuals.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from llmbook.model.attention import scaled_dot_product_attention_reference
from llmbook.model.block import Block
from llmbook.model.config import GPTConfig
from llmbook.model.norm import RMSNorm
from llmbook.model.rope import apply_rope

# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------


def test_rmsnorm_gradients_match_finite_differences() -> None:
    """The exact drill from Chapter 4's hands-on section."""
    torch.manual_seed(0)
    layer = RMSNorm(dim=8).double()  # float64 is mandatory
    x = torch.randn(2, 3, 8, dtype=torch.float64, requires_grad=True)  # (2, 3, 8)
    assert torch.autograd.gradcheck(layer, (x,), eps=1e-6, atol=1e-8)


def test_rmsnorm_output_has_unit_rms_when_gain_is_one() -> None:
    """RMSNorm does exactly what its name says: normalizes the RMS to 1.

    With `weight` at its default of all-ones, the output's root-mean-square
    along the feature axis must be 1 (up to the `eps` floor), independent of
    the input's own scale.
    """
    torch.manual_seed(1)
    layer = RMSNorm(dim=16)
    x = torch.randn(4, 5, 16) * 37.0  # arbitrary scale; RMSNorm must undo it
    y = layer(x)
    rms = y.pow(2).mean(dim=-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------


def test_rope_gradients_match_finite_differences() -> None:
    """`apply_rope` has no learned parameters, but its rotation must still
    backprop exactly: a wrong sign in the rotation would still pass a shape
    test and still fail every downstream loss, silently.
    """
    torch.manual_seed(0)
    b, h, t, d = 1, 2, 5, 8
    x = torch.randn(b, h, t, d, dtype=torch.float64, requires_grad=True)
    pos = torch.arange(t, dtype=torch.float64)
    inv_freq = 1.0 / (10_000.0 ** (torch.arange(0, d // 2, dtype=torch.float64) / (d // 2)))
    freqs = torch.outer(pos, inv_freq)  # (t, d/2)
    cos, sin = freqs.cos(), freqs.sin()

    def f(xx: Tensor) -> Tensor:
        return apply_rope(xx, cos, sin)

    assert torch.autograd.gradcheck(f, (x,), eps=1e-6, atol=1e-8)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


def test_attention_gradients_match_finite_differences() -> None:
    """The explicit-matmul attention reference, gradchecked end to end.

    This is the path Ch10 derives by hand and the path the flash backend is
    checked against, so it is the one that has to be right independent of
    whatever kernel `use_flash` ends up dispatching to.
    """
    torch.manual_seed(0)
    b, h, t, d = 1, 2, 4, 4
    q = torch.randn(b, h, t, d, dtype=torch.float64, requires_grad=True)
    k = torch.randn(b, h, t, d, dtype=torch.float64, requires_grad=True)
    v = torch.randn(b, h, t, d, dtype=torch.float64, requires_grad=True)

    def f(qq: Tensor, kk: Tensor, vv: Tensor) -> Tensor:
        return scaled_dot_product_attention_reference(qq, kk, vv, is_causal=True)

    assert torch.autograd.gradcheck(f, (q, k, v), eps=1e-6, atol=1e-8)


# ---------------------------------------------------------------------------
# Residual identity (Ch11)
# ---------------------------------------------------------------------------


def _tiny_block_config() -> GPTConfig:
    return GPTConfig(
        vocab_size=64,
        block_size=16,
        n_layer=1,
        n_head=2,
        n_embd=16,
        dropout=0.0,
        use_flash=False,
        bias=False,
    )


def test_block_residual_path_is_true_identity_when_zeroed() -> None:
    """Zero the two projections that write into the residual stream.

    `x = x + attn(norm(x))` and `x = x + mlp(norm(x))`: if both branch
    outputs are exactly zero, the block must return its input unchanged,
    bit for bit. A residual path that is silently rescaled anywhere --
    a stray norm, a missing `+`, a branch assigned instead of added -- would
    break this even though every shape test still passes.
    """
    torch.manual_seed(0)
    cfg = _tiny_block_config()
    block = Block(cfg, layer_idx=0)
    with torch.no_grad():
        block.attn.o_proj.weight.zero_()
        block.mlp.down_proj.weight.zero_()

    x = torch.randn(2, 5, cfg.n_embd)
    out, aux = block(x)
    assert torch.equal(out, x)
    assert aux.item() == 0.0


# ---------------------------------------------------------------------------
# Residual vs. plain gradient flow (Ch3)
# ---------------------------------------------------------------------------


def _stack_first_layer_grad_norm(depth: int, width: int, residual: bool) -> float:
    """First-layer gradient norm of a depth-`depth` tanh stack.

    `retain_grad` is necessary because PyTorch frees gradients for non-leaf
    tensors as soon as they are used, so without it every intermediate
    gradient would be `None` rather than the values this function reads.
    """
    torch.manual_seed(0)
    layers = [nn.Linear(width, width) for _ in range(depth)]
    x = torch.randn(4, width, requires_grad=True)
    h = x
    hidden_states = []
    for layer in layers:
        branch = torch.tanh(layer(h))
        h = h + branch if residual else branch
        h.retain_grad()
        hidden_states.append(h)
    hidden_states[-1].sum().backward()
    return float(hidden_states[0].grad.norm())


def test_residual_stack_preserves_gradient_flow_at_depth() -> None:
    """The empirical case for pre-norm residual blocks, made concrete.

    At depth 24 a plain stack's gradient has all but vanished by the time it
    reaches the first layer; a residual stack's has not. This is why a deep
    transformer trains at all without a warmup schedule doing all the work.
    """
    depth = 24
    plain = _stack_first_layer_grad_norm(depth, width=64, residual=False)
    residual = _stack_first_layer_grad_norm(depth, width=64, residual=True)
    assert plain > 0.0
    assert residual > plain * 100  # at least two orders of magnitude
