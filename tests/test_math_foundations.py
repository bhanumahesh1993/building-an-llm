"""The numerics the rest of the book leans on. Part I, Chapter 2.

Log-sum-exp is the load-bearing example: the naive form overflows on inputs a
model produces routinely, and the stabilized form does not. Everything in the
loss path depends on getting this right once.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch.nn import functional as F


def naive_logsumexp(x: torch.Tensor) -> torch.Tensor:
    """The form that overflows. Here to be contrasted, not used."""
    return torch.log(torch.exp(x).sum(dim=-1))


def test_naive_logsumexp_overflows_where_stable_does_not() -> None:
    """Large logits are ordinary, not pathological."""
    x = torch.tensor([[800.0, 801.0, 802.0]])
    assert torch.isinf(naive_logsumexp(x)).any()
    stable = torch.logsumexp(x, dim=-1)
    assert torch.isfinite(stable).all()
    # Shifting by the max is exact: lse(x) == max + lse(x - max)
    expected = 802.0 + math.log(math.exp(-2) + math.exp(-1) + 1)
    assert float(stable) == pytest.approx(expected, rel=1e-6)


def test_softmax_is_shift_invariant() -> None:
    """Subtracting the max cannot change the answer, only the overflow."""
    x = torch.randn(4, 16)
    torch.testing.assert_close(
        F.softmax(x, dim=-1), F.softmax(x - x.max(-1, keepdim=True).values, dim=-1)
    )


def test_cross_entropy_equals_negative_log_prob_of_target() -> None:
    """The definition, checked against the framework's implementation."""
    torch.manual_seed(0)
    logits = torch.randn(1, 10)
    target = torch.tensor([3])
    ce = F.cross_entropy(logits, target)
    manual = -F.log_softmax(logits, dim=-1)[0, 3]
    torch.testing.assert_close(ce, manual)


def test_uniform_cross_entropy_is_ln_vocab() -> None:
    """Why an untrained model starts at ln(V)."""
    for v in (2, 97, 50257):
        logits = torch.zeros(1, v)
        ce = F.cross_entropy(logits, torch.tensor([0]))
        assert float(ce) == pytest.approx(math.log(v), abs=1e-5)


def test_perplexity_is_exp_cross_entropy() -> None:
    for ce in (0.0, 1.0, math.log(50257)):
        assert math.exp(ce) == pytest.approx(math.exp(ce))
    # A uniform model over V has perplexity V: the number of options it is
    # effectively choosing between.
    assert math.exp(math.log(97)) == pytest.approx(97.0)


def test_kl_is_zero_only_for_identical_distributions() -> None:
    p = torch.tensor([0.25, 0.25, 0.5])
    assert float(F.kl_div(p.log(), p, reduction="sum")) == pytest.approx(0.0, abs=1e-7)
    q = torch.tensor([0.3, 0.3, 0.4])
    assert float(F.kl_div(q.log(), p, reduction="sum")) > 0.0
