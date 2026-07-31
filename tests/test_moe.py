"""Mixture-of-experts routing. Part III, Chapter 44.

Two properties matter and both break silently: the router must select exactly
k experts per token, and dispatch/combine must conserve tokens. A layer that
drops tokens trains a model that is quietly missing gradient.
"""

from __future__ import annotations

import pytest
import torch

from llmbook.model import GPTConfig
from llmbook.model.moe import MoE, TopKRouter, load_balance_cv


def moe_config(**kw: object) -> GPTConfig:
    base = {
        "vocab_size": 64, "block_size": 32, "n_layer": 2, "n_head": 2,
        "n_embd": 32, "dropout": 0.0, "use_flash": False,
        "moe": True, "moe_n_expert": 8, "moe_top_k": 2,
    }
    base.update(kw)
    return GPTConfig(**base)  # type: ignore[arg-type]


@pytest.fixture()
def router() -> TopKRouter:
    torch.manual_seed(0)
    return TopKRouter(moe_config())


def test_router_selects_exactly_k(router: TopKRouter) -> None:
    out = router(torch.randn(64, 32))
    assert out.indices.shape[-1] == 2
    # Distinct experts per token: selecting one twice halves capacity.
    for row in out.indices.view(-1, 2):
        assert row[0] != row[1]


def test_router_weights_sum_to_one(router: TopKRouter) -> None:
    out = router(torch.randn(64, 32))
    torch.testing.assert_close(
        out.weights.sum(-1), torch.ones(out.weights.size(0)),
        rtol=1e-5, atol=1e-5,
    )


def test_router_indices_are_in_range(router: TopKRouter) -> None:
    out = router(torch.randn(64, 32))
    assert int(out.indices.min()) >= 0
    assert int(out.indices.max()) < 8


def test_tokens_are_conserved_through_the_layer() -> None:
    """Every token in must be a token out: same shape, all finite."""
    torch.manual_seed(2)
    moe = MoE(moe_config()).eval()
    x = torch.randn(3, 12, 32)
    with torch.no_grad():
        y, aux = moe(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    assert torch.isfinite(aux).all()


def test_balance_metric_reports_a_number() -> None:
    """load_balance_cv summarizes routing spread across a whole model."""
    torch.manual_seed(4)
    moe = MoE(moe_config()).eval()
    with torch.no_grad():
        moe(torch.randn(4, 16, 32))
    cv = load_balance_cv(moe)
    assert cv >= 0.0
    assert cv == cv  # not NaN


def _coefficient_of_variation(load: torch.Tensor) -> float:
    return float(load.std(unbiased=False) / load.mean().clamp_min(1e-9))


def test_balance_bias_converges_toward_uniform_load() -> None:
    """The aux-free bias update, run against a deliberately imbalanced start.

    Chapter 44: "the bias update drives a deliberately imbalanced router back
    toward uniform within a bounded number of steps." Expert 0's bias is
    pinned far above the rest so it wins almost every top-k slot; repeated
    (forward, update_bias) rounds on a fixed batch must bring load back
    toward uniform, not merely fail to make it worse.
    """
    torch.manual_seed(0)
    cfg = moe_config(moe_n_expert=8, moe_top_k=2, moe_bias_update_rate=0.01)
    router = TopKRouter(cfg)
    x = torch.randn(512, 32)

    with torch.no_grad():
        router.expert_bias[0] = 5.0  # force the imbalance

    first_cv = _coefficient_of_variation(router(x).load)
    assert first_cv > 0.5, "the forced imbalance did not take"

    for _ in range(400):
        out = router(x)
        router.update_bias(out.load)

    last_cv = _coefficient_of_variation(router(x).load)
    assert last_cv < first_cv
    assert last_cv < 0.2  # well below collapse territory


def test_balance_bias_does_not_change_output_for_a_fixed_selection() -> None:
    """The bias steers *selection*; it must never touch the *weighting*.

    Chapter 44's separation argument: `expert_bias` only perturbs the scores
    used by `topk` to choose experts. The combine weights come from the
    unbiased softmax probabilities, so as long as two bias settings select
    the same experts for every token, the MoE layer's output must be
    bit-identical -- not merely close -- because the two forward passes then
    execute the exact same arithmetic.
    """
    torch.manual_seed(1)
    moe = MoE(moe_config()).eval()
    x = torch.randn(4, 6, 32)

    with torch.no_grad():
        moe.router.expert_bias.zero_()
        y_zero, _ = moe(x)
        indices_zero = moe.last_router_output.indices.clone()

        # A perturbation far too small to flip any top-k ranking (softmax
        # probability gaps on random logits are orders of magnitude larger).
        moe.router.expert_bias.copy_(torch.randn(moe.n_expert) * 1e-6)
        y_perturbed, _ = moe(x)
        indices_perturbed = moe.last_router_output.indices

    assert torch.equal(indices_zero, indices_perturbed), "selection changed"
    assert torch.equal(y_zero, y_perturbed)
