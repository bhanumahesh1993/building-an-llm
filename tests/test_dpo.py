"""The DPO family, pinned on the properties the algebra guarantees.

Chapter 30. Start with the log 2 assertion; if it does not hold, nothing
downstream is worth reading.

  * the loss is exactly log 2 when the policy equals the reference
  * the loss is invariant to adding a constant to both reference log-probs,
    which is the partition-function cancellation and which fails the moment
    someone normalizes one branch and not the other
  * the gradient raises the chosen and lowers the rejected, checked numerically
  * SimPO's loss is unchanged when both completions are doubled in length with
    identical per-token probabilities, while DPO's is not
  * IPO, KTO, ORPO, SimPO and CPO all differ from DPO on the same batch
"""

from __future__ import annotations

import math

import pytest
import torch

from llmbook.model import GPT, GPTConfig
from llmbook.posttrain.dpo import (
    LOG_TWO,
    VARIANTS,
    DPOConfig,
    LogProbs,
    completion_lengths,
    dpo_loss,
    logprobs_from_batch,
    margin_stats,
    precompute_reference_logprobs,
    preference_loss,
    seq_logprob,
    variant_summary,
)

VOCAB = 32


def tiny_gpt(seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    return GPT(
        GPTConfig(
            vocab_size=VOCAB, block_size=32, n_layer=2, n_head=2, n_embd=32,
            dropout=0.0, use_flash=False,
        )
    )


def logprobs(
    pi_w: list[float],
    pi_l: list[float],
    ref_w: list[float] | None = None,
    ref_l: list[float] | None = None,
    len_w: float = 10.0,
    len_l: float = 10.0,
) -> LogProbs:
    n = len(pi_w)
    return LogProbs(
        pi_w=torch.tensor(pi_w),
        pi_l=torch.tensor(pi_l),
        ref_w=torch.tensor(ref_w if ref_w is not None else pi_w),
        ref_l=torch.tensor(ref_l if ref_l is not None else pi_l),
        len_w=torch.full((n,), len_w),
        len_l=torch.full((n,), len_l),
    )


def pair_batch(seed: int = 0, n: int = 4, t: int = 10) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    mask = torch.zeros(n, t, dtype=torch.long)
    mask[:, t // 2 :] = 1
    return {
        "chosen_ids": torch.randint(0, VOCAB, (n, t)),
        "chosen_mask": mask,
        "rejected_ids": torch.randint(0, VOCAB, (n, t)),
        "rejected_mask": mask.clone(),
    }


# ---------------------------------------------------------------------------
# The two assertions that catch sign and ordering errors
# ---------------------------------------------------------------------------


def test_loss_is_log_two_when_policy_equals_reference() -> None:
    lp = logprobs([-5.0, -3.0], [-7.0, -9.0])
    loss, _ = dpo_loss(lp.pi_w, lp.pi_l, lp.ref_w, lp.ref_l, beta=0.1)
    assert loss.item() == pytest.approx(LOG_TWO, abs=1e-6)
    assert LOG_TWO == pytest.approx(math.log(2.0), abs=0.0)  # noqa: SIM300


def test_loss_is_log_two_for_an_identical_model() -> None:
    """The same property through the real forward pass, not hand-built numbers."""
    model = tiny_gpt().eval()
    batch = pair_batch()
    with torch.no_grad():
        lp = logprobs_from_batch(model, batch, ref_model=model)
        loss, _ = preference_loss(lp, DPOConfig(variant="dpo"))
    assert loss.item() == pytest.approx(LOG_TWO, abs=1e-5)


def test_partition_function_cancels() -> None:
    """Add a per-prompt constant to both reference log-probs; nothing moves."""
    torch.manual_seed(0)
    lp = LogProbs(
        pi_w=torch.randn(8),
        pi_l=torch.randn(8),
        ref_w=torch.randn(8),
        ref_l=torch.randn(8),
    )
    base, _ = dpo_loss(lp.pi_w, lp.pi_l, lp.ref_w, lp.ref_l)
    c = torch.randn(8) * 5.0  # a different constant per prompt
    shifted, _ = dpo_loss(lp.pi_w, lp.pi_l, lp.ref_w + c, lp.ref_l + c)
    torch.testing.assert_close(base, shifted)


def test_identical_completions_give_a_zero_log_ratio() -> None:
    """The mask really is excluding the prompt."""
    model = tiny_gpt().eval()
    batch = pair_batch()
    batch["rejected_ids"] = batch["chosen_ids"].clone()
    with torch.no_grad():
        lp = logprobs_from_batch(model, batch, ref_model=model)
    torch.testing.assert_close(lp.pi_w, lp.pi_l)
    torch.testing.assert_close(lp.pi_w - lp.ref_w, torch.zeros_like(lp.pi_w))


# ---------------------------------------------------------------------------
# Direction
# ---------------------------------------------------------------------------


def test_gradient_raises_chosen_and_lowers_rejected() -> None:
    pi_w = torch.tensor([-5.0], requires_grad=True)
    pi_l = torch.tensor([-5.0], requires_grad=True)
    ref = torch.tensor([-5.0])
    loss, _ = dpo_loss(pi_w, pi_l, ref, ref.clone(), beta=0.1)
    loss.backward()
    assert pi_w.grad is not None and pi_l.grad is not None
    assert pi_w.grad.item() < 0  # descending the loss raises the chosen
    assert pi_l.grad.item() > 0  # and lowers the rejected


def test_loss_is_minimized_by_the_expected_policy_direction() -> None:
    """Moving the policy the way the gradient points must reduce the loss."""
    ref_w, ref_l = torch.tensor([-5.0]), torch.tensor([-5.0])
    losses = []
    for step in (0.0, 0.5, 1.0, 2.0):
        loss, _ = dpo_loss(
            torch.tensor([-5.0 + step]), torch.tensor([-5.0 - step]), ref_w, ref_l
        )
        losses.append(loss.item())
    assert losses == sorted(losses, reverse=True)
    assert losses[0] == pytest.approx(LOG_TWO, abs=1e-6)


def test_a_short_run_separates_the_pairs() -> None:
    """End to end on a real model: the implicit margin must rise off zero."""
    policy = tiny_gpt(seed=1).train()
    reference = tiny_gpt(seed=1).eval()
    for p in reference.parameters():
        p.requires_grad_(False)
    batch = pair_batch(seed=5, n=4, t=10)
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-3)

    first_margin = None
    for _ in range(15):
        lp = logprobs_from_batch(policy, batch, ref_model=reference)
        loss, stats = preference_loss(lp, DPOConfig(variant="dpo", beta=0.1))
        if first_margin is None:
            first_margin = float(stats["margin"].mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    assert first_margin == pytest.approx(0.0, abs=1e-5)
    assert float(stats["margin"].mean()) > 0.0
    assert float(stats["accuracy"]) == 1.0


# ---------------------------------------------------------------------------
# Length normalization
# ---------------------------------------------------------------------------


def test_simpo_is_length_invariant_and_dpo_is_not() -> None:
    """Double both completions with identical per-token probabilities.

    The summed log-probability doubles; the per-token average does not. That
    one division is the entire length-bias fix, and this is it as an executable
    test.
    """
    short = logprobs([-4.0], [-6.0], len_w=8.0, len_l=8.0)
    doubled = logprobs([-8.0], [-12.0], len_w=16.0, len_l=16.0)

    simpo = DPOConfig(variant="simpo", beta=2.0, simpo_gamma=0.5)
    a, _ = preference_loss(short, simpo)
    b, _ = preference_loss(doubled, simpo)
    torch.testing.assert_close(a, b)

    dpo = DPOConfig(variant="dpo", beta=0.1)
    c, _ = preference_loss(
        LogProbs(short.pi_w, short.pi_l, torch.zeros(1), torch.zeros(1)), dpo
    )
    d, _ = preference_loss(
        LogProbs(doubled.pi_w, doubled.pi_l, torch.zeros(1), torch.zeros(1)), dpo
    )
    assert not torch.allclose(c, d)


def test_length_normalized_variants_demand_lengths() -> None:
    bare = LogProbs(pi_w=torch.tensor([-4.0]), pi_l=torch.tensor([-6.0]))
    with pytest.raises(ValueError, match="length-normalized"):
        preference_loss(bare, DPOConfig(variant="simpo"))


# ---------------------------------------------------------------------------
# The variants differ
# ---------------------------------------------------------------------------


def test_every_variant_produces_a_finite_loss_and_a_margin() -> None:
    torch.manual_seed(0)
    lp = logprobs([-4.0, -5.0], [-6.0, -5.5], [-4.5, -5.2], [-5.8, -5.1])
    for variant in VARIANTS:
        loss, stats = preference_loss(lp, DPOConfig(variant=variant))
        assert torch.isfinite(loss), variant
        assert stats["margin"].shape == (2,), variant
        assert "chosen_logp" in stats


def test_variants_differ_from_dpo_on_the_same_batch() -> None:
    lp = logprobs([-4.0, -5.0], [-6.0, -5.5], [-4.5, -5.2], [-5.8, -5.1])
    base, _ = preference_loss(lp, DPOConfig(variant="dpo"))
    for variant in ("ipo", "kto", "orpo", "simpo", "cpo"):
        other, _ = preference_loss(lp, DPOConfig(variant=variant))
        assert not torch.isclose(base, other), f"{variant} == dpo"


def test_ipo_is_bounded_where_dpo_runs_away() -> None:
    """DPO keeps rewarding more separation; IPO penalizes overshoot."""
    ref_w = ref_l = torch.zeros(1)
    ipo = DPOConfig(variant="ipo", beta=0.1)  # target margin 1 / (2 beta) = 5
    at_target, _ = preference_loss(
        LogProbs(torch.tensor([5.0]), torch.zeros(1), ref_w, ref_l), ipo
    )
    past_target, _ = preference_loss(
        LogProbs(torch.tensor([50.0]), torch.zeros(1), ref_w, ref_l), ipo
    )
    assert at_target.item() == pytest.approx(0.0, abs=1e-6)
    assert past_target.item() > 1.0

    dpo = DPOConfig(variant="dpo", beta=0.1)
    a, _ = preference_loss(
        LogProbs(torch.tensor([5.0]), torch.zeros(1), ref_w, ref_l), dpo
    )
    b, _ = preference_loss(
        LogProbs(torch.tensor([50.0]), torch.zeros(1), ref_w, ref_l), dpo
    )
    assert b < a  # more separation is always better, which is the failure


def test_orpo_and_cpo_carry_a_supervised_term() -> None:
    """Raising the chosen log-probability must help, with no reference at all."""
    for variant, kw in (("orpo", {}), ("cpo", {})):
        low = LogProbs(
            pi_w=torch.tensor([-8.0]),
            pi_l=torch.tensor([-9.0]),
            len_w=torch.tensor([10.0]),
            len_l=torch.tensor([10.0]),
        )
        high = LogProbs(
            pi_w=torch.tensor([-2.0]),
            pi_l=torch.tensor([-9.0]),
            len_w=torch.tensor([10.0]),
            len_l=torch.tensor([10.0]),
        )
        a, _ = preference_loss(low, DPOConfig(variant=variant, **kw))
        b, _ = preference_loss(high, DPOConfig(variant=variant, **kw))
        assert b < a, variant


def test_kto_weights_handle_class_imbalance() -> None:
    lp = logprobs([-4.0, -4.0], [-6.0, -6.0], [-5.0, -5.0], [-5.0, -5.0])
    balanced, _ = preference_loss(lp, DPOConfig(variant="kto"))
    skewed, _ = preference_loss(
        lp, DPOConfig(variant="kto", kto_undesirable_weight=4.0)
    )
    assert not torch.isclose(balanced, skewed)


def test_unknown_variant_is_rejected_at_config_time() -> None:
    with pytest.raises(ValueError, match="variant must be one of"):
        DPOConfig(variant="magic")  # type: ignore[arg-type]


def test_beta_must_be_positive() -> None:
    with pytest.raises(ValueError, match="KL coefficient"):
        DPOConfig(beta=0.0)


# ---------------------------------------------------------------------------
# Plumbing
# ---------------------------------------------------------------------------


def test_seq_logprob_scores_only_the_completion() -> None:
    model = tiny_gpt().eval()
    ids = torch.randint(0, VOCAB, (2, 10))
    full = torch.ones(2, 10, dtype=torch.long)
    half = torch.zeros(2, 10, dtype=torch.long)
    half[:, 5:] = 1
    with torch.no_grad():
        a = seq_logprob(model, ids, full)
        b = seq_logprob(model, ids, half)
    assert (b > a).all()  # fewer negative terms in the sum
    with torch.no_grad():
        avg = seq_logprob(model, ids, half, average=True)
    torch.testing.assert_close(avg, b / completion_lengths(half))


def test_precomputed_reference_matches_a_live_forward_pass() -> None:
    """Verify the cache against the model it claims to come from."""
    model = tiny_gpt().eval()
    batches = [pair_batch(seed=i) for i in range(2)]
    cached = precompute_reference_logprobs(model, batches)
    for row, batch in zip(cached, batches):
        with torch.no_grad():
            live = seq_logprob(model, batch["chosen_ids"], batch["chosen_mask"])
        torch.testing.assert_close(row["ref_w"], live)


def test_precompute_restores_training_mode() -> None:
    model = tiny_gpt().train()
    precompute_reference_logprobs(model, [pair_batch()])
    assert model.training


def test_margin_stats_report_the_run_health_metrics() -> None:
    stats = margin_stats(torch.tensor([-1.0, 0.5, 2.0, 3.0]))
    assert stats["frac_above_zero"] == pytest.approx(0.75)
    assert stats["mean"] == pytest.approx(1.125)
    assert stats["p10"] < stats["p90"]


def test_variant_summary_covers_every_variant() -> None:
    rows = variant_summary()
    assert {row["variant"] for row in rows} == set(VARIANTS)
    reference_free = {r["variant"] for r in rows if not r["reference"]}
    assert reference_free == {"orpo", "simpo", "cpo"}
    assert {r["variant"] for r in rows if r["length_normalized"]} == {"orpo", "simpo"}
