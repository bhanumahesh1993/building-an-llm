"""The reward model's correctness contract, and the PPO components beside it.

Chapter 29. The properties come straight out of the Bradley-Terry algebra, and
each fails loudly for a specific real mistake:

  * the loss is invariant to adding a constant to both scores of a pair, which
    is the identifiability property and which breaks the moment someone adds a
    bias regularizer without thinking
  * scoring ignores padding, checked by comparing a padded and unpadded batch
  * the loss on a pair with equal scores is exactly log 2, which pins the
    parameterization
  * the loss falls under training, and a perfectly separable set reaches high
    held-out accuracy
  * ``evaluate_rm`` populates every field, so the battery cannot silently
    degrade into a single accuracy number
"""

from __future__ import annotations

import math

import pytest
import torch

from llmbook.model import GPT, GPTConfig
from llmbook.posttrain.reward_model import (
    AdaptiveKLController,
    RewardEnsemble,
    RewardModel,
    RMTrainConfig,
    bt_loss,
    clipped_surrogate,
    evaluate_rm,
    expected_calibration_error,
    four_copy_memory,
    gae,
    low_variance_kl,
    pair_accuracy,
    score,
    shaped_rewards,
    spearman,
    train_reward_model,
    whiten,
)

VOCAB = 32


def tiny_backbone(seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    return GPT(
        GPTConfig(
            vocab_size=VOCAB, block_size=32, n_layer=2, n_head=2, n_embd=32,
            dropout=0.0, use_flash=False,
        )
    )


@pytest.fixture()
def rm() -> RewardModel:
    return RewardModel(tiny_backbone()).eval()


# ---------------------------------------------------------------------------
# The loss
# ---------------------------------------------------------------------------


def test_bt_loss_is_translation_invariant() -> None:
    """Rewards are identified only up to an additive constant per prompt."""
    torch.manual_seed(0)
    c = torch.randn(16)
    r = torch.randn(16)
    base = bt_loss(c, r)
    for shift in (-3.7, 0.0, 12.5):
        torch.testing.assert_close(bt_loss(c + shift, r + shift), base)


def test_bt_loss_at_equal_scores_is_log_two() -> None:
    c = torch.zeros(8)
    assert bt_loss(c, c.clone()).item() == pytest.approx(math.log(2), abs=1e-6)
    # And the same at any shared value, which is the invariance restated.
    v = torch.full((8,), 4.7)
    assert bt_loss(v, v.clone()).item() == pytest.approx(math.log(2), abs=1e-6)


def test_bt_loss_falls_as_the_margin_grows() -> None:
    c = torch.tensor([1.0])
    assert bt_loss(c * 5, torch.zeros(1)) < bt_loss(c, torch.zeros(1))


def test_bt_loss_survives_a_large_margin() -> None:
    """``logsigmoid`` rather than ``log(sigmoid(...))``: no underflow."""
    loss = bt_loss(torch.tensor([200.0]), torch.tensor([-200.0]))
    assert torch.isfinite(loss)
    assert loss.item() < 1e-6


def test_margin_raises_the_separation_asked_for() -> None:
    c, r = torch.tensor([1.0]), torch.tensor([0.0])
    assert bt_loss(c, r, margin=torch.tensor([2.0])) > bt_loss(c, r)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def test_score_ignores_trailing_padding(rm: RewardModel) -> None:
    """A reward model scoring padding trains to a plausible-looking loss."""
    torch.manual_seed(1)
    ids = torch.randint(0, VOCAB, (2, 6))
    mask = torch.ones(2, 6, dtype=torch.long)
    with torch.no_grad():
        tight = score(rm, ids, mask)

    padded = torch.cat([ids, torch.randint(0, VOCAB, (2, 5))], dim=1)
    padded_mask = torch.cat([mask, torch.zeros(2, 5, dtype=torch.long)], dim=1)
    with torch.no_grad():
        loose = score(rm, padded, padded_mask)
    torch.testing.assert_close(tight, loose, rtol=1e-4, atol=1e-4)


def test_score_returns_one_number_per_sequence(rm: RewardModel) -> None:
    ids = torch.randint(0, VOCAB, (3, 8))
    mask = torch.ones(3, 8, dtype=torch.long)
    with torch.no_grad():
        assert score(rm, ids, mask).shape == (3,)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def separable_batch(n: int = 8, seed: int = 0) -> dict[str, torch.Tensor]:
    """Chosen sequences carry token 5, rejected carry token 6. Nothing else."""
    torch.manual_seed(seed)
    length = 8
    chosen = torch.full((n, length), 5, dtype=torch.long)
    rejected = torch.full((n, length), 6, dtype=torch.long)
    # Vary the prefix so the model cannot win on position alone.
    prefix = torch.randint(7, VOCAB, (n, 3))
    chosen[:, :3] = prefix
    rejected[:, :3] = prefix
    ones = torch.ones(n, length, dtype=torch.long)
    return {
        "chosen_ids": chosen,
        "chosen_mask": ones,
        "rejected_ids": rejected,
        "rejected_mask": ones.clone(),
    }


def test_bradley_terry_loss_decreases() -> None:
    model = RewardModel(tiny_backbone(seed=2)).train()
    batches = [separable_batch(seed=i) for i in range(4)]
    losses = train_reward_model(
        model, batches, RMTrainConfig(lr=3e-3, epochs=6, warmup_steps=2)
    )
    assert len(losses) == 24
    assert losses[-1] < losses[0]
    assert losses[-1] < math.log(2)


def test_separable_set_reaches_high_held_out_accuracy() -> None:
    """A perfectly separable set must be learned; if it is not, nothing will be."""
    model = RewardModel(tiny_backbone(seed=3)).train()
    train = [separable_batch(seed=i) for i in range(4)]
    train_reward_model(model, train, RMTrainConfig(lr=3e-3, epochs=8, warmup_steps=2))

    model.eval()
    held_out = separable_batch(n=16, seed=99)  # unseen prefixes
    with torch.no_grad():
        c = score(model, held_out["chosen_ids"], held_out["chosen_mask"])
        r = score(model, held_out["rejected_ids"], held_out["rejected_mask"])
    assert pair_accuracy(c, r) > 0.9


# ---------------------------------------------------------------------------
# The battery
# ---------------------------------------------------------------------------


def test_evaluate_rm_populates_every_field() -> None:
    torch.manual_seed(0)
    n = 64
    c = torch.randn(n) + 1.0
    r = torch.randn(n)
    lengths_c = torch.randint(20, 200, (n,))
    lengths_r = torch.randint(20, 200, (n,))
    report = evaluate_rm(
        c,
        r,
        chosen_len=lengths_c,
        rejected_len=lengths_r,
        ensemble_std=torch.rand(n),
        adversarial=[(1.0, 0.0), (2.0, 3.0), (0.5, 0.1)],
        label_ceiling=0.83,
    )
    for name in report.as_dict():
        value = getattr(report, name, None)
        assert value is not None, name
    assert report.n == n
    assert 0.0 <= report.accuracy <= 1.0
    assert report.adversarial_pass == 2
    assert report.ensemble_std_mean > 0.0
    assert report.label_ceiling == 0.83
    assert math.isfinite(report.length_gap)


def test_length_detector_shows_up_as_a_split() -> None:
    """Build the pathology on purpose and check the battery reports it."""
    n = 200
    lengths_c = torch.randint(100, 200, (n,))
    lengths_r = torch.randint(10, 90, (n,))
    lengths_c[n // 2 :], lengths_r[n // 2 :] = (
        lengths_r[n // 2 :].clone(),
        lengths_c[n // 2 :].clone(),
    )
    # A pure length detector: reward is the length and nothing else.
    c = lengths_c.float()
    r = lengths_r.float()
    report = evaluate_rm(c, r, chosen_len=lengths_c, rejected_len=lengths_r)
    assert report.acc_chosen_longer == pytest.approx(1.0)
    assert report.acc_chosen_shorter == pytest.approx(0.0)
    assert report.length_gap > 0.15  # the field most likely to stop you
    assert report.length_rank_corr > 0.95


def test_calibration_error_is_zero_for_a_coin_flip() -> None:
    c = torch.zeros(100)
    assert expected_calibration_error(c, c.clone()) == pytest.approx(0.0, abs=1e-6)


def test_calibration_error_is_large_when_overconfident() -> None:
    """Half the pairs ranked backwards while the model claims certainty."""
    n = 200
    c = torch.cat([torch.full((n // 2,), 8.0), torch.full((n // 2,), -8.0)])
    r = torch.zeros(n)
    assert expected_calibration_error(c, r) > 0.4


def test_spearman_handles_a_constant_side() -> None:
    assert spearman([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]) == 0.0
    assert spearman([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) == pytest.approx(1.0)


def test_ensemble_reports_disagreement() -> None:
    members = [RewardModel(tiny_backbone(seed=s)).eval() for s in (1, 2, 3)]
    ens = RewardEnsemble(members, penalty=0.5)
    ids = torch.randint(0, VOCAB, (4, 8))
    mask = torch.ones(4, 8, dtype=torch.long)
    with torch.no_grad():
        penalized, std = ens(ids, mask)
        raw = ens.scores(ids, mask)
    assert raw.shape == (3, 4)
    assert (std > 0).all()  # different seeds disagree
    torch.testing.assert_close(penalized, raw.mean(0) - 0.5 * std)


# ---------------------------------------------------------------------------
# PPO components
# ---------------------------------------------------------------------------


def test_low_variance_kl_is_never_negative() -> None:
    torch.manual_seed(0)
    logp = torch.randn(4, 16) - 2.0
    ref = torch.randn(4, 16) - 2.0
    kl = low_variance_kl(logp, ref)
    assert (kl >= 0).all()
    # Zero exactly when the two agree.
    torch.testing.assert_close(low_variance_kl(logp, logp), torch.zeros_like(logp))


def test_shaped_rewards_put_the_score_at_the_last_token() -> None:
    logp = torch.zeros(2, 5)
    ref = torch.zeros(2, 5)
    scores = torch.tensor([3.0, -1.0])
    r = shaped_rewards(logp, ref, scores, beta=0.1)
    assert r.shape == (2, 5)
    torch.testing.assert_close(r[:, :-1], torch.zeros(2, 4))
    torch.testing.assert_close(r[:, -1], scores)


def test_gae_telescopes_to_the_return_at_lambda_one() -> None:
    rewards = torch.tensor([[1.0, 2.0, 3.0]])
    values = torch.zeros(1, 3)
    adv = gae(rewards, values, gamma=1.0, lam=1.0)
    torch.testing.assert_close(adv, torch.tensor([[6.0, 5.0, 3.0]]))


def test_gae_at_lambda_zero_is_the_td_residual() -> None:
    rewards = torch.tensor([[1.0, 2.0]])
    values = torch.tensor([[0.5, 0.25]])
    adv = gae(rewards, values, gamma=1.0, lam=0.0)
    torch.testing.assert_close(adv, torch.tensor([[1.0 + 0.25 - 0.5, 2.0 - 0.25]]))


def test_whiten_produces_zero_mean_unit_std() -> None:
    torch.manual_seed(0)
    x = torch.randn(64) * 17.0 + 3.0
    w = whiten(x)
    assert w.mean().abs() < 1e-5
    assert w.std().item() == pytest.approx(1.0, abs=1e-4)


def test_clip_fraction_is_zero_on_the_first_epoch() -> None:
    """Clipping constrains reuse, not the first update."""
    torch.manual_seed(0)
    logp = torch.randn(2, 8)
    adv = torch.randn(2, 8)
    mask = torch.ones(2, 8)
    _, frac = clipped_surrogate(logp, logp.clone(), adv, mask)
    assert frac == 0.0


def test_clipping_bounds_the_objective() -> None:
    old = torch.zeros(1, 1)
    adv = torch.ones(1, 1)
    mask = torch.ones(1, 1)
    far = torch.full((1, 1), math.log(3.0))  # ratio 3, well past 1 + eps
    loss, frac = clipped_surrogate(far, old, adv, mask, clip_low=0.2)
    assert frac == 1.0
    assert loss.item() == pytest.approx(-1.2)  # clipped at 1 + eps


def test_asymmetric_clip_allows_more_upside() -> None:
    old = torch.zeros(1, 1)
    adv = torch.ones(1, 1)
    far = torch.full((1, 1), math.log(1.5))
    sym, _ = clipped_surrogate(far, old, adv, clip_low=0.2)
    asym, _ = clipped_surrogate(far, old, adv, clip_low=0.2, clip_high=0.6)
    assert asym < sym  # more of the increase survives


def test_adaptive_controller_moves_beta_toward_the_budget() -> None:
    ctl = AdaptiveKLController(beta=0.1, target=6.0, horizon=100.0)
    up = ctl.update(realized_kl=12.0)
    assert up > 0.1  # over budget: tighten
    ctl2 = AdaptiveKLController(beta=0.1, target=6.0, horizon=100.0)
    assert ctl2.update(realized_kl=1.0) < 0.1  # under budget: loosen


def test_four_copy_memory_matches_the_chapters_ledger() -> None:
    """1.5B under mixed-precision AdamW: 24 + 24 + 3 + 3, about 54 GB."""
    ledger = four_copy_memory(1.5e9)
    assert ledger["actor"] == pytest.approx(22.4, abs=0.5)
    assert ledger["reference"] == pytest.approx(2.8, abs=0.2)
    assert ledger["total"] == pytest.approx(50.3, abs=1.0)
    # And the critic is the largest removable item, which is Chapter 31's move.
    assert ledger["critic"] > ledger["reference"] + ledger["reward"]
