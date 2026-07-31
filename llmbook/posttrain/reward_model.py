"""Bradley-Terry reward models, honest evaluation, and the PPO components.

Chapter 29 (Reward Models and RLHF).

The loss is four lines and the evaluation around it is most of the module,
which is the correct ratio. A reward model is a proxy fitted on a finite sample
and you are about to point a powerful optimizer at it, so the question is never
"is the accuracy good" but "where is this fit valid, and how would I know when
the policy has left".

Three properties fall straight out of the Bradley-Terry algebra and each one is
an executable test in ``tests/test_reward_model.py``:

* the reward is identified only up to an additive constant per prompt, so
  :func:`bt_loss` is invariant to adding a constant to both scores of a pair,
  absolute values are meaningless, and cross-prompt comparisons are invalid;
* the scale is set by the label noise, not by any property of quality, so the
  ``beta`` that governs a KL penalty later does not transfer between reward
  models;
* the loss at equal scores is exactly ``log 2``, which pins the
  parameterization.

The evaluation battery exists because held-out accuracy is measured on samples
from the SFT policy, which is the distribution the policy is about to leave.
:class:`RMReport` is a report rather than a number for that reason; the field
most likely to stop you is the gap between ``acc_chosen_longer`` and
``acc_chosen_shorter``, and above about fifteen points no amount of ``beta``
tuning fixes a reward model that is measuring length.

Primary sources: Bradley and Terry, Biometrika 39(3/4), 1952; Ouyang et al.,
InstructGPT, arXiv:2203.02155 (the four-copy PPO structure and per-token KL
reward shaping); Schulman et al., "Proximal Policy Optimization Algorithms",
2017 (the clipped surrogate); Schulman et al., "High-Dimensional Continuous
Control Using Generalized Advantage Estimation", ICLR 2016; Shao et al.,
DeepSeekMath, arXiv:2402.03300 (the low-variance KL estimator).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

# ---------------------------------------------------------------------------
# The loss
# ---------------------------------------------------------------------------


def bt_loss(
    chosen: Tensor, rejected: Tensor, *, margin: Tensor | None = None
) -> Tensor:
    """Bradley-Terry negative log-likelihood.

    chosen, rejected: (B,) scalar rewards for the two completions
    of each pair. Invariant to adding any constant to both.

    ``F.logsigmoid`` rather than ``torch.log(torch.sigmoid(...))`` for the
    reason Part I, Chapter 2 gave: the fused form goes through the log-sum-exp
    trick and does not underflow when the margin is large, which it will be by
    the end of the first epoch.

    ``margin`` is the optional per-pair confidence gap some datasets carry; it
    raises the separation the loss asks for on pairs the annotator was sure
    about, and defaults to zero, which is plain Bradley-Terry.
    """
    diff = chosen - rejected  # (B,)
    if margin is not None:
        diff = diff - margin  # (B,)
    return -F.logsigmoid(diff).mean()


def pair_accuracy(chosen: Tensor, rejected: Tensor) -> float:
    """Fraction of pairs the model orders correctly. Ties count as half."""
    diff = (chosen - rejected).detach()
    return float((diff > 0).float().mean() + 0.5 * (diff == 0).float().mean())


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------


class _Backbone(nn.Module):
    """Adapts ``GPT`` to the ``(ids, attention_mask) -> (B, T, C)`` interface.

    A thin wrapper rather than a change to ``GPT``: the reward model is the
    only caller that wants hidden states and no logits, and the model package
    should not grow a mode for it.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        attn = None
        if attention_mask is not None:
            attn = causal_padding_mask(attention_mask)  # (B, 1, T, T)
        out = self.model(ids, attn_mask=attn, return_hidden=True)
        return out.hidden_states  # (B, T, C)


def causal_padding_mask(mask: Tensor, *, dtype: torch.dtype = torch.float32) -> Tensor:
    """Additive attention mask combining causality with a key padding mask.

    ``mask``: ``(B, T)`` with 1 on real tokens. Returns ``(B, 1, T, T)``.

    The diagonal is always allowed, so a padding row is never entirely masked
    and the softmax cannot produce NaN — the failure mode of hand-rolled masks
    that forget a token can always attend to itself.

    Under right padding this mask is redundant for the reward score: causality
    already means the last real token cannot see anything after it. It is built
    anyway because the same module is used with left padding during batched
    generation, where it is not redundant.
    """
    b, t = mask.shape
    keep = mask.bool()
    causal = torch.ones(t, t, dtype=torch.bool, device=mask.device).tril()
    allowed = causal.unsqueeze(0) & keep[:, None, :]  # (B, T, T)
    allowed = allowed | torch.eye(t, dtype=torch.bool, device=mask.device)
    out = torch.zeros(b, 1, t, t, dtype=dtype, device=mask.device)
    return out.masked_fill(~allowed.unsqueeze(1), torch.finfo(dtype).min)


class RewardModel(nn.Module):
    """SFT checkpoint with the LM head replaced by a scalar head.

    Deliberately boring. Initialize from the policy whose outputs the
    preference data describes, delete the language-modeling head, attach a
    single linear layer from the model width to one output, and read it at the
    final non-padding token: that token has attended over the whole sequence,
    so its hidden state is the natural place to hang a sequence-level score.
    """

    def __init__(self, model: nn.Module, n_embd: int | None = None) -> None:
        super().__init__()
        self.backbone = _Backbone(model)
        width = n_embd if n_embd is not None else int(model.config.n_embd)
        self.value_head = nn.Linear(width, 1, bias=False)
        # Small init: the head is random while the trunk is not, so the first
        # steps otherwise push large meaningless gradients through a
        # pretrained body. Warm up and use a learning rate below the SFT peak.
        nn.init.normal_(self.value_head.weight, std=1.0 / math.sqrt(width + 1))

    def forward(self, ids: Tensor, mask: Tensor) -> Tensor:
        return score(self, ids, mask)


def score(model: nn.Module, ids: Tensor, mask: Tensor) -> Tensor:
    """Scalar reward per sequence, read at the last real token.

    ids, mask: (B, T). Returns (B,).

    Getting ``last`` wrong is a silent failure that produces a reward model
    scoring padding, which trains to a plausible-looking loss because padding
    positions still carry sequence information through attention. The test
    asserts that a sequence scored with and without trailing padding gives an
    identical value.
    """
    h = model.backbone(ids, attention_mask=mask)  # (B, T, C)
    last = mask.sum(dim=1) - 1  # (B,) index
    pooled = h[torch.arange(h.size(0), device=h.device), last]  # (B, C)
    return model.value_head(pooled).squeeze(-1)  # (B,)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


@dataclass
class RMTrainConfig:
    """Three settings, all pointing the same way: do less.

    One epoch, because reward models overfit their preference sets quickly and
    visibly. A learning rate below the SFT peak with warmup, because the scalar
    head is randomly initialized and the trunk is not. And both completions of
    a pair in the same batch, because the loss is defined on differences and a
    batch that splits a pair across micro-batches computes a difference across
    a stale forward pass.
    """

    lr: float = 1e-5
    epochs: int = 1
    warmup_steps: int = 10
    weight_decay: float = 0.0
    grad_clip: float = 1.0


def train_reward_model(
    model: nn.Module,
    batches: Sequence[dict[str, Tensor]],
    config: RMTrainConfig | None = None,
) -> list[float]:
    """Fit a reward model by maximum likelihood over pairs.

    Each batch holds ``chosen_ids``, ``chosen_mask``, ``rejected_ids``,
    ``rejected_mask`` and optionally ``margin``: both completions of every pair
    together, which is the point.

    Returns the per-step losses so a caller can assert they fall.
    """
    cfg = config or RMTrainConfig()
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    losses: list[float] = []
    step = 0
    for _ in range(cfg.epochs):
        for batch in batches:
            step += 1
            if cfg.warmup_steps:
                scale = min(1.0, step / cfg.warmup_steps)
                for group in opt.param_groups:
                    group["lr"] = cfg.lr * scale
            c = score(model, batch["chosen_ids"], batch["chosen_mask"])  # (B,)
            r = score(model, batch["rejected_ids"], batch["rejected_mask"])  # (B,)
            loss = bt_loss(c, r, margin=batch.get("margin"))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            losses.append(float(loss.detach()))
    return losses


# ---------------------------------------------------------------------------
# Evaluation battery
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RMReport:
    """What you read before starting an RL run."""

    accuracy: float  # held-out pairwise
    acc_chosen_longer: float  # length-controlled halves
    acc_chosen_shorter: float
    length_rank_corr: float  # reward vs token count
    calibration_ece: float  # expected calibration error
    ensemble_std_mean: float  # OOD proxy, if k > 1
    adversarial_pass: int  # hand-built cases ordered right
    n: int = 0
    label_ceiling: float = float("nan")

    @property
    def length_gap(self) -> float:
        """The field most likely to stop you. Above ~0.15, fix the data."""
        return self.acc_chosen_longer - self.acc_chosen_shorter

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["length_gap"] = self.length_gap
        return out


def spearman(x: Sequence[float] | Tensor, y: Sequence[float] | Tensor) -> float:
    """Rank correlation, ties averaged. Zero when either side is constant."""
    a = np.asarray(torch.as_tensor(x).detach().cpu(), dtype=np.float64).ravel()
    b = np.asarray(torch.as_tensor(y).detach().cpu(), dtype=np.float64).ravel()
    if a.size < 2:
        return 0.0
    ra, rb = _rank(a), _rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def _rank(a: np.ndarray) -> np.ndarray:
    order = a.argsort()
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(a.size, dtype=np.float64)
    # Average ties, so a constant vector does not get a spurious ordering.
    for value in np.unique(a):
        sel = a == value
        if sel.sum() > 1:
            ranks[sel] = ranks[sel].mean()
    return ranks


def expected_calibration_error(
    chosen: Tensor, rejected: Tensor, *, n_bins: int = 10
) -> float:
    """ECE of ``sigmoid(delta r)`` read as a win probability.

    Bradley-Terry claims that number *is* a probability, and calibration
    matters more here than in ordinary classification because the KL penalty
    trades reward units against nats: a miscalibrated scale silently rescales
    beta.

    Each pair is symmetrised — it contributes ``(p, 1)`` and ``(1 - p, 0)`` —
    so a model that always predicts 0.5 has zero calibration error rather than
    an error that depends on which side of the pair was called "chosen".
    """
    p = torch.sigmoid(chosen - rejected).detach().flatten()
    probs = torch.cat([p, 1.0 - p])
    labels = torch.cat([torch.ones_like(p), torch.zeros_like(p)])
    edges = torch.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = probs.numel()
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        sel = (probs > lo) & (probs <= hi) if i > 0 else (probs >= lo) & (probs <= hi)
        if not bool(sel.any()):
            continue
        conf = float(probs[sel].mean())
        acc = float(labels[sel].mean())
        ece += (int(sel.sum()) / n) * abs(conf - acc)
    return ece


def evaluate_rm(
    chosen: Tensor,
    rejected: Tensor,
    *,
    chosen_len: Sequence[int] | Tensor,
    rejected_len: Sequence[int] | Tensor,
    ensemble_std: Tensor | None = None,
    adversarial: Sequence[tuple[float, float]] = (),
    label_ceiling: float = float("nan"),
    n_bins: int = 10,
) -> RMReport:
    """Run the battery and return a report rather than a number.

    ``adversarial`` is a list of ``(should_score_higher, should_score_lower)``
    from a small hand-built set: confident wrong answers, empty responses
    padded with whitespace, responses that repeat the question back, three
    plausible answers concatenated. Building it takes an afternoon and it
    catches things no aggregate metric will.
    """
    c = chosen.detach().flatten()
    r = rejected.detach().flatten()
    cl = torch.as_tensor(chosen_len, dtype=torch.float32).flatten()
    rl = torch.as_tensor(rejected_len, dtype=torch.float32).flatten()
    correct = (c > r).float()

    longer = cl > rl
    shorter = cl < rl
    acc_long = float(correct[longer].mean()) if bool(longer.any()) else float("nan")
    acc_short = float(correct[shorter].mean()) if bool(shorter.any()) else float("nan")

    rewards = torch.cat([c, r])
    lengths = torch.cat([cl, rl])
    adv_pass = sum(1 for hi, lo in adversarial if hi > lo)
    return RMReport(
        accuracy=pair_accuracy(c, r),
        acc_chosen_longer=acc_long,
        acc_chosen_shorter=acc_short,
        length_rank_corr=spearman(rewards, lengths),
        calibration_ece=expected_calibration_error(c, r, n_bins=n_bins),
        ensemble_std_mean=(
            float(ensemble_std.mean()) if ensemble_std is not None else 0.0
        ),
        adversarial_pass=adv_pass,
        n=int(c.numel()),
        label_ceiling=label_ceiling,
    )


class RewardEnsemble(nn.Module):
    """k reward models; their disagreement is the only cheap OOD signal.

    Use it two ways. Track mean ensemble variance on the policy's samples
    across the RL run, where a rising trend is the earliest available warning
    of over-optimisation. And subtract a multiple of the standard deviation
    from the reward, so the policy is penalized for finding regions where the
    reward models do not agree.
    """

    def __init__(self, models: Iterable[nn.Module], *, penalty: float = 0.0) -> None:
        super().__init__()
        self.members = nn.ModuleList(list(models))
        self.penalty = penalty

    def scores(self, ids: Tensor, mask: Tensor) -> Tensor:
        return torch.stack([score(m, ids, mask) for m in self.members])  # (k, B)

    def forward(self, ids: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        s = self.scores(ids, mask)  # (k, B)
        mean = s.mean(dim=0)  # (B,)
        std = s.std(dim=0, unbiased=False) if s.size(0) > 1 else torch.zeros_like(mean)
        return mean - self.penalty * std, std


# ---------------------------------------------------------------------------
# PPO components
# ---------------------------------------------------------------------------


def low_variance_kl(logp: Tensor, ref_logp: Tensor) -> Tensor:
    """The ``rho - log rho - 1`` estimator, with ``rho = pi_ref / pi_theta``.

    The obvious estimator, ``log(pi_theta / pi_ref)`` averaged over sampled
    tokens, is unbiased but high-variance and can be negative for a single
    sample, which is confusing on a dashboard and is a real problem when it is
    subtracted from a reward. This one is unbiased, never negative for a single
    sample, and much better behaved. Chapter 31's GRPO uses the same estimator.

    Args:
        logp, ref_logp: ``(B, T)`` log-probabilities of the *sampled* tokens
            under the policy and the reference.

    Returns:
        ``(B, T)`` non-negative per-token KL estimate.
    """
    log_rho = ref_logp - logp  # (B, T)
    # exp of a large positive log-ratio overflows when the policy has almost
    # abandoned a token the reference liked; clamping keeps the estimator finite
    # and the bias it introduces is confined to tokens already far out of trust.
    log_rho = log_rho.clamp(max=20.0)  # (B, T)
    return log_rho.exp() - log_rho - 1.0  # (B, T)


def shaped_rewards(
    logp: Tensor, ref_logp: Tensor, scores: Tensor, beta: float
) -> Tensor:
    """Per-token KL shaping with the RM score at the last token.

    logp, ref_logp: (B, T) logprobs of the sampled tokens.
    scores: (B,) reward-model output for each completion.

    Shaping into the reward means the KL flows through the advantage estimator
    and gets credit-assigned per token, so a token that moved the policy far
    from the reference is penalized at the position where it happened. The
    alternative, subtracting a KL term from the loss, treats the whole sequence
    as one unit.
    """
    r = -beta * (logp - ref_logp)  # (B, T) per-token KL
    r[:, -1] = r[:, -1] + scores  # terminal reward
    return r  # (B, T)


def gae(
    rewards: Tensor, values: Tensor, gamma: float = 1.0, lam: float = 0.95
) -> Tensor:
    """Generalized advantage estimation over a padded batch.

    rewards, values: (B, T). Returns advantages (B, T).

    ``gamma = 1`` is standard for language models, and the reason is semantic
    rather than empirical: discounting expresses a preference for reward
    sooner, which is meaningful when steps are seconds and meaningless when
    steps are tokens. ``lam`` is the bias-variance dial: at 1 the sum
    telescopes into the Monte Carlo return minus ``V(s_t)``, at 0 it is the
    single TD residual.
    """
    adv = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[:, 0])
    for t in reversed(range(rewards.size(1))):
        nxt = values[:, t + 1] if t + 1 < values.size(1) else 0.0
        delta = rewards[:, t] + gamma * nxt - values[:, t]
        running = delta + gamma * lam * running
        adv[:, t] = running
    return adv  # (B, T)


def whiten(x: Tensor, mask: Tensor | None = None, *, eps: float = 1e-8) -> Tensor:
    """Subtract the mean and divide by the standard deviation.

    Not optional. The reward model's scale is arbitrary, so without whitening
    the effective learning rate depends on it, and a reward model retrained on
    the same data with a different seed changes your step size.
    """
    if mask is None:
        mean, std = x.mean(), x.std()
    else:
        m = mask.to(x.dtype)
        n = m.sum().clamp_min(1.0)
        mean = (x * m).sum() / n
        var = ((x - mean).pow(2) * m).sum() / n
        std = var.sqrt()
    return (x - mean) / (std + eps)


def clipped_surrogate(
    logp: Tensor,
    old_logp: Tensor,
    advantages: Tensor,
    mask: Tensor | None = None,
    *,
    clip_low: float = 0.2,
    clip_high: float | None = None,
) -> tuple[Tensor, float]:
    """PPO's clipped policy loss, and the clip fraction.

    Returns a loss to *minimize*, so it is the negative of the objective.

    The clip does nothing at all on the first inner epoch, where the policy
    equals the one that generated the samples and every ratio is exactly 1. If
    you run one epoch per batch and wonder why the clip fraction is zero, that
    is why, and it means epsilon is doing nothing and should not be tuned.

    ``clip_high`` defaults to ``clip_low``; DAPO's decoupled asymmetric range
    (Chapter 31) sets it higher so a token at very low probability can still be
    raised meaningfully.
    """
    hi = clip_low if clip_high is None else clip_high
    ratio = (logp - old_logp).exp()  # (B, T)
    unclipped = ratio * advantages  # (B, T)
    clipped = ratio.clamp(1 - clip_low, 1 + hi) * advantages  # (B, T)
    per_token = -torch.min(unclipped, clipped)  # (B, T)
    was_clipped = ((ratio < 1 - clip_low) | (ratio > 1 + hi)).float()
    if mask is None:
        return per_token.mean(), float(was_clipped.mean())
    m = mask.to(per_token.dtype)
    denom = m.sum().clamp_min(1.0)
    return (per_token * m).sum() / denom, float((was_clipped * m).sum() / denom)


class AdaptiveKLController:
    """Move ``beta`` to hold realized KL near a target.

    This converts a hyperparameter you cannot reason about into one you can:
    you set the KL budget you are willing to spend and the controller finds the
    coefficient that spends it. The multiplicative update is InstructGPT's.
    """

    def __init__(
        self,
        beta: float = 0.1,
        target: float = 6.0,
        horizon: float = 10_000.0,
        *,
        clip: float = 0.2,
    ) -> None:
        self.beta = beta
        self.target = target
        self.horizon = horizon
        self.clip = clip

    def update(self, realized_kl: float, n_steps: int = 1) -> float:
        error = realized_kl / self.target - 1.0
        error = max(-self.clip, min(self.clip, error))
        self.beta *= 1.0 + error * n_steps / self.horizon
        return self.beta


def four_copy_memory(
    n_params: float,
    *,
    trained_bytes: int = 16,
    frozen_bytes: int = 2,
    critic_params: float | None = None,
) -> dict[str, float]:
    """Bytes held by actor, critic, reference and reward model, in GB.

    The number every remaining chapter of Part II argues against: about 54 GB
    for a 1.5B model against 24 GB for the supervised fine-tune it follows,
    before a single activation and before the KV cache generation needs.
    """
    critic = n_params if critic_params is None else critic_params
    gb = 1024.0**3
    out = {
        "actor": n_params * trained_bytes / gb,
        "critic": critic * trained_bytes / gb,
        "reference": n_params * frozen_bytes / gb,
        "reward": n_params * frozen_bytes / gb,
    }
    out["total"] = sum(out.values())
    return out
