"""Direct preference optimization and its family, behind one switch.

Chapter 30 (Direct Preference Optimization and Alternatives).

All six methods share one module rather than getting one file each, because
they differ in a handful of well-defined places: whether a reference term
appears, whether the log-probabilities are length-normalized, whether a margin
is subtracted, and whether a supervised term is added. Expressed as a variant
switch over one implementation, the differences are visible as parameters and
the ablation in the chapter's exercises is a config change rather than a
rewrite.

The derivation in one line. Chapter 29's KL-constrained optimum is
``pi*(y|x) = pi_ref(y|x) exp(r(x,y)/beta) / Z(x)``. Solve it for ``r`` instead
of for ``pi*`` and the reward turns out to be a reparameterization of the
policy, ``r = beta log(pi/pi_ref) + beta log Z(x)``. Bradley-Terry depends on
rewards only through their difference within a prompt, both completions of a
pair share a prompt, and ``Z`` depends only on the prompt — so the intractable
partition function cancels exactly. What is left is a supervised loss over the
pairs you already have.

Two behaviours surprise people and neither is a bug:

* the log-probability of the *chosen* responses usually falls during training.
  Probability mass is conserved and nothing in the loss says where the mass
  pushed off the rejected branch should go. Log the mean chosen log-probability
  as a first-class metric, because in the limit a policy that assigns low
  probability to both members of every pair while ranking them correctly has
  minimized the loss and learned something you did not want.
* the loss flattens at a level that is not zero. The gradient weights each
  example by the probability the current implicit reward ranks it backwards, so
  training concentrates on the pairs it has wrong and fades out on the rest.

``beta`` is Chapter 29's KL coefficient with the same units, reward units per
nat. It is not a learning-rate multiplier and does not compose with one. Sweep
it against *measured* KL from the reference, not against training loss.

Primary sources: Rafailov et al., DPO, arXiv:2305.18290; Azar et al., IPO,
AISTATS 2024; Ethayarajh et al., KTO, arXiv:2402.01306; Hong et al., ORPO,
arXiv:2403.07691; Meng et al., SimPO, arXiv:2405.14734; Xu et al., CPO,
ICML 2024.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

Variant = Literal["dpo", "ipo", "kto", "orpo", "simpo", "cpo"]

VARIANTS: tuple[str, ...] = ("dpo", "ipo", "kto", "orpo", "simpo", "cpo")

#: Which variants need the frozen reference model's log-probabilities. SimPO
#: and CPO drop it by different routes: SimPO puts a target margin in its
#: place, CPO an explicit supervised term on the chosen completion. ORPO never
#: had one, because its own supervised term is the anchor.
NEEDS_REFERENCE: frozenset[str] = frozenset({"dpo", "ipo", "kto"})


# ---------------------------------------------------------------------------
# Sequence log-probabilities
# ---------------------------------------------------------------------------


def seq_logprob(
    model: nn.Module,
    ids: Tensor,
    mask: Tensor,
    average: bool = False,
) -> Tensor:
    """Sum (or mean) logprob of the completion tokens only.

    ids: (B, T) token ids. mask: (B, T) 1 on completion tokens.
    Returns (B,).

    The mask is Chapter 27's assistant-only mask, and it matters: the prompt
    tokens must be excluded, or every log-ratio is dominated by a shared prefix
    that carries no preference information.

    The ``average`` flag is the entire difference between DPO's implicit reward
    and SimPO's. That is worth noticing — the length-bias fix is one division.
    """
    out = model(ids[:, :-1])
    logits = getattr(out, "logits", out).float()  # (B, T-1, V)
    tgt = ids[:, 1:]  # (B, T-1)
    lp = torch.log_softmax(logits, dim=-1)
    tok = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # (B, T-1)
    w = mask[:, 1:].to(tok.dtype)
    total = (tok * w).sum(dim=-1)  # (B,)
    return total / w.sum(dim=-1).clamp_min(1.0) if average else total


def completion_lengths(mask: Tensor) -> Tensor:
    """``(B,)`` scored-token counts, aligned with :func:`seq_logprob`."""
    return mask[:, 1:].sum(dim=-1).clamp_min(1.0).to(torch.float32)


@dataclass
class LogProbs:
    """One preference batch's four log-probabilities, plus lengths.

    Summed over completion tokens. Lengths are carried separately rather than
    pre-averaged so that a single batch can feed every variant: SimPO and ORPO
    want the per-token average, DPO and IPO want the sum, and deriving one from
    the other after the fact is how a length normalization gets applied twice.
    """

    pi_w: Tensor  # (B,)
    pi_l: Tensor  # (B,)
    ref_w: Tensor | None = None  # (B,)
    ref_l: Tensor | None = None  # (B,)
    len_w: Tensor | None = None  # (B,)
    len_l: Tensor | None = None  # (B,)

    def _lengths(self) -> tuple[Tensor, Tensor]:
        if self.len_w is None or self.len_l is None:
            raise ValueError(
                "this variant is length-normalized and needs len_w/len_l; "
                "pass completion_lengths(mask) when you build the batch"
            )
        return self.len_w.to(self.pi_w.dtype), self.len_l.to(self.pi_l.dtype)

    @property
    def avg_w(self) -> Tensor:
        lw, _ = self._lengths()
        return self.pi_w / lw  # (B,)

    @property
    def avg_l(self) -> Tensor:
        _, ll = self._lengths()
        return self.pi_l / ll  # (B,)

    def require_reference(self, variant: str) -> tuple[Tensor, Tensor]:
        if self.ref_w is None or self.ref_l is None:
            raise ValueError(f"variant {variant!r} needs reference log-probs")
        return self.ref_w, self.ref_l


@dataclass
class DPOConfig:
    """One config for six methods; the unused fields are the documentation."""

    variant: Variant = "dpo"
    beta: float = 0.1
    label_smoothing: float = 0.0  # conservative DPO
    simpo_gamma: float = 0.5  # target margin, in beta-scaled units
    orpo_lambda: float = 1.0  # weight on the odds-ratio penalty
    cpo_lambda: float = 1.0  # weight on the SFT anchor
    kto_desirable_weight: float = 1.0
    kto_undesirable_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {self.variant!r}")
        if self.beta <= 0:
            raise ValueError("beta must be positive; it is a KL coefficient")


# ---------------------------------------------------------------------------
# The losses
# ---------------------------------------------------------------------------


def dpo_loss(
    pi_w: Tensor,
    pi_l: Tensor,
    ref_w: Tensor,
    ref_l: Tensor,
    beta: float = 0.1,
    *,
    label_smoothing: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """DPO loss and the implicit reward margin, per batch.

    All inputs (B,) completion logprobs. Returns (loss, margin).

    Returning the margin alongside the loss is not decoration. Its distribution
    is the run's health metric: the mean says how far the implicit reward has
    separated the pairs, the fraction above zero is the implicit ranking
    accuracy, and the shape of the tail says whether a few examples dominate.

    ``label_smoothing`` is conservative DPO: it assumes a fraction of the
    labels are flipped, which bounds the objective the way IPO does by a
    different route. At 0 this is plain DPO.
    """
    r_w = beta * (pi_w - ref_w)  # (B,)
    r_l = beta * (pi_l - ref_l)  # (B,)
    logits = r_w - r_l  # (B,)
    if label_smoothing > 0.0:
        eps = label_smoothing
        loss = (
            -F.logsigmoid(logits) * (1 - eps) - F.logsigmoid(-logits) * eps
        ).mean()
    else:
        loss = -F.logsigmoid(logits).mean()
    return loss, (r_w - r_l).detach()


def ipo_loss(
    pi_w: Tensor, pi_l: Tensor, ref_w: Tensor, ref_l: Tensor, beta: float = 0.1
) -> tuple[Tensor, Tensor]:
    """Squared loss against a fixed target margin ``1 / (2 beta)``.

    DPO's logistic loss is minimized by driving the implicit reward difference
    to infinity, and the sigmoid never fully saturates, so with consistently
    labeled pairs — common in curated sets, universal in synthetically labeled
    ones — the regularization ``beta`` was supposed to provide does not bind
    and the optimum runs away. IPO's squared form is bounded: overshooting the
    margin is penalized as much as undershooting it.
    """
    h = (pi_w - ref_w) - (pi_l - ref_l)  # (B,) log-ratio difference
    loss = (h - 1.0 / (2.0 * beta)).pow(2).mean()
    return loss, (beta * h).detach()


def simpo_loss(
    avg_w: Tensor, avg_l: Tensor, beta: float = 2.0, gamma: float = 0.5
) -> tuple[Tensor, Tensor]:
    """Length-normalized, reference-free, with a target margin.

    The per-token average removes the mechanism by which longer chosen
    responses transmit verbosity into the policy, and it aligns the training
    objective with the length-normalized log-probability that generation
    actually uses at inference.

    The cost is stated plainly: nothing holds the policy near the reference any
    more. The implicit KL constraint is gone, so ``beta`` and ``gamma`` are
    doing a job with no principled derivation behind it, and a badly chosen
    pair can degrade the model in ways DPO structurally cannot.
    """
    margin = beta * (avg_w - avg_l)  # (B,)
    loss = -F.logsigmoid(margin - gamma).mean()
    return loss, margin.detach()


def orpo_loss(
    avg_w: Tensor, avg_l: Tensor, lam: float = 1.0
) -> tuple[Tensor, Tensor]:
    """Supervised likelihood on the chosen plus an odds-ratio penalty.

    ORPO deletes a pipeline stage: SFT and preference optimization become one
    loss on one run from the base model. The odds ratio rather than the
    probability ratio is the substantive choice, because it produces a milder
    penalty that does not need a reference model to keep the policy anchored —
    the supervised term already does that.

    Inputs are *average* per-token log-probabilities, which is what makes
    ``log(1 - p)`` well defined: a summed sequence log-probability is so far
    below zero that ``exp`` of it underflows and the odds are numerically 0.
    """
    # log1p(-exp(x)) needs x < 0 strictly. An average log-probability is
    # negative unless the model is perfectly certain, which is exactly when
    # this underflows to log(0); clamp just below zero rather than emitting a
    # NaN that only appears once the model is confident.
    lw = avg_w.clamp(max=-1e-6)
    ll = avg_l.clamp(max=-1e-6)
    log_odds = (lw - ll) - (
        torch.log1p(-torch.exp(lw)) - torch.log1p(-torch.exp(ll))
    )  # (B,)
    or_term = -F.logsigmoid(log_odds)  # (B,)
    nll = -avg_w  # (B,) ordinary SFT on the chosen response
    loss = (nll + lam * or_term).mean()
    return loss, log_odds.detach()


def cpo_loss(
    pi_w: Tensor, pi_l: Tensor, beta: float = 0.1, lam: float = 1.0
) -> tuple[Tensor, Tensor]:
    """DPO under a uniform reference prior, plus an explicit SFT anchor.

    Approximating the reference as uniform drops it from the loss, which is
    where the reference-free saving comes from; the supervised term on the
    chosen completion restores the anchor the reference was providing. Against
    SimPO the difference is where the anchor lives: an explicit likelihood term
    on known-good outputs rather than a hyperparameter margin.
    """
    margin = beta * (pi_w - pi_l)  # (B,)
    pref = -F.logsigmoid(margin)  # (B,)
    nll = -pi_w  # (B,)
    loss = (pref + lam * nll).mean()
    return loss, margin.detach()


def kto_loss(
    pi: Tensor,
    ref: Tensor,
    labels: Tensor,
    kl_ref: Tensor,
    beta: float = 0.1,
    *,
    desirable_weight: float = 1.0,
    undesirable_weight: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Prospect-theoretic loss on *unpaired* binary feedback.

    ``labels``: 1 for a completion marked good, 0 for one marked bad. No pairs,
    no matching, no requirement that two completions share a prompt. This is
    why KTO is on the list despite being the least like the others: production
    systems generate thumbs-up and thumbs-down continuously and nearly free, in
    volumes curated pairwise annotation cannot approach.

    ``kl_ref`` is the reference point the value function measures against,
    estimated as the batch's mean ``pi - ref`` on mismatched prompts and
    clamped at zero, which is the published estimator. The two weights handle
    class imbalance, which you will need, because real feedback is not
    balanced.
    """
    logratio = pi - ref  # (B,)
    desirable = 1.0 - torch.sigmoid(beta * (logratio - kl_ref))  # (B,)
    undesirable = 1.0 - torch.sigmoid(beta * (kl_ref - logratio))  # (B,)
    lab = labels.to(logratio.dtype)
    weight = lab * desirable_weight + (1.0 - lab) * undesirable_weight  # (B,)
    per_example = lab * desirable + (1.0 - lab) * undesirable  # (B,)
    loss = (weight * per_example).mean()
    return loss, (beta * logratio).detach()


def kto_reference_point(
    pi: Tensor, ref: Tensor, *, shift: int = 1
) -> Tensor:
    """Batch estimate of KTO's reference point.

    Rolling the reference log-probabilities by one position pairs each
    completion with a *different* prompt's reference, which is the published
    trick for estimating the KL term without a second forward pass. Clamped at
    zero because a negative reference point inverts the value function's
    asymmetry.
    """
    mismatched = (pi - ref.roll(shift, dims=0)).mean()
    return mismatched.clamp_min(0.0).detach()


# ---------------------------------------------------------------------------
# The switch
# ---------------------------------------------------------------------------


def preference_loss(
    lp: LogProbs, config: DPOConfig | None = None
) -> tuple[Tensor, dict[str, Tensor]]:
    """One entry point for all six methods.

    Returns ``(loss, stats)``. ``stats`` always carries ``margin``, the implicit
    reward margin whose distribution is the run's health metric, and
    ``chosen_logp``, which is the metric that catches the mass-conservation
    failure described in the module docstring.
    """
    cfg = config or DPOConfig()
    variant = cfg.variant

    if variant == "dpo":
        ref_w, ref_l = lp.require_reference(variant)
        loss, margin = dpo_loss(
            lp.pi_w,
            lp.pi_l,
            ref_w,
            ref_l,
            cfg.beta,
            label_smoothing=cfg.label_smoothing,
        )
    elif variant == "ipo":
        ref_w, ref_l = lp.require_reference(variant)
        loss, margin = ipo_loss(lp.pi_w, lp.pi_l, ref_w, ref_l, cfg.beta)
    elif variant == "simpo":
        loss, margin = simpo_loss(lp.avg_w, lp.avg_l, cfg.beta, cfg.simpo_gamma)
    elif variant == "orpo":
        loss, margin = orpo_loss(lp.avg_w, lp.avg_l, cfg.orpo_lambda)
    elif variant == "cpo":
        loss, margin = cpo_loss(lp.pi_w, lp.pi_l, cfg.beta, cfg.cpo_lambda)
    elif variant == "kto":
        ref_w, ref_l = lp.require_reference(variant)
        # A paired batch reduced to KTO's unpaired form: the chosen completion
        # is one desirable example and the rejected one is one undesirable
        # example. KTO does not need the pairing; this is only how a pairwise
        # dataset is fed to it so the six can be ablated on identical data.
        pi = torch.cat([lp.pi_w, lp.pi_l])  # (2B,)
        ref = torch.cat([ref_w, ref_l])  # (2B,)
        labels = torch.cat(
            [torch.ones_like(lp.pi_w), torch.zeros_like(lp.pi_l)]
        )  # (2B,)
        kl_ref = kto_reference_point(pi, ref)
        loss, full_margin = kto_loss(
            pi,
            ref,
            labels,
            kl_ref,
            cfg.beta,
            desirable_weight=cfg.kto_desirable_weight,
            undesirable_weight=cfg.kto_undesirable_weight,
        )
        b = lp.pi_w.numel()
        margin = full_margin[:b] - full_margin[b:]
    else:  # pragma: no cover - guarded by DPOConfig.__post_init__
        raise ValueError(f"unknown variant {variant!r}")

    stats = {
        "margin": margin,
        "chosen_logp": lp.pi_w.detach(),
        "rejected_logp": lp.pi_l.detach(),
        "accuracy": (margin > 0).float().mean().detach(),
    }
    return loss, stats


def margin_stats(margin: Tensor) -> dict[str, float]:
    """Mean, ranking accuracy, and tail shape of the implicit reward margin.

    Print it every hundred steps. Expect a mean that rises and then flattens,
    and a fraction above zero that plateaus below 1.0. A fraction at 1.0 with a
    large mean is saturation: the model has learned to rank the specific pairs
    in the dataset, which is what IPO's bounded target exists for.
    """
    m = margin.detach().float()
    return {
        "mean": float(m.mean()),
        "std": float(m.std(unbiased=False)) if m.numel() > 1 else 0.0,
        "frac_above_zero": float((m > 0).float().mean()),
        "p10": float(m.quantile(0.10)) if m.numel() > 1 else float(m.mean()),
        "p90": float(m.quantile(0.90)) if m.numel() > 1 else float(m.mean()),
    }


LOG_TWO = math.log(2.0)
"""The value :func:`dpo_loss` must return when the policy equals the reference.

Every log-ratio is zero, so the sigmoid argument is zero, and
``-log sigmoid(0) = log 2``. Start every debugging session with this assertion;
if it does not hold, nothing downstream is worth reading.
"""


# ---------------------------------------------------------------------------
# Reference precomputation
# ---------------------------------------------------------------------------


def precompute_reference_logprobs(
    ref_model: nn.Module,
    batches: Iterable[dict[str, Tensor]],
    *,
    average: bool = False,
) -> list[dict[str, Tensor]]:
    """Run the frozen reference once and cache its log-probabilities.

    ``pi_ref`` is frozen and evaluated on a fixed dataset, so its outputs are
    constants: two floats per example. The frozen copy then never needs to be
    resident during training at all, which is what puts a 1.5B DPO run inside
    a single 40 GB card.

    The cost is a dataset pass and the loss of the ability to change reference
    mid-run, which you should not be doing anyway. Hash the reference
    checkpoint into the cache and assert the hash at load: reference
    log-probabilities cached from a different checkpoint silently poison every
    margin in the dataset and produce a run that trains smoothly to a bad
    model.
    """
    out: list[dict[str, Tensor]] = []
    was_training = ref_model.training
    ref_model.eval()
    with torch.no_grad():
        for batch in batches:
            row = dict(batch)
            row["ref_w"] = seq_logprob(
                ref_model, batch["chosen_ids"], batch["chosen_mask"], average
            )
            row["ref_l"] = seq_logprob(
                ref_model, batch["rejected_ids"], batch["rejected_mask"], average
            )
            out.append(row)
    if was_training:
        ref_model.train()
    return out


def logprobs_from_batch(
    model: nn.Module,
    batch: dict[str, Tensor],
    *,
    ref_model: nn.Module | None = None,
) -> LogProbs:
    """Build a :class:`LogProbs` from a batch, using cached reference if present."""
    pi_w = seq_logprob(model, batch["chosen_ids"], batch["chosen_mask"])
    pi_l = seq_logprob(model, batch["rejected_ids"], batch["rejected_mask"])
    ref_w = batch.get("ref_w")
    ref_l = batch.get("ref_l")
    if ref_w is None and ref_model is not None:
        with torch.no_grad():
            ref_w = seq_logprob(ref_model, batch["chosen_ids"], batch["chosen_mask"])
            ref_l = seq_logprob(
                ref_model, batch["rejected_ids"], batch["rejected_mask"]
            )
    return LogProbs(
        pi_w=pi_w,
        pi_l=pi_l,
        ref_w=ref_w,
        ref_l=ref_l,
        len_w=completion_lengths(batch["chosen_mask"]),
        len_l=completion_lengths(batch["rejected_mask"]),
    )


def variant_summary() -> list[dict[str, Any]]:
    """Figure 30-2 as data: what each method requires.

    Useful in a run report, and useful as a reading of the chapter: the columns
    are the only places these six differ.
    """
    return [
        {
            "variant": "dpo",
            "reference": True,
            "feedback": "pairwise",
            "needs_sft": True,
            "length_normalized": False,
            "anchor": "reference KL",
        },
        {
            "variant": "ipo",
            "reference": True,
            "feedback": "pairwise",
            "needs_sft": True,
            "length_normalized": False,
            "anchor": "bounded target margin",
        },
        {
            "variant": "kto",
            "reference": True,
            "feedback": "binary",
            "needs_sft": True,
            "length_normalized": False,
            "anchor": "reference KL",
        },
        {
            "variant": "orpo",
            "reference": False,
            "feedback": "pairwise",
            "needs_sft": False,
            "length_normalized": True,
            "anchor": "supervised term",
        },
        {
            "variant": "simpo",
            "reference": False,
            "feedback": "pairwise",
            "needs_sft": True,
            "length_normalized": True,
            "anchor": "target margin only",
        },
        {
            "variant": "cpo",
            "reference": False,
            "feedback": "pairwise",
            "needs_sft": True,
            "length_normalized": False,
            "anchor": "supervised term",
        },
    ]


def variants_needing(field: str) -> Sequence[str]:
    """Small helper for configs: which variants set a given requirement."""
    return [row["variant"] for row in variant_summary() if row.get(field)]
