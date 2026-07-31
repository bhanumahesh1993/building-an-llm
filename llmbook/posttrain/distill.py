"""Distillation: three signals, and the on-policy loop that fixes the states.

Chapter 39 (Distillation).

A hard label constrains the student's output at one position along one
direction. The teacher's distribution constrains it along ``V - 1`` directions
at once, which is why distillation is more sample-efficient than training on
the same tokens as labels, and why a distilled model can beat a model of the
same size trained from scratch on the same data.

Three tap points, in decreasing density and decreasing assumption:

* **logits** (:func:`kd_loss`) — ``V`` numbers per position, and it needs a
  shared vocabulary. If teacher and student were trained with different
  tokenizers, their output spaces are not comparable and the KL is not defined
  between them, which is perfectly runnable and completely meaningless. Compare
  tokenizer hashes before you start.
* **features** (:func:`feature_loss`) — ``C`` numbers per position, and it
  needs a learned projection between widths and a chosen map between depths.
  Helps most when the two models are architecturally close and hurts when they
  are not.
* **sequences** (:func:`sequence_distill`) — one number per position, needs
  nothing but the teacher's text, which is why it is the one most used and the
  one that throws away the most.

The ``tau^2`` factor in :func:`kd_loss` is not decoration. Differentiating the
KL with respect to a student logit gives ``(p_S - p_T) / tau``, and expanding
the softmax about uniform for large ``tau`` makes the bracket itself order
``1/tau``, so the whole gradient is order ``1/tau^2``. Without the correction,
raising the temperature silently shrinks the distillation gradient and lets any
hard-label term take over. With it, temperature changes *which* differences the
loss emphasizes without changing *how strongly* it pulls.

And the states. Offline distillation trains the student to predict the next
token given a prefix written by the *teacher*; at inference it predicts given a
prefix written by *itself*. Those are two different conditional distributions,
and the second contains states the first never visits — the states the student
reaches by its own small errors, which are exactly the states where correction
would be most valuable. :func:`on_policy_step` changes one subscript in the
objective, from the teacher's samples to the student's, and that is the entire
fix.

Primary source: Hinton, Vinyals, Dean, "Distilling the Knowledge in a Neural
Network", NIPS 2014 Deep Learning Workshop (temperature-scaled soft targets,
the ``tau^2`` argument, the mixed hard-plus-soft objective). Reasoning
distillation into smaller dense models: DeepSeek-AI, DeepSeek-R1,
arXiv:2501.12948. The forward/reverse KL asymmetry: Rafailov et al., DPO,
arXiv:2305.18290.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# ---------------------------------------------------------------------------
# Logit level
# ---------------------------------------------------------------------------


def kd_loss(z_s: Tensor, z_t: Tensor, tau: float, mask: Tensor) -> Tensor:
    """Temperature-scaled KL from teacher to student, masked.

    ``z_s``, ``z_t``: ``(B, T, V)`` logits. ``mask``: ``(B, T)``.

    The ``mask`` is the same assistant-only mask Part II, Chapter 27 built, and
    forgetting it here has the same effect it had there: the student spends
    capacity imitating the teacher's opinion about the user's turn, which
    nobody wants.

    Note ``clamp_min`` on the teacher's probabilities before their log. A zero
    probability in the teacher gives ``0 * log 0``, which is 0 in the limit and
    NaN in floating point, and the NaN arrives on the first step of a run with
    a confident teacher.

    One consequence to know before it alarms you: the teacher's side goes
    through ``softmax`` and then ``log`` while the student's goes through
    ``log_softmax`` directly, so at identical logits the two disagree by about
    one fp32 epsilon per position and ``tau^2`` multiplies that residual. At
    tau=8 the loss at identity is around -2e-6 rather than exactly 0. It is
    arithmetic, not a sign error; ``tests/test_distill.py`` pins the magnitude.
    Computing the teacher side with ``log_softmax`` removes it, at the cost of
    no longer being the expression the chapter prints.
    """
    log_p_s = F.log_softmax(z_s / tau, dim=-1)  # (B, T, V)
    p_t = F.softmax(z_t / tau, dim=-1)  # (B, T, V)
    kl = (p_t * (p_t.clamp_min(1e-9).log() - log_p_s)).sum(-1)
    kl = kl * (tau**2)  # (B, T)
    return (kl * mask).sum() / mask.sum().clamp_min(1.0)


def reverse_kd_loss(z_s: Tensor, z_t: Tensor, tau: float, mask: Tensor) -> Tensor:
    """Mode-seeking direction: ``KL(p_S || p_T)``.

    The state distribution being on-policy is what fixes compounding error; the
    per-token divergence is a separate choice and both directions are used. The
    forward KL in :func:`kd_loss` is mode-covering and pushes the student to
    keep mass everywhere the teacher does; this one lets the student
    concentrate. Forward is the safer default for a student that must not lose
    coverage.
    """
    log_p_s = F.log_softmax(z_s / tau, dim=-1)  # (B, T, V)
    log_p_t = F.log_softmax(z_t / tau, dim=-1)  # (B, T, V)
    kl = (log_p_s.exp() * (log_p_s - log_p_t)).sum(-1) * (tau**2)  # (B, T)
    return (kl * mask).sum() / mask.sum().clamp_min(1.0)


def mixed_loss(
    z_s: Tensor,
    z_t: Tensor,
    targets: Tensor,
    mask: Tensor,
    *,
    tau: float = 2.0,
    alpha: float = 0.9,
) -> Tensor:
    """``alpha`` on the teacher term, ``1 - alpha`` on the hard labels.

    Most of the useful range is above 0.5, and if the teacher is stronger than
    the labels — which happens more often than people admit — ``alpha = 1`` is
    defensible.
    """
    soft = kd_loss(z_s, z_t, tau, mask)
    if alpha >= 1.0:
        return soft
    flat = z_s.reshape(-1, z_s.size(-1)).float()
    hard_per_token = F.cross_entropy(
        flat, targets.reshape(-1), ignore_index=-100, reduction="none"
    ).view_as(mask)
    m = mask.to(hard_per_token.dtype)
    hard = (hard_per_token * m).sum() / m.sum().clamp_min(1.0)
    return alpha * soft + (1.0 - alpha) * hard


# ---------------------------------------------------------------------------
# Feature level
# ---------------------------------------------------------------------------


def uniform_layer_map(n_student: int, n_teacher: int) -> list[tuple[int, int]]:
    """Evenly spaced student-to-teacher layer pairs.

    A convention rather than a result. A student with 12 blocks learning from a
    teacher with 48 has no canonical answer, and if feature distillation is
    hurting, this is the first thing to suspect.
    """
    if n_student < 1 or n_teacher < 1:
        raise ValueError("both models need at least one layer")
    if n_student == 1:
        return [(0, n_teacher - 1)]
    step = (n_teacher - 1) / (n_student - 1)
    return [(i, min(n_teacher - 1, round(i * step))) for i in range(n_student)]


class FeatureProjection(nn.Module):
    """Maps the student's width into the teacher's so the MSE is defined.

    Owned by the trainer rather than by either model, because it is discarded
    after training: it is an extra set of parameters whose only job is to make
    a loss well defined, and shipping it inside the student would suggest
    otherwise.
    """

    def __init__(self, d_student: int, d_teacher: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_student, d_teacher, bias=False)

    def forward(self, h: Tensor) -> Tensor:
        return self.proj(h)  # (B, T, C_teacher)


def feature_loss(
    h_s: Tensor,
    h_t: Tensor,
    mask: Tensor,
    projection: nn.Module | None = None,
    *,
    normalize: bool = True,
) -> Tensor:
    """Masked mean squared error between paired hidden states.

    ``h_s``: ``(B, T, C_s)``. ``h_t``: ``(B, T, C_t)``. ``mask``: ``(B, T)``.

    ``normalize`` divides each state by its RMS before comparing, because the
    two models' residual streams have no reason to share a scale and an
    unnormalized MSE mostly measures that difference. Turn it off only if you
    have checked the scales agree.

    Diagnostic from the chapter: if feature distillation is hurting, freeze the
    projection at its initialization and rerun. If the loss barely changes, the
    projection was doing all the work and the student was learning nothing.
    """
    s = projection(h_s) if projection is not None else h_s  # (B, T, C_t)
    if s.shape[-1] != h_t.shape[-1]:
        raise ValueError(
            f"width mismatch {s.shape[-1]} vs {h_t.shape[-1]}; pass a "
            "FeatureProjection so the loss is defined between the two spaces"
        )
    if normalize:
        s = s / s.pow(2).mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
        h_t = h_t / h_t.pow(2).mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
    per_token = (s - h_t).pow(2).mean(-1)  # (B, T)
    m = mask.to(per_token.dtype)
    return (per_token * m).sum() / m.sum().clamp_min(1.0)


# ---------------------------------------------------------------------------
# Sequence level
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TeacherRow:
    """One teacher-generated example, with the provenance the release needs.

    ``teacher`` and ``licence`` are not bookkeeping. Sequence-level
    distillation needs only the teacher's text, so any model with an API is a
    candidate teacher — and many licences restrict exactly this. The terms
    under which you may release the result are decided by that party's licence,
    not by yours, and a dataset assembled from three teachers under three
    licences has an effective licence that is the intersection, which you cannot
    compute if you did not record it. Record it at generation time; it cannot
    be reconstructed later.
    """

    prompt: str
    completion: str
    teacher: str
    teacher_version: str = ""
    licence: str = ""
    generated: str = ""


def sequence_distill(
    rows: Iterable[TeacherRow],
    tok: Any,
    ctx: int,
    out: str,
    **kwargs: Any,
) -> dict[str, Any]:
    """Train on the teacher's text with ordinary cross-entropy.

    Deliberately a thin wrapper over Chapter 27's supervised path rather than a
    second implementation, so the crudest signal shares a code path with
    ordinary fine-tuning and the difference between them stays visible: the
    only thing that makes this "distillation" is where the assistant turns came
    from.
    """
    from llmbook.posttrain.sft import build_sft_shards

    convs = [
        [
            {"role": "user", "content": r.prompt},
            {"role": "assistant", "content": r.completion},
        ]
        for r in rows
    ]
    stats = build_sft_shards(convs, tok, ctx, out, **kwargs)
    stats["teachers"] = sorted({r.teacher for r in rows})
    stats["licences"] = sorted({r.licence for r in rows if r.licence})
    return stats


# ---------------------------------------------------------------------------
# On-policy
# ---------------------------------------------------------------------------


def completion_mask(y: Tensor, prompt_len: int) -> Tensor:
    """``(B, T)`` 1 on generated tokens, 0 on the prompt the student did not write.

    Print the fraction of positions receiving loss. It should equal the
    completion fraction of your batch; if it equals 1.0, the mask is not being
    applied.
    """
    b, t = y.shape
    idx = torch.arange(t, device=y.device).unsqueeze(0).expand(b, t)
    return (idx >= prompt_len).to(torch.float32)


def on_policy_step(
    student: nn.Module,
    teacher: nn.Module,
    prompts: Tensor,
    tau: float,
    max_new: int,
) -> Tensor:
    """One on-policy distillation step: sample, score, diverge.

    Three details in six lines. The teacher runs under ``no_grad`` and is never
    updated. The generation also runs under ``no_grad``, because the sampled
    tokens are data, not a differentiable path; gradients flow only through the
    second, scoring forward pass of the student. And the mask covers the
    completion only, so the loss ignores the prompt, which the student did not
    write.

    On cost: when the teacher *generates* T tokens it performs T sequential
    decode steps, each memory-bandwidth-bound and each reading the entire
    model. When it *scores* T existing tokens it performs one prefill —
    compute-bound, one weight read amortized over every position, producing the
    full distribution at every position as a side effect. Per token supervised,
    teacher scoring is cheaper than teacher generation by roughly the same
    factor that prefill is cheaper than decode.
    """
    with torch.no_grad():
        y = student.generate(prompts, max_new_tokens=max_new)
        z_t = teacher(y).logits  # (B, T, V) prefill
    mask = completion_mask(y, prompts.shape[1])  # (B, T)
    z_s = student(y).logits  # (B, T, V)
    return kd_loss(z_s[:, :-1], z_t[:, :-1], tau, mask[:, 1:])


@dataclass
class DistillConfig:
    """Three knobs matter and all three are here.

    ``sampling_temperature`` controls how far into its own error states the
    student is pushed and must not be confused with ``tau``, the distillation
    temperature. ``max_new`` bounds the step cost. And ``select_teacher`` is
    what turns the single-teacher loop into the multi-teacher one, which is the
    transferable idea behind consolidating specialists into one model:
    specialize, then consolidate, with distillation as the consolidation step.
    """

    tau: float = 2.0
    alpha: float = 1.0
    sampling_temperature: float = 1.0
    max_new: int = 64
    reverse_kl: bool = False


class OnPolicyDistiller:
    """The student samples, a frozen teacher grades, the loss lands on-policy.

    Against reinforcement learning this is a bargain and the comparison shows
    what it actually is. GRPO also trains on the model's own samples and pays
    with a sparse signal: one scalar for an entire trajectory, from which
    per-token credit must be inferred. Here a teacher stands over each position
    handing out a full distribution, so credit assignment — the hard part of RL
    — is free. What you give up is the ceiling: the student can approach the
    teacher and cannot exceed it, whereas RL against a verifiable reward can in
    principle exceed everything it started from.
    """

    def __init__(
        self,
        student: nn.Module,
        teacher: nn.Module | Sequence[nn.Module],
        config: DistillConfig | None = None,
        *,
        select_teacher: Callable[[dict[str, Any]], int] | None = None,
    ) -> None:
        self.student = student
        self.teachers = [teacher] if isinstance(teacher, nn.Module) else list(teacher)
        for t in self.teachers:
            t.eval()
            for p in t.parameters():
                p.requires_grad_(False)
        self.config = config or DistillConfig()
        self.select_teacher = select_teacher or (lambda _batch: 0)

    def loss(self, batch: dict[str, Any]) -> Tensor:
        """Loss for one already-sampled batch of student completions.

        ``batch`` holds ``ids`` ``(B, T)`` and ``mask`` ``(B, T)``. Sampling is
        the caller's job so the generation path can be the serving engine
        rather than a naive loop — in any training loop with a sampling step,
        the sampling dominates.
        """
        cfg = self.config
        teacher = self.teachers[self.select_teacher(batch)]
        ids, mask = batch["ids"], batch["mask"]
        with torch.no_grad():
            out_t = teacher(ids)
            z_t = getattr(out_t, "logits", out_t)  # (B, T, V)
        out_s = self.student(ids)
        z_s = getattr(out_s, "logits", out_s)  # (B, T, V)
        fn = reverse_kd_loss if cfg.reverse_kl else kd_loss
        return fn(z_s[:, :-1], z_t[:, :-1], cfg.tau, mask[:, 1:])

    def step(self, batch: dict[str, Any], optimizer: torch.optim.Optimizer) -> float:
        loss = self.loss(batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        return float(loss.detach())


def teacher_student_kl(
    student: nn.Module,
    teacher: nn.Module,
    ids: Tensor,
    mask: Tensor,
    *,
    tau: float = 1.0,
) -> float:
    """Measured KL from teacher to student, for the metric a caller plots.

    Log the per-token KL as a *distribution*, not a mean: a rising tail with a
    flat mean is a student diverging on rare states, and the mean will not say
    so.
    """
    with torch.no_grad():
        out_t, out_s = teacher(ids), student(ids)
        z_t = getattr(out_t, "logits", out_t)  # (B, T, V)
        z_s = getattr(out_s, "logits", out_s)  # (B, T, V)
        return float(kd_loss(z_s[:, :-1], z_t[:, :-1], tau, mask[:, 1:]))
