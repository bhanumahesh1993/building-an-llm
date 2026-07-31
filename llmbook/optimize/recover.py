"""Recovery fine-tuning, which is part of the pruning method and not an extra.

Chapter 40 (Pruning and Sparsity).

Pruning is a large, structured perturbation applied to weights that were
trained together. The survivors were co-adapted to the ones you deleted, so
the model's calibration, its norms, and its residual-stream statistics are all
slightly wrong, and none of that is repaired by the pruning step. Recovery
repairs it, and it is cheap: a short run over a small fraction of a percent of
the original token budget, because the model is not learning anything new. It
is re-settling.

Three practical points decide how well it goes, and all three are encoded
here rather than left to the caller.

**The teacher is the unpruned model.** This is Chapter 39's logit loss applied
to the obvious pair, and it is strictly better than fine-tuning against hard
labels, because the dense model's full distribution is exactly the target and
you already have the dense model sitting there. Structured pruning plus logit
distillation from the parent is the standard recipe.

**The data matches the pretraining mixture**, not a downstream task.
Recovering on instruction data alone produces a model that recovers its
instruction behaviour and quietly loses knowledge no instruction dataset
probes. ``RecoveryConfig.data_mixture`` is a required field so that decision
is recorded rather than defaulted.

**The masks are re-applied after every optimizer step.** Momentum and weight
decay will happily revive a zeroed weight, and a run that ends at 43%
sparsity instead of 50% has invalidated everything downstream. The
re-application is inside the step, not a callback the caller might forget, and
``measured_sparsity`` is logged every epoch rather than assumed.

Distillation source: Hinton, Vinyals and Dean, "Distilling the Knowledge in a
Neural Network", NIPS 2014 Deep Learning Workshop.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from llmbook.optimize.prune import MaskSet


@dataclass
class RecoveryConfig:
    """What a recovery run needs to be reproducible and reportable.

    Attributes:
        data_mixture: A name for the corpus. Required, because "we recovered
            it" without saying on what is the most common way a pruning
            result becomes uninterpretable.
        token_budget: Tokens the run is allowed. Reported beside both scores.
        lr: Peak learning rate. Recovery wants a small one; this is not a
            training run and a large step undoes the structure you kept.
        temperature: Softmax temperature for the distillation loss. Above 1
            flattens both distributions and surfaces the teacher's ranking of
            the unlikely tokens, which is where most of the signal is.
        alpha: Weight on the distillation term against hard cross-entropy.
            1.0 is pure distillation.
        grad_clip: Gradient-norm clip.
        log_every: Steps between sparsity measurements.
    """

    data_mixture: str
    token_budget: int = 50_000_000
    lr: float = 1e-5
    temperature: float = 2.0
    alpha: float = 1.0
    grad_clip: float = 1.0
    log_every: int = 50

    def fingerprint(self) -> str:
        payload = "|".join(
            f"{k}={v}" for k, v in sorted(self.__dict__.items())
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def distillation_loss(
    student_logits: Tensor,
    teacher_logits: Tensor,
    temperature: float = 2.0,
) -> Tensor:
    """Forward KL from the teacher's distribution to the student's.

    The ``T**2`` factor restores the gradient magnitude that dividing the
    logits by ``T`` removed, so the same learning rate works across
    temperatures. Omitting it is why a temperature sweep sometimes looks like
    a learning-rate sweep.
    """
    t = max(temperature, 1e-6)
    s_logp = F.log_softmax(student_logits.float() / t, dim=-1)   # (N, V)
    t_logp = F.log_softmax(teacher_logits.float() / t, dim=-1)   # (N, V)
    kl = F.kl_div(s_logp, t_logp, reduction="batchmean", log_target=True)
    return kl * (t * t)


@dataclass
class RecoveryState:
    """What ``recover`` reports back, per logged step."""

    step: int
    loss: float
    sparsity: float
    tokens: int


def teacher_state_hash(teacher: nn.Module) -> str:
    """Hash the teacher's weights.

    Chapter 40's debugging checklist asks you to confirm the recovery teacher
    is the *unpruned* model and not an earlier checkpoint of the pruned one.
    That mistake produces a run that converges beautifully to the wrong thing,
    so it is worth being able to check mechanically.
    """
    h = hashlib.sha256()
    for name, p in sorted(teacher.state_dict().items()):
        h.update(name.encode())
        h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def recover(
    student: nn.Module,
    teacher: nn.Module,
    batches: Iterable[tuple[Tensor, Tensor]],
    masks: MaskSet | None,
    cfg: RecoveryConfig,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    forward: Callable[[nn.Module, Tensor], Tensor] | None = None,
    on_log: Callable[[RecoveryState], None] | None = None,
) -> list[RecoveryState]:
    """Run recovery fine-tuning and return the logged sparsity trace.

    Args:
        student: The pruned model. Trained in place.
        teacher: The unpruned parent. Frozen, and never put in train mode —
            a teacher with dropout active produces a different target every
            time it sees the same batch, which shows up as a loss that will
            not settle.
        batches: ``(input_ids, targets)`` pairs from the pretraining mixture.
        masks: Zero-masks to re-apply after every optimizer step. ``None``
            when the pruning was structural and there is nothing to re-grow.
        cfg: The run's configuration.
        optimizer: Defaults to AdamW at ``cfg.lr``.
        forward: ``(model, ids) -> logits``. Defaults to calling the model and
            reading ``.logits`` if present.
        on_log: Called with each ``RecoveryState``.
    """
    opt = optimizer or torch.optim.AdamW(student.parameters(), lr=cfg.lr)
    run = forward or _default_forward
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student.train()

    trace: list[RecoveryState] = []
    tokens = 0
    for step, (ids, targets) in enumerate(batches):
        if tokens >= cfg.token_budget:
            break
        with torch.no_grad():
            t_logits = run(teacher, ids)              # (B, T, V)
        s_logits = run(student, ids)                  # (B, T, V)
        vocab = s_logits.shape[-1]
        loss = cfg.alpha * distillation_loss(
            s_logits.reshape(-1, vocab),
            t_logits.reshape(-1, vocab),
            cfg.temperature,
        )
        if cfg.alpha < 1.0:
            loss = loss + (1.0 - cfg.alpha) * F.cross_entropy(
                s_logits.reshape(-1, vocab).float(),
                targets.reshape(-1),
                ignore_index=-100,
            )

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.grad_clip)
        opt.step()
        # After the step, always. An optimizer with momentum revives pruned
        # weights, and this single line is the difference between a 50%-sparse
        # model and a 43%-sparse one that claims to be 50%.
        if masks is not None:
            masks.apply(student)

        tokens += int(ids.numel())
        if step % cfg.log_every == 0:
            state = RecoveryState(
                step=step,
                loss=float(loss.detach()),
                sparsity=masks.overall_sparsity(student) if masks else 0.0,
                tokens=tokens,
            )
            trace.append(state)
            if on_log is not None:
                on_log(state)
    student.eval()
    return trace


def _default_forward(model: nn.Module, ids: Tensor) -> Tensor:
    out = model(ids)
    return out.logits if hasattr(out, "logits") else out


@dataclass
class RecoveryRecord:
    """Provenance for the recovery stage, folded into ``prune_report.json``."""

    config: RecoveryConfig
    teacher_hash: str
    trace: list[RecoveryState] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "recovery_config": self.config.__dict__,
            "recovery_config_hash": self.config.fingerprint(),
            "teacher_state_hash": self.teacher_hash,
            "final_sparsity": self.trace[-1].sparsity if self.trace else None,
            "tokens_seen": self.trace[-1].tokens if self.trace else 0,
        }
