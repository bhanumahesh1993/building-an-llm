"""Optimizers. Part I, Chapter 15.

Two properties worth pinning: AdamW's decoupled decay is genuinely different
from L2 regularization (the whole point of the paper), and Muon's
Newton-Schulz iteration actually orthogonalizes, which is the only reason it
works.
"""

from __future__ import annotations

import pytest
import torch

from llmbook.train.optim import Muon, OptimizerConfig, build_optimizer
from llmbook.train.schedules import ScheduleConfig, get_lr


def tiny_model() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 8)
    )


def test_build_optimizer_separates_decay_groups() -> None:
    """Biases and norms must not be weight-decayed. Chapter 15's convention."""
    opt = build_optimizer(tiny_model(), OptimizerConfig(kind="adamw", weight_decay=0.1))
    decays = {g["weight_decay"] for g in opt.param_groups}
    assert 0.0 in decays and 0.1 in decays, (
        "expected one decayed and one undecayed group"
    )


def test_decoupled_decay_differs_from_l2() -> None:
    """AdamW is not Adam-plus-L2. If it were, the paper would not exist.

    With L2 the penalty enters the gradient and is therefore scaled by the
    adaptive second moment; decoupled decay is applied to the weights
    directly and is not. On the same batch the two diverge.
    """
    torch.manual_seed(1)
    x, y = torch.randn(4, 8), torch.randn(4, 8)

    def run(weight_decay: float, use_adamw: bool) -> torch.Tensor:
        torch.manual_seed(1)
        m = tiny_model()
        cls = torch.optim.AdamW if use_adamw else torch.optim.Adam
        opt = cls(m.parameters(), lr=1e-2, weight_decay=weight_decay)
        for _ in range(20):
            loss = ((m(x) - y) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return torch.cat([p.flatten() for p in m.parameters()])

    adamw = run(0.1, True)
    adam_l2 = run(0.1, False)
    assert not torch.allclose(adamw, adam_l2, rtol=1e-3, atol=1e-4)


def test_muon_step_runs_and_changes_weights() -> None:
    torch.manual_seed(2)
    w = torch.nn.Parameter(torch.randn(16, 16))
    before = w.detach().clone()
    opt = Muon([w], lr=0.02)
    (w.sum()).backward()
    opt.step()
    assert not torch.allclose(before, w.detach())


def test_newton_schulz_moves_toward_orthogonality() -> None:
    """Muon's premise: the update becomes closer to an orthogonal matrix.

    Measured as how close G^T G is to the identity. If this does not
    improve, the iteration is not doing its job and Muon is just SGD with
    extra arithmetic.
    """
    torch.manual_seed(3)
    g = torch.randn(32, 32)

    def off_identity(m: torch.Tensor) -> float:
        m = m / m.norm()
        gram = m.T @ m
        gram = gram / gram.diagonal().mean()
        return float((gram - torch.eye(m.size(1))).abs().mean())

    w = torch.nn.Parameter(torch.zeros(32, 32))
    w.grad = g.clone()
    opt = Muon([w], lr=1.0, momentum=0.0)
    opt.step()
    update = -w.detach()  # the applied step

    assert off_identity(update) < off_identity(g), (
        "Newton-Schulz did not move the update toward orthogonality"
    )


# ---------------------------------------------------------------------------
# Schedules (Chapter 15 covers optimizers and schedules together, and
# `tests/test_optim.py` is the file the chapter names for both)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["cosine", "wsd"])
def test_schedule_is_continuous_at_the_warmup_boundary(kind: str) -> None:
    """The last warmup step and the first post-warmup step must not jump."""
    cfg = ScheduleConfig(kind=kind, lr=1e-3, min_lr_ratio=0.1, warmup_steps=10, total_steps=100)
    just_before = get_lr(cfg.warmup_steps - 1, cfg)
    at_boundary = get_lr(cfg.warmup_steps, cfg)
    assert at_boundary == pytest.approx(just_before)


@pytest.mark.parametrize("kind", ["cosine", "wsd", "linear", "constant", "inverse_sqrt"])
def test_schedule_peaks_at_lr_max_after_warmup(kind: str) -> None:
    cfg = ScheduleConfig(kind=kind, lr=1e-3, min_lr_ratio=0.1, warmup_steps=10, total_steps=100)
    assert get_lr(cfg.warmup_steps, cfg) == pytest.approx(cfg.lr)


@pytest.mark.parametrize("kind", ["cosine", "wsd"])
def test_schedule_reaches_lr_min_at_the_final_step(kind: str) -> None:
    """`step == total_steps` is where both annealed schedules bottom out."""
    cfg = ScheduleConfig(kind=kind, lr=1e-3, min_lr_ratio=0.1, warmup_steps=10, total_steps=100)
    assert get_lr(cfg.total_steps, cfg) == pytest.approx(cfg.min_lr)


@pytest.mark.parametrize("kind", ["cosine", "wsd", "linear", "constant", "inverse_sqrt"])
def test_schedule_never_exceeds_lr_max(kind: str) -> None:
    """The overshoot guard: no step, including replayed steps past the
    configured horizon, may ever produce a rate above `lr`.
    """
    cfg = ScheduleConfig(kind=kind, lr=1e-3, min_lr_ratio=0.1, warmup_steps=10, total_steps=100)
    worst = max(get_lr(step, cfg) for step in range(0, 2 * cfg.total_steps))
    assert worst <= cfg.lr + 1e-12
