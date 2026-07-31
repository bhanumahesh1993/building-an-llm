"""Distillation losses and the on-policy loop.

Chapter 39. Four properties:

  * ``kd_loss`` is zero when the student's logits equal the teacher's, at any
    temperature, which catches the sign and normalization errors that otherwise
    show up as a model that trains backwards
  * the gradient norm is invariant to tau over the range 1 to 8, which is the
    tau^2 derivation turned into an executable check
  * the completion mask excludes every prompt position
  * a small student distilled from a teacher on a fixed batch drives the KL
    toward zero -- the overfit-a-single-batch drill applied to this loss
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from llmbook.model import GPT, GPTConfig
from llmbook.posttrain.distill import (
    DistillConfig,
    FeatureProjection,
    OnPolicyDistiller,
    TeacherRow,
    completion_mask,
    feature_loss,
    kd_loss,
    mixed_loss,
    reverse_kd_loss,
    sequence_distill,
    teacher_student_kl,
    uniform_layer_map,
)
from llmbook.posttrain.sft import CHATML, register_template
from llmbook.tokenizer import BPETokenizer

VOCAB = 32


def tiny_gpt(seed: int, n_layer: int = 2, n_embd: int = 32) -> GPT:
    torch.manual_seed(seed)
    return GPT(
        GPTConfig(
            vocab_size=VOCAB, block_size=32, n_layer=n_layer, n_head=2,
            n_embd=n_embd, dropout=0.0, use_flash=False,
        )
    )


# ---------------------------------------------------------------------------
# The logit loss
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tau", [0.5, 1.0, 2.0, 4.0, 8.0])
def test_kd_loss_is_zero_at_identity(tau: float) -> None:
    """Zero at identity, to a tolerance that scales with tau^2.

    Not a slack tolerance chosen to make the test pass. The teacher's side goes
    through ``softmax`` and then ``log``, while the student's goes through
    ``log_softmax`` directly, so the two disagree by about one fp32 epsilon per
    position -- and the ``tau^2`` factor multiplies that residual by 64 at
    tau=8. The loss can therefore be slightly negative at identity, which looks
    alarming and is arithmetic. If you need an exact zero, compute the teacher
    side with ``log_softmax`` too; the chapter prints the ``softmax``-then-log
    form, so this module keeps it and states the consequence here.
    """
    torch.manual_seed(0)
    z = torch.randn(2, 5, VOCAB)
    mask = torch.ones(2, 5)
    tol = max(1e-6, 1e-7 * tau**2)
    assert kd_loss(z, z.clone(), tau, mask).item() == pytest.approx(0.0, abs=tol)
    assert reverse_kd_loss(z, z.clone(), tau, mask).item() == pytest.approx(
        0.0, abs=tol
    )


def test_kd_loss_is_non_negative() -> None:
    torch.manual_seed(0)
    for _ in range(10):
        z_s = torch.randn(2, 4, VOCAB)
        z_t = torch.randn(2, 4, VOCAB)
        assert kd_loss(z_s, z_t, 2.0, torch.ones(2, 4)).item() >= -1e-6


def test_tau_squared_keeps_the_gradient_magnitude_flat() -> None:
    """The derivation as a check: the gradient is order 1/tau^2 without it.

    Without the factor, raising the temperature silently shrinks the
    distillation gradient and lets any hard-label term take over. With it,
    temperature changes which differences the loss emphasizes and not how
    strongly it pulls.
    """
    torch.manual_seed(0)
    z_t = torch.randn(4, 8, VOCAB)
    mask = torch.ones(4, 8)
    norms = []
    bare_norms = []
    for tau in (1.0, 2.0, 4.0, 8.0):
        z_s = torch.randn(4, 8, VOCAB, generator=torch.Generator().manual_seed(1))
        z_s.requires_grad_(True)
        kd_loss(z_s, z_t, tau, mask).backward()
        norms.append(float(z_s.grad.norm()))

        z_b = torch.randn(4, 8, VOCAB, generator=torch.Generator().manual_seed(1))
        z_b.requires_grad_(True)
        (kd_loss(z_b, z_t, tau, mask) / tau**2).backward()
        bare_norms.append(float(z_b.grad.norm()))

    assert max(norms) / min(norms) < 1.5  # flat to well within a factor
    assert bare_norms[0] / bare_norms[-1] > 20  # and 1/tau^2 without it


def test_a_confident_teacher_does_not_produce_nan() -> None:
    """``0 * log 0`` is 0 in the limit and NaN in floating point."""
    z_t = torch.full((1, 1, VOCAB), -1e4)
    z_t[0, 0, 3] = 1e4  # a one-hot teacher
    z_s = torch.zeros(1, 1, VOCAB)
    loss = kd_loss(z_s, z_t, 1.0, torch.ones(1, 1))
    assert torch.isfinite(loss)


def test_mask_excludes_prompt_positions() -> None:
    torch.manual_seed(0)
    z_s = torch.randn(1, 6, VOCAB)
    z_t = torch.randn(1, 6, VOCAB)
    mask = torch.zeros(1, 6)
    mask[:, 3:] = 1
    partial = kd_loss(z_s, z_t, 1.0, mask)
    # Changing a masked position cannot move the loss.
    z_s2 = z_s.clone()
    z_s2[0, 0] += 100.0
    torch.testing.assert_close(kd_loss(z_s2, z_t, 1.0, mask), partial)


def test_mixed_loss_interpolates_between_soft_and_hard() -> None:
    torch.manual_seed(0)
    z_s = torch.randn(2, 4, VOCAB, requires_grad=True)
    z_t = torch.randn(2, 4, VOCAB)
    targets = torch.randint(0, VOCAB, (2, 4))
    mask = torch.ones(2, 4)
    soft_only = mixed_loss(z_s, z_t, targets, mask, alpha=1.0)
    blended = mixed_loss(z_s, z_t, targets, mask, alpha=0.5)
    torch.testing.assert_close(soft_only, kd_loss(z_s, z_t, 2.0, mask))
    assert not torch.isclose(soft_only, blended)


def test_forward_and_reverse_kl_differ() -> None:
    torch.manual_seed(0)
    z_s = torch.randn(2, 4, VOCAB)
    z_t = torch.randn(2, 4, VOCAB)
    mask = torch.ones(2, 4)
    assert not torch.isclose(
        kd_loss(z_s, z_t, 1.0, mask), reverse_kd_loss(z_s, z_t, 1.0, mask)
    )


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


def test_feature_loss_needs_a_projection_across_widths() -> None:
    h_s = torch.randn(1, 4, 8)
    h_t = torch.randn(1, 4, 16)
    with pytest.raises(ValueError, match="width mismatch"):
        feature_loss(h_s, h_t, torch.ones(1, 4))
    proj = FeatureProjection(8, 16)
    assert torch.isfinite(feature_loss(h_s, h_t, torch.ones(1, 4), proj))


def test_feature_loss_is_zero_at_identity() -> None:
    h = torch.randn(2, 4, 8)
    assert feature_loss(h, h.clone(), torch.ones(2, 4)).item() == pytest.approx(
        0.0, abs=1e-6
    )


def test_uniform_layer_map_spans_the_teacher() -> None:
    pairs = uniform_layer_map(4, 12)
    assert pairs[0] == (0, 0)
    assert pairs[-1] == (3, 11)
    assert [s for s, _ in pairs] == [0, 1, 2, 3]
    assert uniform_layer_map(1, 8) == [(0, 7)]
    with pytest.raises(ValueError, match="at least one layer"):
        uniform_layer_map(0, 8)


# ---------------------------------------------------------------------------
# The completion mask
# ---------------------------------------------------------------------------


def test_completion_mask_covers_only_generated_positions() -> None:
    y = torch.randint(0, VOCAB, (2, 7))
    mask = completion_mask(y, prompt_len=3)
    assert mask.shape == (2, 7)
    assert mask[:, :3].sum() == 0
    assert mask[:, 3:].sum() == 8
    # If it ever equals 1.0 everywhere, the mask is not being applied.
    assert float(mask.mean()) < 1.0


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def test_kl_to_the_teacher_decreases_under_training() -> None:
    """The overfit-a-single-batch drill applied to the distillation loss."""
    teacher = tiny_gpt(seed=1).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = tiny_gpt(seed=2).train()

    torch.manual_seed(0)
    ids = torch.randint(0, VOCAB, (2, 12))
    mask = completion_mask(ids, prompt_len=4)
    batch = {"ids": ids, "mask": mask}

    distiller = OnPolicyDistiller(student, teacher, DistillConfig(tau=1.0))
    opt = torch.optim.AdamW(student.parameters(), lr=3e-3)
    first = distiller.step(batch, opt)
    for _ in range(60):
        last = distiller.step(batch, opt)

    assert last < first
    assert last < first * 0.5
    assert teacher_student_kl(student, teacher, ids, mask) < first


def test_the_teacher_is_never_updated() -> None:
    teacher = tiny_gpt(seed=1)
    student = tiny_gpt(seed=2)
    OnPolicyDistiller(student, teacher)
    assert not any(p.requires_grad for p in teacher.parameters())
    assert not teacher.training
    assert all(p.grad is None for p in teacher.parameters())


def test_multi_teacher_selection_routes_by_domain() -> None:
    """Specialize, then consolidate, with distillation as the consolidation."""
    math_teacher = tiny_gpt(seed=1).eval()
    code_teacher = tiny_gpt(seed=5).eval()
    student = tiny_gpt(seed=2)
    distiller = OnPolicyDistiller(
        student,
        [math_teacher, code_teacher],
        select_teacher=lambda batch: 0 if batch["domain"] == "math" else 1,
    )
    ids = torch.randint(0, VOCAB, (1, 8))
    mask = completion_mask(ids, 2)
    a = distiller.loss({"ids": ids, "mask": mask, "domain": "math"})
    b = distiller.loss({"ids": ids, "mask": mask, "domain": "code"})
    assert not torch.isclose(a, b)


def test_reverse_kl_config_switches_the_direction() -> None:
    teacher = tiny_gpt(seed=1).eval()
    student = tiny_gpt(seed=2)
    ids = torch.randint(0, VOCAB, (1, 8))
    batch = {"ids": ids, "mask": completion_mask(ids, 2)}
    fwd = OnPolicyDistiller(student, teacher, DistillConfig(reverse_kl=False))
    rev = OnPolicyDistiller(student, teacher, DistillConfig(reverse_kl=True))
    assert not torch.isclose(fwd.loss(batch), rev.loss(batch))


# ---------------------------------------------------------------------------
# Sequence level, and the provenance it must carry
# ---------------------------------------------------------------------------


def test_sequence_distill_shares_the_sft_code_path(tmp_path) -> None:
    tok = BPETokenizer()
    register_template(tok, CHATML)
    rows = [
        TeacherRow(
            prompt="what is 2+2?",
            completion="4.",
            teacher="big-model",
            teacher_version="v1",
            licence="Apache-2.0",
            generated="2026-07-31",
        )
        for _ in range(3)
    ]
    stats = sequence_distill(rows, tok, ctx=256, out=str(tmp_path))
    assert stats["rows"] >= 1
    assert 0.0 < stats["scored_frac"] < 1.0
    # The record that decides whether you may release the result.
    assert stats["teachers"] == ["big-model"]
    assert stats["licences"] == ["Apache-2.0"]


def test_teacher_row_carries_the_release_fields() -> None:
    row = TeacherRow(prompt="p", completion="c", teacher="t")
    assert row.licence == ""  # unset is visible, which is the point
    assert row.teacher == "t"


def test_projection_is_owned_by_the_trainer_not_the_model() -> None:
    """It is discarded after training, so it must not live inside the student."""
    student = tiny_gpt(seed=2)
    proj = FeatureProjection(32, 64)
    names = dict(student.named_modules())
    assert not any(isinstance(m, FeatureProjection) for m in names.values())
    assert isinstance(proj, nn.Module)
    assert math.isfinite(float(proj(torch.randn(1, 2, 32)).sum()))
