"""Exact resume: the property the whole checkpoint format exists for.

Chapter 14 (The Complete Training Loop) and Chapter 17 (Training Stability).

Under a fixed seed and `torch.use_deterministic_algorithms`, on the `tiny`
config, this file does what Chapter 14 asks for:

  * trains 20 steps uninterrupted and records the loss at every step;
  * trains 10 steps, checkpoints, builds a *fresh* `Trainer` object, resumes,
    and trains 10 more -- the second half must match steps 11-20 of the
    uninterrupted run to within 1e-6;
  * hashes the concatenated batches from both runs and asserts the token
    stream is identical, not just the losses it produced;
  * asserts that resuming a loader with a configuration that does not match
    the checkpoint (`seq_len`, here) raises rather than silently training on
    the wrong data.

The fresh-object requirement is what makes the resume test real: resuming
into a `Trainer` that never left memory would pass even with a checkpoint
missing half its state, because the missing state is still sitting in RAM.
Every trainer below is a brand new object.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor

from llmbook.data.loader import DataLoaderConfig, TokenBufferLoader
from llmbook.model import GPT, GPTConfig
from llmbook.train.optim import OptimizerConfig
from llmbook.train.trainer import TrainConfig, Trainer

VOCAB = 64
SEQ_LEN = 8
BATCH_SIZE = 2
MODEL_SEED = 4242


def _tiny_model_config() -> GPTConfig:
    return GPTConfig(
        vocab_size=VOCAB,
        block_size=SEQ_LEN,
        n_layer=1,
        n_head=2,
        n_embd=16,
        dropout=0.0,
        use_flash=False,
    )


def _tokens() -> np.ndarray:
    return np.random.default_rng(0).integers(0, VOCAB, size=400)


def _build_trainer(
    out_dir: Path,
    *,
    max_steps: int,
    resume: str | None = None,
    seq_len: int = SEQ_LEN,
) -> Trainer:
    torch.manual_seed(MODEL_SEED)  # model init; irrelevant once resumed
    model = GPT(_tiny_model_config())
    loader_cfg = DataLoaderConfig(
        batch_size=BATCH_SIZE, seq_len=seq_len, seed=1234, shuffle=True, infinite=True
    )
    loader = TokenBufferLoader(_tokens(), loader_cfg)
    cfg = TrainConfig(
        out_dir=str(out_dir),
        max_steps=max_steps,
        batch_size=BATCH_SIZE,
        seq_len=seq_len,
        precision="fp32",
        seed=1234,
        deterministic=True,
        device="cpu",  # the suite is CPU-only; MPS/CUDA reduction order varies
        log_every=0,
        eval_every=0,
        ckpt_every=0,
        resume=resume,
        optimizer=OptimizerConfig(lr=1e-2),
    )
    return Trainer(model, cfg, train_loader=loader)


def _run_steps(trainer: Trainer, n: int) -> tuple[list[float], list[Tensor]]:
    """Manually drive `n` optimizer steps, recording the loss and the batch.

    `Trainer.train_step` does the forward/backward/optimizer work but, by
    design, only `Trainer.train()` advances `self.step` -- so a manual driver
    that wants the checkpoint's step counter to mean anything has to
    replicate that one line, same as the real driver loop does.
    """
    losses: list[float] = []
    batches: list[Tensor] = []
    for _ in range(n):
        batch = trainer._next_batch()
        batches.append(batch[0].clone())
        metrics = trainer.train_step(batch)
        losses.append(metrics["loss"])
        trainer.step += 1
    return losses, batches


def _hash_batches(batches: list[Tensor]) -> str:
    blob = torch.cat(batches, dim=0).numpy().tobytes()
    return hashlib.sha256(blob).hexdigest()


# ---------------------------------------------------------------------------
# Exact continuation
# ---------------------------------------------------------------------------


def test_resume_reproduces_the_uninterrupted_loss_curve(tmp_path: Path) -> None:
    uninterrupted = _build_trainer(tmp_path / "full", max_steps=20)
    losses_full, batches_full = _run_steps(uninterrupted, 20)

    first_half = _build_trainer(tmp_path / "half1", max_steps=10)
    losses_first, batches_first = _run_steps(first_half, 10)
    # The uninterrupted run and the about-to-be-interrupted run must already
    # agree for their shared first ten steps, or the rest of this test proves
    # nothing.
    for a, b in zip(losses_full[:10], losses_first, strict=True):
        assert a == pytest.approx(b, abs=1e-6)

    ckpt = first_half.save_checkpoint(tag="mid")

    resumed = _build_trainer(tmp_path / "half2", max_steps=20, resume=str(ckpt))
    assert resumed.step == 10
    losses_second, batches_second = _run_steps(resumed, 10)

    # The part that makes this test real: a fresh Trainer object, not the
    # one that just wrote the checkpoint. Continuing to train `first_half`
    # itself would pass even if `state_dict`/`load_checkpoint` were broken,
    # because nothing was ever thrown away.
    for step, (a, b) in enumerate(zip(losses_full[10:], losses_second, strict=True)):
        assert a == pytest.approx(b, abs=1e-6), f"loss diverged at resumed step {step}"

    # The token stream itself, not just the losses it produced, must match.
    full_hash = _hash_batches(batches_full)
    resumed_hash = _hash_batches(batches_first + batches_second)
    assert full_hash == resumed_hash


# ---------------------------------------------------------------------------
# Resuming into a mismatched configuration raises
# ---------------------------------------------------------------------------


def test_resume_with_mismatched_loader_config_raises(tmp_path: Path) -> None:
    """A checkpoint written at one `seq_len` must not load silently at another.

    Chapter 14's contract is that resuming into the wrong configuration is a
    loud failure, not a run that trains on data sliced differently than the
    checkpoint's optimizer state was fit to.
    """
    trainer = _build_trainer(tmp_path / "orig", max_steps=5)
    _run_steps(trainer, 5)
    ckpt = trainer.save_checkpoint(tag="mid")

    with pytest.raises(ValueError, match="seq_len"):
        _build_trainer(tmp_path / "mismatch", max_steps=10, resume=str(ckpt), seq_len=4)
