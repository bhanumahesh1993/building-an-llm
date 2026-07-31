"""Seeding, RNG capture, and an honest account of what stays random.

Chapter 14 (The Training Loop).

Reproducibility has two tiers and conflating them wastes days.

**Tier 1: same seed, same process, same hardware, same code.** Achievable, and
:func:`set_seed` plus :func:`get_rng_state` in the checkpoint gets you there.
This is the tier that makes checkpoint/resume an exact continuation and makes
an ablation mean something.

**Tier 2: bitwise identical anywhere.** Not achievable, and the list below is
why. Do not build a test that asserts it.

What stays nondeterministic even with ``deterministic=True``:

* **Atomics.** ``scatter_add``, ``index_add``, and the backward of
  ``embedding`` and of MoE dispatch accumulate with atomic float adds on GPU.
  Float addition is not associative, so the order the atomics happen to land
  in changes the last bits. ``torch.use_deterministic_algorithms(True)``
  replaces some of these with slower deterministic kernels and raises on the
  ones it cannot.
* **cuBLAS reduction order.** A matmul splits the reduction across thread
  blocks. The split depends on the shape, the architecture, and the heuristic
  cuBLAS picks that day. ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` pins it enough
  for run-to-run determinism on one machine, and nothing pins it across
  architectures.
* **Kernel selection.** cuDNN and the SDPA backend choose algorithms by
  benchmarking. ``torch.backends.cudnn.benchmark = False`` stops the
  autotuning, at a real speed cost.
* **Batch size changes the answer.** This is the one that surprises people.
  Cross-entropy over a batch is a sum, and a sum in floating point depends on
  how it is split. Running the same model on the same tokens with
  ``batch_size=8`` and with ``batch_size=4`` twice gives different logits in
  the last few bits -- not a bug, arithmetic. Gradient accumulation has the
  same property, which is why "my 2-GPU run does not match my 1-GPU run
  exactly" is expected rather than alarming.
* **Reduced precision.** In bf16 the last-bit differences above are not last
  bits any more; they are the third decimal place. Determinism claims in bf16
  are claims about a much coarser grid.

So: seed everything, checkpoint the RNG, and compare loss curves with a
tolerance you chose on purpose.
"""

from __future__ import annotations

import contextlib
import os
import random
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and torch (CPU and all CUDA devices).

    Args:
        seed: The seed. Any int; it is masked into the 32-bit range for
            NumPy, which refuses larger values.
        deterministic: Also ask torch for deterministic kernels and turn off
            cuDNN autotuning. Expect a 10-30% slowdown. Worth it while you
            are chasing a numerical bug, not worth it for a production run.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        # Must be set before the first cuBLAS handle is created, which is why
        # this belongs at the very top of a script and not halfway down.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_rng_state() -> dict[str, Any]:
    """Capture every RNG the training loop touches.

    Goes into the checkpoint. Without it, a resumed run re-draws dropout
    masks and data shuffles from a fresh stream, and the loss curve visibly
    steps at the resume point even though nothing is wrong with the weights.
    """
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    """Restore what :func:`get_rng_state` captured.

    Missing keys are skipped rather than raising, so a checkpoint written on
    a GPU box resumes on a laptop.
    """
    if not state:
        return
    if "python" in state:
        random.setstate(_as_tuple(state["python"]))
    if "numpy" in state:
        np.random.set_state(_as_tuple(state["numpy"]))
    if "torch" in state:
        # .cpu() is load-bearing, not defensive. The trainer restores with
        # torch.load(map_location=self.device), so on MPS or CUDA the RNG
        # payload arrives as a device tensor and torch.set_rng_state rejects it
        # with "RNG state must be a torch.ByteTensor" -- which surfaces as a
        # crash at the top of a resumed run, after the checkpoint has already
        # been written and the original process is gone.
        torch.set_rng_state(
            torch.as_tensor(state["torch"], dtype=torch.uint8).cpu()
        )
    if "cuda" in state and torch.cuda.is_available():
        # Device count can differ between the saving and loading host, which
        # is a legitimate resume scenario, not an error.
        with contextlib.suppress(RuntimeError, ValueError):
            torch.cuda.set_rng_state_all(state["cuda"])


def _as_tuple(value: Any) -> Any:
    """Round-trip helper: torch.save keeps tuples, JSON turns them into lists."""
    if isinstance(value, list):
        return tuple(_as_tuple(v) for v in value)
    return value


def seed_worker(worker_id: int) -> None:
    """``worker_init_fn`` for ``torch.utils.data.DataLoader``.

    Each worker process inherits the parent's NumPy seed at fork time, so
    without this every worker generates the *same* "random" augmentation and
    your data pipeline quietly has ``num_workers`` times less entropy than you
    think. torch's own per-worker seed is already offset; NumPy's is not.
    """
    worker_seed = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


@contextmanager
def deterministic_context(seed: int | None = None) -> Iterator[None]:
    """Run a block deterministically, then put the world back.

    Used by evaluation: an eval pass that draws from the training RNG stream
    shifts every subsequent training step, so two runs that differ only in how
    often they evaluated end up with different loss curves. Saving and
    restoring the RNG around the eval removes that coupling entirely.
    """
    saved = get_rng_state()
    prev_deterministic = torch.are_deterministic_algorithms_enabled()
    prev_cudnn = torch.backends.cudnn.deterministic
    prev_benchmark = torch.backends.cudnn.benchmark
    try:
        if seed is not None:
            set_seed(seed, deterministic=True)
        else:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        yield
    finally:
        torch.use_deterministic_algorithms(prev_deterministic, warn_only=True)
        torch.backends.cudnn.deterministic = prev_cudnn
        torch.backends.cudnn.benchmark = prev_benchmark
        set_rng_state(saved)


__all__ = [
    "deterministic_context",
    "get_rng_state",
    "seed_worker",
    "set_rng_state",
    "set_seed",
]
