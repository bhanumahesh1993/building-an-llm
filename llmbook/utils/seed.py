"""Seed every generator, and an honest account of what stays random anyway.

Chapters 4 (PyTorch for LLM Development) and 14 (The Training Loop).

Reproducibility is a hierarchy, not a checkbox. The cheap tier is *same
process, same machine, same code*: seed the four RNG streams a training run
actually touches and you get it. The expensive tier is *bitwise identical
kernels*, which trades real speed for a guarantee most runs do not need. This
module gives you the cheap tier for free and the expensive tier on request;
:func:`seed_everything` is what Chapter 14's checkpoint-and-resume contract
in ``llmbook/train/determinism.py`` builds on top of, by additionally
*capturing and restoring* RNG state across a checkpoint rather than only
setting it once at process start.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed the four RNG streams; optionally force exact kernels.

    Args:
        seed: Applied to Python's ``random``, NumPy's global generator, and
            PyTorch's CPU and CUDA generators. ``torch.manual_seed`` seeds
            every CUDA device in the process, not just the current one.
        deterministic: Also ask PyTorch for deterministic kernels and turn
            off cuDNN's autotuner. Real cost: some ops get slower, and
            ``CUBLAS_WORKSPACE_CONFIG`` must be set before the first cuBLAS
            call in the process, which is why it happens here rather than
            being left to whoever calls this function last.

    ``PYTHONHASHSEED`` is set for completeness -- it affects hash-based
    iteration order (dict/set) in a *new* interpreter, not this one, since
    CPython reads it once at startup. Setting it here does nothing for the
    current process; it is here so a subprocess this process spawns (a
    dataloader worker, a distributed rank) inherits it.
    """
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))  # NumPy refuses a seed outside uint32
    torch.manual_seed(seed)  # also seeds every CUDA device
    if deterministic:
        # Must be set before the first cuBLAS handle is created, which is
        # why this belongs at the very top of a script and not halfway down
        # -- setting it after the first matmul does nothing, silently.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def worker_init_fn(worker_id: int) -> None:
    """Give each DataLoader worker a distinct, derived seed.

    PyTorch derives a per-worker seed for its own generator already, but
    libraries called inside ``__getitem__`` -- ``random``, NumPy -- do not
    know that, so every worker otherwise generates the *same* augmentation
    or sampling stream. Without this hook, effective data diversity is
    silently divided by ``num_workers``.
    """
    base = torch.initial_seed() % 2**32
    seed = (base + worker_id) % 2**32
    random.seed(seed)
    np.random.seed(seed)


# What no flag above fixes. Read before building a test that asserts bitwise
# equality of two arbitrary runs; it will fail for reasons that have nothing
# to do with your code.
NONDETERMINISM_NOTES = (
    "Atomics: scatter_add, index_add, and the backward of embedding and MoE "
    "dispatch accumulate with atomic float adds on GPU. Float addition is "
    "not associative, so arrival order changes the last bits; "
    "use_deterministic_algorithms replaces some of these and raises on the "
    "rest.",
    "cuBLAS reduction order: a matmul's reduction is split across thread "
    "blocks by a heuristic that depends on shape, architecture, and the day. "
    "CUBLAS_WORKSPACE_CONFIG pins it enough for run-to-run determinism on "
    "one machine and nothing pins it across architectures.",
    "Kernel selection: cuDNN and the SDPA backend choose algorithms by "
    "benchmarking unless autotuning is disabled, and the winner can vary "
    "between runs even with a fixed seed.",
    "Batch size changes the answer: cross-entropy over a batch is a sum, "
    "and a sum's floating-point result depends on how it is split. The same "
    "model on the same tokens gives different last-bit logits at "
    "batch_size=8 and batch_size=4 -- not a bug, arithmetic -- which is why "
    "gradient accumulation is not bitwise equal to one large batch.",
    "Reduced precision: in bf16 the differences above are not last bits "
    "any more; they are the third decimal place. A determinism claim in "
    "bf16 is a claim about a much coarser grid than in fp32.",
)


__all__ = ["NONDETERMINISM_NOTES", "seed_everything", "worker_init_fn"]
