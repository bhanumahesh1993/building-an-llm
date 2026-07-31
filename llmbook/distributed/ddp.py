"""Distributed data parallelism, and the accumulation guard.

Chapter 19 (Distributed Training).

Data parallelism is the simplest thing that works: every rank holds a full
replica, every rank draws a different slice of the batch, and one all-reduce
after the backward pass averages the gradients so the replicas never diverge.
The entry-point pattern follows nanoGPT (github.com/karpathy/nanoGPT, MIT);
the wrapper is PyTorch's DDP (arXiv:2006.15704).

Two things in this file matter more than the wrapping call.

**Replicas must start identical.** A replica that started 1e-6 apart stays
1e-6 apart forever, and the divergence presents as a data bug for a week.
``setup_ddp`` broadcasts from rank 0 explicitly. That is redundant with what
``DistributedDataParallel`` already does at construction, and it is here
anyway: it is one line, it costs a startup, and it converts a class of silent
divergence into something you can assert.

**Gradient accumulation must suppress the all-reduce.** With accumulation only
the final micro-step's gradients are complete, so all-reducing every
micro-step multiplies your communication by the accumulation count for no
benefit whatsoever. This is the defect this module exists to make visible:
the symptom is that throughput *improves when you reduce* the accumulation
count, which is the opposite of what anyone expects, and it is invisible
without counting collectives. ``accumulate_backward`` takes ``no_sync`` as an
explicit argument so the wrong version can be run, measured, and understood
rather than merely warned about.

The cost model that decides whether DDP scales at all is in ``hides_allreduce``
below: the all-reduce hides when tokens per rank per step exceed
``F_peak * MFU / B_net``, and the parameter count cancels out of that
inequality, so the threshold is a property of the machine and not of the model.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel as DDP

# The framework default, and a real trade. Small buckets pay the (P-1)*alpha
# latency term of the ring cost model once each; large buckets leave less of
# the backward pass to hide them in. Measure rather than assume.
DEFAULT_BUCKET_CAP_MB = 25


def is_distributed() -> bool:
    """True when a process group is up. Everything here degrades without one."""
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_distributed() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_distributed() else 1


def default_backend() -> str:
    """``nccl`` where there is a CUDA device, ``gloo`` otherwise.

    The two-rank ``gloo`` smoke test on a laptop CPU is the version you should
    debug against, because every correctness bug in this file reproduces there
    and none of them needs a GPU to find.
    """
    return "nccl" if torch.cuda.is_available() else "gloo"


def setup_ddp(
    model: nn.Module,
    *,
    backend: str | None = None,
    bucket_cap_mb: int = DEFAULT_BUCKET_CAP_MB,
) -> tuple[nn.Module, int, int]:
    """Init the process group and wrap; returns model, rank, world.

    The CUDA calls are guarded so the same function is what the two-rank
    ``gloo`` smoke test runs. On CPU there is no device to set and
    ``device_ids`` must be ``None``, which is the only difference.
    """
    if not dist.is_initialized():
        dist.init_process_group(backend=backend or default_backend())
    rank = dist.get_rank()
    world = dist.get_world_size()
    device_ids: list[int] | None = None
    if torch.cuda.is_available():
        local = rank % torch.cuda.device_count()
        torch.cuda.set_device(local)
        model = model.to(f"cuda:{local}")
        device_ids = [local]
    for p in model.parameters():  # identical replicas
        dist.broadcast(p.data, src=0)
    wrapped = DDP(
        model,
        device_ids=device_ids,
        bucket_cap_mb=bucket_cap_mb,  # overlap granularity
        gradient_as_bucket_view=True,  # saves one grad copy
    )
    return wrapped, rank, world


def cleanup_ddp() -> None:
    """Tear the process group down. A leaked group hangs the next test."""
    if dist.is_initialized():
        dist.destroy_process_group()


def assert_replicas_identical(model: nn.Module, atol: float = 0.0) -> None:
    """Fail at startup if two ranks hold different parameters.

    Debugging-checklist item 8 from Chapter 19, as an assertion. Run it before
    the first step, not after the loss curves diverge on day three.
    """
    if not is_distributed():
        return
    for name, p in model.named_parameters():
        gathered = p.data.detach().clone()
        dist.broadcast(gathered, src=0)
        if not torch.allclose(p.data, gathered, atol=atol, rtol=0.0):
            raise RuntimeError(
                f"replica divergence at rank {get_rank()} in {name!r}: "
                f"max abs diff {(p.data - gathered).abs().max().item():.3e}"
            )


class CollectiveCounter:
    """Counts gradient all-reduces by standing in as DDP's comm hook.

    DDP's reducer runs in C++, so patching ``dist.all_reduce`` from Python
    sees nothing. Registering a communication hook does: the hook is invoked
    once per bucket per synchronizing backward pass, and ``no_sync()`` skips
    the reducer entirely, so the count is exactly the observable Chapter 19's
    debugging checklist asks for.

    Attach it with :func:`count_collectives` and read ``n_buckets``. One
    bucket-set per *optimizer* step is correct; one per *micro*-step means the
    accumulation guard is missing.
    """

    def __init__(self) -> None:
        self.n_buckets = 0
        self.n_bytes = 0

    def __call__(self, bucket: Any) -> torch.futures.Future[Tensor]:
        self.n_buckets += 1
        tensor = bucket.buffer()
        self.n_bytes += tensor.numel() * tensor.element_size()
        world = float(dist.get_world_size())
        # Divide before reducing rather than after: the sum of P BF16 values
        # can overflow the exponent range at large P, and the division is free
        # either way.
        tensor.div_(world)
        fut = dist.all_reduce(tensor, async_op=True).get_future()
        return fut.then(lambda f: f.value()[0])


def count_collectives(model: nn.Module) -> CollectiveCounter:
    """Instrument a DDP-wrapped model and return its counter."""
    if not isinstance(model, DDP):
        raise TypeError("count_collectives expects a DDP-wrapped module")
    counter = CollectiveCounter()
    model.register_comm_hook(state=None, hook=lambda _state, bucket: counter(bucket))
    return counter


def accumulate_backward(
    model: nn.Module,
    micro_batches: Sequence[tuple[Tensor, Tensor]],
    *,
    no_sync: bool = True,
    loss_fn: Callable[[nn.Module, Tensor, Tensor], Tensor] | None = None,
) -> float:
    """Run one optimizer step's worth of micro-batches, gradients accumulated.

    Args:
        model: A DDP-wrapped module, or a bare module when running unwrapped.
        micro_batches: ``(x, y)`` pairs. Each ``x`` is ``(B, T)`` token ids
            and each ``y`` is ``(B, T)`` next-token labels.
        no_sync: Suppress the all-reduce on every micro-step but the last.
            **This is the entire point of accumulation.** Setting it ``False``
            reproduces Chapter 19's defect: the communication volume is
            exactly the accumulation count too high, the numbers are still
            correct, and nothing warns you.
        loss_fn: Override how a loss is obtained from the model. The default
            calls ``model(x, targets=y).loss``, which is this repository's
            ``GPT`` contract from Chapter 12.

    Returns:
        The mean loss over the micro-batches, as a float.
    """
    n = len(micro_batches)
    if n == 0:
        raise ValueError("accumulate_backward needs at least one micro-batch")
    supports_no_sync = no_sync and hasattr(model, "no_sync")
    total = 0.0
    for i, (x, y) in enumerate(micro_batches):
        last = i == n - 1
        ctx = nullcontext() if (last or not supports_no_sync) else model.no_sync()
        with ctx:  # suppress all-reduce until last
            if loss_fn is not None:
                loss = loss_fn(model, x, y)
            else:
                loss = model(x, targets=y).loss  # (B, T) -> scalar
            (loss / n).backward()
        total += float(loss.detach())
    return total / n


@dataclass(frozen=True)
class ScalingPlan:
    """What one machine's arithmetic says about a data-parallel run.

    Attributes:
        tokens_per_rank: Tokens each rank processes per optimizer step.
        threshold: Tokens per rank per step needed to hide the all-reduce.
        hides: Whether the run is above the threshold.
        accum_needed: Accumulation micro-steps required at the given
            micro-batch and sequence length to get above it.
    """

    tokens_per_rank: int
    threshold: float
    hides: bool
    accum_needed: int


def hides_allreduce(
    peak_tflops: float,
    mfu: float,
    net_gb_s: float,
    micro_batch: int,
    seq_len: int,
    accum: int = 1,
) -> ScalingPlan:
    """Does DDP's all-reduce fit under the backward pass it must hide in?

    The ring all-reduce moves about ``4N`` bytes per rank per step for a BF16
    gradient buffer; the backward pass performs ``4Nt`` FLOPs for ``t`` tokens
    on that rank. Setting one against the other, **``N`` cancels**:

        t >= F_peak * MFU / B_net

    The tokens per rank per step required to hide the collective does not
    depend on model size at all. It is peak throughput times achieved
    utilization, divided by effective network bandwidth — a property of the
    machine and the fabric, nothing else.

    Use the *measured* bus bandwidth from a collective sweep, never the
    advertised link bandwidth. A card advertising 900 GB/s of aggregate
    bidirectional NVLink will not sustain it on an all-reduce, and the useful
    figures land in the low hundreds.
    """
    if net_gb_s <= 0:
        raise ValueError("net_gb_s must be positive")
    threshold = peak_tflops * 1e12 * mfu / (net_gb_s * 1e9)
    tokens = micro_batch * seq_len * accum
    per_micro = max(micro_batch * seq_len, 1)
    needed = max(1, -(-int(threshold) // per_micro))  # ceil division
    return ScalingPlan(
        tokens_per_rank=tokens,
        threshold=threshold,
        hides=tokens >= threshold,
        accum_needed=needed,
    )


def allreduce_bytes(n_params: int, dtype_bytes: int = 2) -> float:
    """Bytes a ring all-reduce moves per rank, per step.

    The ring cost is ``2 * (P-1)/P * S``, and ``2(P-1)/P`` approaches 2 as the
    rank count grows, so the bandwidth term is asymptotically independent of
    ``P``. That is why data parallelism scales at all, and why practitioners
    quote all-reduce volume as "twice the buffer".
    """
    return 2.0 * n_params * dtype_bytes


def iter_micro_batches(
    x: Tensor, y: Tensor, n_micro: int
) -> list[tuple[Tensor, Tensor]]:
    """Split one global batch into micro-batches along the batch axis."""
    if x.size(0) % n_micro != 0:
        raise ValueError(
            f"batch {x.size(0)} is not divisible by {n_micro} micro-batches"
        )
    step = x.size(0) // n_micro
    return [
        (x[i : i + step], y[i : i + step])  # (B/m, T) each
        for i in range(0, x.size(0), step)
    ]


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


def main(argv: Sequence[str] | None = None) -> int:
    """``torchrun`` entry point: a few DDP steps on a tiny model.

    Run it with::

        torchrun --nproc_per_node=2 -m llmbook.distributed.ddp --steps 5

    It exists so that the launcher, the process group, the broadcast, and the
    accumulation guard are all exercised by one command before anything is
    launched on a cluster.
    """
    import argparse

    from llmbook.model import GPT, get_preset

    ap = argparse.ArgumentParser(description="Minimal DDP training entry point.")
    ap.add_argument("--preset", type=str, default="tiny")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--no-sync", action="store_true", default=True)
    ap.add_argument("--without-no-sync", dest="no_sync", action="store_false")
    args = ap.parse_args(argv)

    cfg = get_preset(args.preset)
    torch.manual_seed(_env_int("RANK", 0))
    model, rank, world = setup_ddp(GPT(cfg))
    assert_replicas_identical(model.module)
    counter = count_collectives(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    t = min(cfg.block_size, 64)
    for step in range(args.steps):
        micro = [
            (
                torch.randint(0, cfg.vocab_size, (args.micro_batch, t)),
                torch.randint(0, cfg.vocab_size, (args.micro_batch, t)),
            )
            for _ in range(args.accum)
        ]
        opt.zero_grad(set_to_none=True)
        loss = accumulate_backward(model, micro, no_sync=args.no_sync)
        opt.step()
        if rank == 0:
            print(
                f"step {step:>4}  loss {loss:.4f}  world {world}  "
                f"bucket all-reduces so far {counter.n_buckets}"
            )
    cleanup_ddp()
    return 0


if __name__ == "__main__":  # pragma: no cover - launcher entry
    raise SystemExit(main())
