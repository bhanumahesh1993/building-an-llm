"""Pipeline parallelism: the 1F1B schedule, written to be read.

Chapter 19 (Distributed Training). The micro-batch pipeline formulation and
the bubble are GPipe's (Huang et al., arXiv:1811.06965).

Pipeline parallelism splits the model by depth. With ``S`` stages, stage ``j``
holds a contiguous group of blocks, receives an activation from stage ``j-1``,
computes, and sends to stage ``j+1``. Its communication is the cheapest of any
axis by a wide margin: one point-to-point send per stage boundary rather than
four collectives per layer. With 32 layers in 4 stages that is 3 sends against
128 collectives per micro-batch, which is why pipeline parallelism is the axis
you run across slow links.

Its cost is structural instead. The last stage cannot start until micro-batch
1 has traversed all ``S`` stages, and the first stage cannot finish until the
last micro-batch's gradient has come all the way back, so both ends idle for
``S-1`` stage-times:

    bubble = (S - 1) / (m + S - 1)

**1F1B changes the memory, not the bubble.** Instead of running all ``m``
forwards and then all ``m`` backwards, each stage alternates one forward with
one backward as soon as it can. The bubble fraction is identical. What changes
is that stage 0 holds at most ``S`` micro-batches' activations instead of all
``m``, which for a pipeline deep enough to be worth building is the difference
between fitting and not. That is why 1F1B is the default rather than an
optimization, and it is the most commonly misstated fact about it.

This module is illustrative rather than production-grade. The value is that
:func:`schedule_1f1b` returns the op sequence as data, so you can print it and
match it against Figure 19-2 line by line — and that it needs no distributed
backend at all, so the schedule is checkable on a laptop before any of the
communication is.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
import torch.distributed as dist
from torch import Tensor, nn

OpKind = Literal["forward", "backward"]


@dataclass(frozen=True)
class PipelineOp:
    """One entry of a stage's schedule.

    Attributes:
        kind: ``forward`` or ``backward``.
        micro: Index of the micro-batch this op processes.
        phase: ``warmup``, ``steady``, or ``drain``. The steady phase is the
            one that alternates, and it is where the pipeline is full.
    """

    kind: OpKind
    micro: int
    phase: str


def bubble_fraction(n_stages: int, n_micro: int, interleave: int = 1) -> float:
    """Fraction of every device that is idle.

    ``(S - 1) / (v * m + S - 1)``, where ``v`` is the interleaving factor.
    Interleaving gives each device ``v`` non-contiguous chunks of the model,
    so a 4-device pipeline with ``v = 2`` behaves like an 8-stage pipeline
    whose stages happen to be co-located in pairs. It divides the bubble by
    ``v`` and costs ``v`` times as many sends, and since the sends were cheap
    this is usually a good trade.

    Four stages with eight micro-batches wastes 27% of every device; with 32
    micro-batches, 8.6%. The working rule is ``m >= 4S`` to stay under 20% and
    ``m >= 8S`` to get near 10.
    """
    if n_stages < 1 or n_micro < 1 or interleave < 1:
        raise ValueError("stages, micro-batches and interleave must be positive")
    return (n_stages - 1) / (interleave * n_micro + n_stages - 1)


def micro_batches_for_bubble(n_stages: int, target: float, interleave: int = 1) -> int:
    """Smallest micro-batch count keeping the bubble at or below ``target``."""
    if not 0.0 < target < 1.0:
        raise ValueError("target bubble must be in (0, 1)")
    m = 1
    while bubble_fraction(n_stages, m, interleave) > target:
        m += 1
    return m


def schedule_1f1b(n_stages: int, n_micro: int, stage: int) -> list[PipelineOp]:
    """The op sequence one stage executes, as data you can print.

    Three phases. In **warmup**, stage ``j`` runs ``S - 1 - j`` forwards
    before its first backward can arrive, so the deepest stage warms up least
    and the first stage warms up most — that asymmetry is exactly what bounds
    the activation memory. In **steady**, it alternates one forward and one
    backward, which is where the name comes from. In **drain**, the remaining
    backwards come home.

    Every stage runs ``n_micro`` forwards and ``n_micro`` backwards in total,
    which is the invariant :func:`schedule_1f1b` is worth having as data: it
    is checkable without running anything.
    """
    if not 0 <= stage < n_stages:
        raise ValueError(f"stage {stage} outside [0, {n_stages})")
    if n_micro < 1:
        raise ValueError("need at least one micro-batch")

    n_warmup = min(n_stages - 1 - stage, n_micro)
    n_steady = n_micro - n_warmup

    ops: list[PipelineOp] = [
        PipelineOp("forward", i, "warmup") for i in range(n_warmup)
    ]
    for i in range(n_steady):
        ops.append(PipelineOp("forward", n_warmup + i, "steady"))
        ops.append(PipelineOp("backward", i, "steady"))
    ops.extend(
        PipelineOp("backward", n_steady + i, "drain") for i in range(n_warmup)
    )
    return ops


def peak_activations_1f1b(n_stages: int, n_micro: int, stage: int) -> int:
    """Micro-batches whose activations a stage holds at once.

    Under the all-forward GPipe schedule this is ``n_micro`` for every stage.
    Under 1F1B it is bounded by the warmup depth plus one, so the first stage
    holds at most ``S`` and the last holds one. This is the whole reason to
    prefer 1F1B, and it is computed here rather than asserted.
    """
    live = 0
    peak = 0
    for op in schedule_1f1b(n_stages, n_micro, stage):
        live += 1 if op.kind == "forward" else -1
        peak = max(peak, live)
    return peak


def render_schedule(n_stages: int, n_micro: int) -> str:
    """An ASCII gantt of the whole pipeline, to read against Figure 19-2.

    ``F`` is a forward, ``B`` a backward, ``.`` a bubble. Read down a column
    for what all stages are doing at one time step; read across a row for one
    device's life. The leading and trailing dots are the bubble, and they are
    the ``S-1`` stage-times the formula predicts.
    """
    lanes: list[list[str]] = []
    for stage in range(n_stages):
        ops = schedule_1f1b(n_stages, n_micro, stage)
        # Stage j starts j steps late and ends j steps early: the pipeline
        # has to fill and drain, and the offsets are what draws the bubble.
        lead = stage
        tail = 2 * (n_stages - 1) - stage
        row = ["."] * lead
        row += ["F" if op.kind == "forward" else "B" for op in ops]
        row += ["."] * tail
        lanes.append(row)
    width = max(len(row) for row in lanes)
    lines = [
        f"1F1B  stages={n_stages} micro={n_micro} "
        f"bubble={bubble_fraction(n_stages, n_micro):.1%}"
    ]
    for stage, row in enumerate(lanes):
        row = row + ["."] * (width - len(row))
        lines.append(f"  stage {stage}  {''.join(row)}")
    return "\n".join(lines)


class PipelineStage(nn.Module):
    """One device's contiguous slice of the model.

    Args:
        layers: The blocks this stage owns, in order.
        stage: This stage's index.
        n_stages: Total stage count.
        loss_fn: Called on the last stage only, as ``loss_fn(output, target)``.
    """

    def __init__(
        self,
        layers: Sequence[nn.Module],
        stage: int,
        n_stages: int,
        loss_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.stage = stage
        self.n_stages = n_stages
        self.loss_fn = loss_fn

    @property
    def is_first(self) -> bool:
        return self.stage == 0

    @property
    def is_last(self) -> bool:
        return self.stage == self.n_stages - 1

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def split_layers(layers: Sequence[nn.Module], n_stages: int) -> list[list[nn.Module]]:
    """Partition layers into contiguous stages, by count.

    By *count*, which is the wrong way and is here because it is the obvious
    way. Balance by measured time instead: the first stage carries the
    embedding, the last carries the output head and the loss, and at a large
    vocabulary the loss stage can be substantially heavier than a block. A
    pipeline is only as fast as its slowest stage and every stage waits for it
    every micro-batch, so a 20% imbalance costs 20% of the whole run. Profile
    one micro-batch per stage and move the boundaries until the times match;
    putting one fewer block on the last stage is the usual answer.
    """
    if n_stages < 1:
        raise ValueError("need at least one stage")
    n = len(layers)
    base, extra = divmod(n, n_stages)
    out: list[list[nn.Module]] = []
    start = 0
    for s in range(n_stages):
        size = base + (1 if s < extra else 0)
        out.append(list(layers[start : start + size]))
        start += size
    return out


class _Outbox:
    """Pending non-blocking sends, kept alive until they complete.

    **The sends must be non-blocking, and this is not an optimization.** With
    ``dist.send``, stage 0's second forward blocks trying to hand an
    activation to stage 1 while stage 1 blocks trying to hand a gradient back
    to stage 0, and the pipeline deadlocks on the very first steady-phase
    step. The schedule is correct and the transport is wrong, which is exactly
    the class of bug ``tests/test_distributed_smoke.py`` exists to catch: it
    hangs rather than failing, so it costs a cluster reservation to find if
    the two-rank CPU test does not find it first.

    The tensor references matter too. A tensor whose only reference is the
    caller's local can be freed before the transfer completes, and the
    receiver gets whatever the allocator put there next.
    """

    def __init__(self) -> None:
        self._pending: list[tuple[object, Tensor]] = []

    def send(self, tensor: Tensor, dst: int) -> None:
        buf = tensor.contiguous()
        work = dist.isend(buf, dst=dst)
        self._pending.append((work, buf))

    def drain(self) -> None:
        for work, _buf in self._pending:
            work.wait()  # type: ignore[attr-defined]
        self._pending.clear()


def _recv(shape: tuple[int, ...], src: int, dtype: torch.dtype) -> Tensor:
    """Blocking receive. The receiver genuinely needs the data to continue.

    Ordering is by (source, destination) pair: gloo and NCCL match a rank's
    sends to that rank's receives in issue order, which is why the schedule
    can be written as a flat op list with no tags.
    """
    buf = torch.empty(shape, dtype=dtype)
    dist.irecv(buf, src=src).wait()
    return buf


def run_1f1b(
    stage: PipelineStage,
    micro_batches: Sequence[tuple[Tensor, Tensor]],
    *,
    activation_shape: tuple[int, ...],
    dtype: torch.dtype = torch.float32,
) -> float:
    """Execute the 1F1B schedule for this rank's stage.

    Rank ``j`` is stage ``j``. Each micro-batch's forward activation travels
    down the pipeline and its input-gradient travels back up, both as ordinary
    point-to-point sends.

    Args:
        stage: This rank's ``PipelineStage``.
        micro_batches: ``(x, y)`` per micro-batch. Only the first stage reads
            ``x`` and only the last reads ``y``; the others receive.
        activation_shape: Shape of the tensor crossing a stage boundary,
            without which a receiver cannot allocate. Production
            implementations exchange metadata first; this one takes it as an
            argument because a hidden handshake is exactly the kind of magic
            this repository does not do.
        dtype: dtype of that tensor.

    Returns:
        Mean loss over the micro-batches on the last stage, and ``0.0``
        elsewhere, because only the last stage computes one.

    The gradients this leaves on the parameters are the same gradients the
    unsplit model produces — that equivalence is what
    ``tests/test_distributed_smoke.py`` asserts, and it is what catches a
    send/recv ordering bug, which is otherwise a deadlock or a silent
    wrong answer depending on the buffering.
    """
    if not (dist.is_available() and dist.is_initialized()):
        raise RuntimeError("run_1f1b needs an initialized process group")
    n_micro = len(micro_batches)
    ops = schedule_1f1b(stage.n_stages, n_micro, stage.stage)
    prev, nxt = stage.stage - 1, stage.stage + 1

    # Activations and their inputs, kept per micro-batch until the matching
    # backward consumes them. The peak size of this dict is exactly what
    # peak_activations_1f1b predicts.
    saved: dict[int, tuple[Tensor, Tensor]] = {}
    outbox = _Outbox()
    total_loss = 0.0

    for op in ops:
        if op.kind == "forward":
            x, y = micro_batches[op.micro]
            if stage.is_first:
                inp = x.detach().requires_grad_(True)
            else:
                inp = _recv(activation_shape, prev, dtype).requires_grad_(True)
            out = stage(inp)  # (B, T, C) or whatever the stage emits
            if stage.is_last:
                if stage.loss_fn is None:
                    raise ValueError("the last stage needs a loss_fn")
                loss = stage.loss_fn(out, y) / n_micro
                total_loss += float(loss.detach()) * n_micro
                saved[op.micro] = (inp, loss)
            else:
                outbox.send(out.detach(), nxt)
                saved[op.micro] = (inp, out)
        else:
            inp, out = saved.pop(op.micro)
            if stage.is_last:
                out.backward()
            else:
                grad = _recv(tuple(out.shape), nxt, dtype)
                out.backward(grad)
            if not stage.is_first:
                if inp.grad is None:
                    raise RuntimeError(
                        f"stage {stage.stage}: no input gradient for micro-batch "
                        f"{op.micro}; the stage detached its input or produced "
                        "an output the loss does not depend on"
                    )
                outbox.send(inp.grad, prev)

    outbox.drain()
    return total_loss / n_micro if stage.is_last else 0.0


def pp_send_bytes_per_step(
    batch: int,
    seq_len: int,
    n_embd: int,
    n_stages: int,
    n_micro: int,
    dtype_bytes: int = 2,
) -> float:
    """Point-to-point bytes one stage boundary carries per optimizer step.

    One activation down and one gradient back per micro-batch per boundary.
    There is no ``P`` factor at all, because a send is not a collective, which
    is the whole reason this axis tolerates a slow link.
    """
    activation = batch * seq_len * n_embd * dtype_bytes
    return 2.0 * activation * n_micro * max(n_stages - 1, 0)


def _describe(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - CLI
    import argparse

    ap = argparse.ArgumentParser(description="Print a 1F1B schedule.")
    ap.add_argument("--stages", type=int, default=4)
    ap.add_argument("--micro", type=int, default=8)
    args = ap.parse_args(argv)
    print(render_schedule(args.stages, args.micro))
    for s in range(args.stages):
        print(
            f"  stage {s}: peak live activations "
            f"{peak_activations_1f1b(args.stages, args.micro, s)} micro-batches"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(_describe())
