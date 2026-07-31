"""Tensor parallelism: column- and row-parallel linears.

Chapter 19 (Distributed Training). The decomposition is Megatron-LM's
(Shoeybi et al., arXiv:1909.08053).

Take an MLP, ``Y = sigma(XA)B``. Split ``A`` **by columns** across ``P``
ranks. Rank ``i`` computes ``X A_i``, of shape ``(B, T, d_ff/P)``, using the
full ``X`` every rank already has: no communication. Because ``sigma`` is
elementwise, ``sigma(X A_i)`` is also local: no communication. Now split ``B``
**by rows** to match. Rank ``i`` computes ``sigma(X A_i) B_i``, which has the
full output shape but holds only a partial sum, and one all-reduce completes
it.

The choice of column-then-row is the whole trick. It puts the nonlinearity
where the split is exact, so the two matmuls of an MLP cost **one** collective
rather than two. Swap the split direction on either layer and the composition
stops being the identity you expected — Exercise 3 of Chapter 19 asks you to
do exactly that and describe the failure, and
``tests/test_distributed_smoke.py`` asserts the correct case.

The collectives are written as explicit ``autograd.Function`` subclasses
rather than left to the framework, because the placement is the content. Read
the four of them in order and the symmetry is the point:

===============================  ==================  ==================
Region boundary                  forward             backward
===============================  ==================  ==================
``copy_to_parallel_region``      identity            all-reduce
``reduce_from_parallel_region``  all-reduce          identity
``scatter_to_parallel_region``   split               all-gather
``gather_from_parallel_region``  all-gather          split
===============================  ==================  ==================

A column-parallel layer is identity-forward and all-reduce-backward on its
input; a row-parallel layer is the reverse on its output. Four all-reduces of
a ``(b, T, C)`` activation per transformer block per step is the bill, which
is why **tensor parallelism goes inside a node and stops at the node
boundary**: at 8 ranks, a 32-block model at ``T=8192, C=4096`` moves 15.0 GB
per rank per step, which is 37 ms on NVLink and 601 ms on an inter-node
fabric against about 109 ms of compute.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn


def _group_size(group: Any) -> int:
    if not (dist.is_available() and dist.is_initialized()):
        return 1
    return dist.get_world_size(group=group)


def _group_rank(group: Any) -> int:
    if not (dist.is_available() and dist.is_initialized()):
        return 0
    return dist.get_rank(group=group)


def _all_reduce(x: Tensor, group: Any = None) -> Tensor:
    """Sum across the tensor-parallel group, in place, returning the tensor."""
    if _group_size(group) == 1:
        return x
    dist.all_reduce(x, group=group)
    return x


def _split_last(x: Tensor, world: int, rank: int) -> Tensor:
    """Take this rank's contiguous slice of the last dimension."""
    if world == 1:
        return x
    if x.size(-1) % world != 0:
        raise ValueError(f"last dim {x.size(-1)} not divisible by {world} ranks")
    return x.chunk(world, dim=-1)[rank].contiguous()  # (..., C/P)


def _all_gather_last(x: Tensor, group: Any = None) -> Tensor:
    """Concatenate every rank's slice back along the last dimension."""
    world = _group_size(group)
    if world == 1:
        return x
    parts = [torch.empty_like(x) for _ in range(world)]
    dist.all_gather(parts, x.contiguous(), group=group)
    return torch.cat(parts, dim=-1)  # (..., C)


class _CopyToParallelRegion(torch.autograd.Function):
    """Identity forward, all-reduce backward.

    This is the *entry* to a column-parallel layer. The forward needs nothing:
    every rank already holds the full input. The backward does: each rank
    computed a partial input-gradient from its own column slice, and the true
    gradient is their sum.
    """

    @staticmethod
    def forward(ctx: Any, x: Tensor, group: Any) -> Tensor:  # type: ignore[override]
        ctx.group = group
        return x

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None]:  # type: ignore[override]
        return _all_reduce(grad.contiguous(), ctx.group), None


class _ReduceFromParallelRegion(torch.autograd.Function):
    """All-reduce forward, identity backward.

    The *exit* from a row-parallel layer. The forward completes the partial
    sums; the backward needs nothing, because every rank wants the same
    output-gradient and already has it.
    """

    @staticmethod
    def forward(ctx: Any, x: Tensor, group: Any) -> Tensor:  # type: ignore[override]
        return _all_reduce(x.contiguous(), group)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None]:  # type: ignore[override]
        return grad, None


class _ScatterToParallelRegion(torch.autograd.Function):
    """Split forward, all-gather backward. Feeds a row-parallel layer."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, group: Any) -> Tensor:  # type: ignore[override]
        ctx.group = group
        world, rank = _group_size(group), _group_rank(group)
        return _split_last(x, world, rank)  # (..., C/P)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None]:  # type: ignore[override]
        return _all_gather_last(grad, ctx.group), None  # (..., C)


class _GatherFromParallelRegion(torch.autograd.Function):
    """All-gather forward, split backward. Ends a column-parallel region."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, group: Any) -> Tensor:  # type: ignore[override]
        ctx.group = group
        return _all_gather_last(x, group)  # (..., C)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None]:  # type: ignore[override]
        world, rank = _group_size(ctx.group), _group_rank(ctx.group)
        return _split_last(grad, world, rank), None  # (..., C/P)


def copy_to_parallel_region(x: Tensor, group: Any = None) -> Tensor:
    return _CopyToParallelRegion.apply(x, group)  # type: ignore[no-any-return]


def reduce_from_parallel_region(x: Tensor, group: Any = None) -> Tensor:
    return _ReduceFromParallelRegion.apply(x, group)  # type: ignore[no-any-return]


def scatter_to_parallel_region(x: Tensor, group: Any = None) -> Tensor:
    return _ScatterToParallelRegion.apply(x, group)  # type: ignore[no-any-return]


def gather_from_parallel_region(x: Tensor, group: Any = None) -> Tensor:
    return _GatherFromParallelRegion.apply(x, group)  # type: ignore[no-any-return]


class ColumnParallelLinear(nn.Module):
    """``y = x W^T + b`` with ``W`` split by output columns.

    Each rank owns ``out_features / P`` output columns and sees the whole
    input. The output is sharded, which is exactly what the next layer wants
    if it is row-parallel — that is the composition that costs one collective.

    Args:
        in_features: Input width.
        out_features: Full output width, before sharding.
        bias: Add a bias. It is sharded with the columns.
        gather_output: All-gather the output so the layer looks like an
            ordinary ``nn.Linear`` to whatever follows. Correct, and it throws
            away the entire point when the next layer is row-parallel, so the
            default is ``False``.
        group: Process group. ``None`` is the world group, and no group at
            all means ``P = 1``, which is how this class stays runnable on a
            single process.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        gather_output: bool = False,
        group: Any = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        world = _group_size(group)
        if out_features % world != 0:
            raise ValueError(
                f"out_features {out_features} not divisible by {world} ranks"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.out_per_rank = out_features // world
        self.gather_output = gather_output
        self.group = group
        self.weight = nn.Parameter(
            torch.empty(self.out_per_rank, in_features, device=device, dtype=dtype)
        )
        self.bias = (
            nn.Parameter(torch.zeros(self.out_per_rank, device=device, dtype=dtype))
            if bias
            else None
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Fan-in is the *full* input width on every rank, so the init matches
        # the single-device layer this is a sharding of.
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        x = copy_to_parallel_region(x, self.group)  # (B, T, C) identity fwd
        y = F.linear(x, self.weight, self.bias)  # (B, T, out/P)
        if self.gather_output:
            y = gather_from_parallel_region(y, self.group)  # (B, T, out)
        return y

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features} "
            f"({self.out_per_rank}/rank), gather_output={self.gather_output}"
        )


class RowParallelLinear(nn.Module):
    """``y = x W^T + b`` with ``W`` split by input rows.

    Each rank owns ``in_features / P`` input rows, computes a partial sum over
    its slice, and one all-reduce completes it. The bias is added *after* the
    reduction on every rank, not before, or it would be counted ``P`` times —
    that is the most common way to get this class subtly wrong, and the
    failure is a constant offset that looks like a learning-rate problem.

    Args:
        in_features: Full input width, before sharding.
        out_features: Output width, replicated.
        bias: Add a bias, replicated and applied post-reduction.
        input_is_parallel: The input is already sharded across ranks, which
            is true when the previous layer was column-parallel. When
            ``False`` the layer scatters it first, at the cost of a collective
            in the backward pass.
        group: Process group.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        input_is_parallel: bool = True,
        group: Any = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        world = _group_size(group)
        if in_features % world != 0:
            raise ValueError(
                f"in_features {in_features} not divisible by {world} ranks"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.in_per_rank = in_features // world
        self.input_is_parallel = input_is_parallel
        self.group = group
        self.weight = nn.Parameter(
            torch.empty(out_features, self.in_per_rank, device=device, dtype=dtype)
        )
        self.bias = (
            nn.Parameter(torch.zeros(out_features, device=device, dtype=dtype))
            if bias
            else None
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        if not self.input_is_parallel:
            x = scatter_to_parallel_region(x, self.group)  # (B, T, C/P)
        y = F.linear(x, self.weight)  # (B, T, out) partial sum
        y = reduce_from_parallel_region(y, self.group)  # (B, T, out) complete
        if self.bias is not None:
            y = y + self.bias  # after the reduce, or it is added P times
        return y

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features} ({self.in_per_rank}/rank), "
            f"out={self.out_features}, input_is_parallel={self.input_is_parallel}"
        )


class ColumnRowParallelMLP(nn.Module):
    """The two-matmul MLP that costs exactly one all-reduce.

    Column-parallel up, elementwise nonlinearity, row-parallel down. Read it
    beside ``ColumnParallelLinear`` and ``RowParallelLinear`` and the claim in
    Chapter 19 becomes checkable: there is one ``reduce_from_parallel_region``
    in the whole forward pass, and it is at the end.
    """

    def __init__(
        self,
        n_embd: int,
        hidden_dim: int,
        *,
        bias: bool = False,
        group: Any = None,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.up = ColumnParallelLinear(
            n_embd, hidden_dim, bias=bias, gather_output=False, group=group
        )
        self.down = RowParallelLinear(
            hidden_dim, n_embd, bias=bias, input_is_parallel=True, group=group
        )
        self.activation = activation

    def forward(self, x: Tensor) -> Tensor:
        h = self.up(x)  # (B, T, d_ff/P), no comm
        if self.activation == "gelu":
            h = F.gelu(h)  # elementwise, so the split stays exact
        elif self.activation == "silu":
            h = F.silu(h)
        else:
            raise ValueError(f"unknown activation {self.activation!r}")
        return self.down(h)  # (B, T, C), one all-reduce


def tp_bytes_per_block_per_step(
    batch: int, seq_len: int, n_embd: int, world: int, dtype_bytes: int = 2
) -> float:
    """Bytes a tensor-parallel block puts on the wire, per rank, per step.

    Four all-reduces of a ``(b, T, C)`` activation: one for the attention
    output projection and one for the MLP down projection, each with a
    counterpart on the input gradient in the backward pass. A ring all-reduce
    of ``S`` bytes moves ``2 * (P-1)/P * S`` per rank.

    Unlike data parallelism's all-reduce, this traffic scales with *tokens*
    rather than being amortized over them, which is why a larger batch does
    not rescue a tensor-parallel group that spans two nodes.
    """
    if world <= 1:
        return 0.0
    activation = batch * seq_len * n_embd * dtype_bytes
    per_collective = 2.0 * (world - 1) / world * activation
    return 4.0 * per_collective
