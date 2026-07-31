"""FSDP2 sharding, and the ordering that silently costs 50% more traffic.

Chapter 20 (Memory-Efficient Training).

FSDP is PyTorch's implementation of the ZeRO idea (Rajbhandari et al.,
arXiv:1910.02054; Zhao et al., arXiv:2304.11277). FSDP2 is its
second-generation API, built on per-parameter ``DTensor`` sharding rather than
the original's flat buffers. It keeps the algorithm and changes the
representation, which matters mostly because per-parameter behaviours like
mixed dtypes and selective freezing become expressible without special cases.
It is labelled **[EMERGING]** in the book: it is the default path in PyTorch's
own distributed examples and in TorchTitan as of mid-2026, and it is still
moving.

Four decisions configure it, and each has a wrong answer that looks reasonable.

**Wrap per transformer block.** ``fully_shard`` applied to a module makes that
module one shard-and-gather unit. Wrap the whole model and the forward pass
all-gathers every parameter at once, so peak memory is the full model and you
have gained nothing. Wrap every ``Linear`` and you get hundreds of small
all-gathers per step, each paying the ``(P-1)*alpha`` latency term. A
transformer block is a few tens of millions of parameters, which is where ring
collectives reach their bandwidth plateau, and it gives the prefetcher a
natural lookahead of one block.

**Reduce gradients in FP32.** Parameters are gathered and computed in BF16;
that is the point. But a reduce-scatter sums ``P`` values into each output
element and BF16 carries eight bits of mantissa, so at large rank counts the
accumulated rounding error becomes comparable to the gradient itself.
``reduce_dtype=torch.float32`` doubles the bytes on that one collective and
removes the failure mode.

**Activation checkpointing goes inside the sharding unit.** This is the
defect the module exists to prevent. Wrap each block in the checkpoint wrapper
*first*, then ``fully_shard`` the wrapped block. Do it the other way and the
recomputed forward runs in a region where FSDP has already freed the
parameters, so the recompute triggers its own all-gather and you pay three
parameter all-gathers per block per step instead of two. **That is a 50%
increase in the dominant communication term, from an ordering that produces
identical numerics and no error message.** The only observable is the
all-gather count, which is why the smoke test counts them.

**Pass ``use_reentrant=False``.** The reentrant checkpoint implementation runs
the recomputed forward inside a nested autograd invocation, which can fire
FSDP's backward hooks in an order the framework does not expect. The symptom
ranges from a silent extra all-gather to an assertion deep in the framework.

Everything heavy is imported inside the functions, so this module imports on a
laptop with no CUDA and no distributed backend and the CPU test suite runs.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class ShardingPlan:
    """What was actually wrapped, so a run record can state it.

    Attributes:
        n_units: Wrapped shard-and-gather units, excluding the root.
        unit_params: Parameters in each unit, which is the message size the
            collectives will see.
        checkpointed: Units wrapped in the activation-checkpoint wrapper.
        param_dtype: dtype parameters are gathered and computed in.
        reduce_dtype: dtype gradients are reduced in.
        reshard_after_forward: Per-unit resharding decision.
    """

    n_units: int
    unit_params: tuple[int, ...]
    checkpointed: int
    param_dtype: str
    reduce_dtype: str
    reshard_after_forward: tuple[bool, ...]

    @property
    def all_gathers_per_step(self) -> int:
        """Two per unit that reshards after forward, one for those that do not.

        This is the number Chapter 20's debugging checklist tells you to count
        against a profiler trace. Three per unit means the checkpoint wrapper
        ended up outside the sharding unit.
        """
        return sum(2 if r else 1 for r in self.reshard_after_forward)


def _fsdp2() -> tuple[Any, Any]:
    """Import FSDP2 lazily and say something useful if it is not there."""
    try:
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    except ImportError as exc:  # pragma: no cover - depends on torch build
        raise RuntimeError(
            "FSDP2 (torch.distributed.fsdp.fully_shard) is unavailable in "
            f"torch {torch.__version__}; it needs torch >= 2.4"
        ) from exc
    return fully_shard, MixedPrecisionPolicy


def _checkpoint_wrapper() -> Any:
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        checkpoint_wrapper,
    )

    def wrap(module: nn.Module, preserve_rng_state: bool = False) -> nn.Module:
        # NO_REENTRANT is `use_reentrant=False`. See the module docstring for
        # why the other one is a trap next to FSDP's backward hooks.
        return checkpoint_wrapper(
            module,
            checkpoint_impl=CheckpointImpl.NO_REENTRANT,
            preserve_rng_state=preserve_rng_state,
        )

    return wrap


def transformer_blocks(model: nn.Module) -> Sequence[nn.Module] | None:
    """Find the per-block list to wrap, or ``None`` if there is not one.

    This repository's ``GPT`` names it ``blocks``; other codebases use
    ``layers`` or ``h``. Falling back through the three is not cleverness, it
    is what makes ``shard_model`` usable against a model you did not write.
    """
    for name in ("blocks", "layers", "h"):
        mod = getattr(model, name, None)
        if isinstance(mod, nn.ModuleList | nn.Sequential) and len(mod) > 0:
            return mod
    return None


def shard_model(
    model: nn.Module,
    mesh: Any,
    ckpt: bool = True,
    *,
    param_dtype: torch.dtype = torch.bfloat16,
    reduce_dtype: torch.dtype = torch.float32,
) -> nn.Module:
    """Per-block activation checkpointing, then per-block FSDP2.

    Three lines carry the chapter. The checkpoint wrapper is applied to the
    block **before** ``fully_shard`` sees it, which is why this loop is a
    rebind rather than a wrap-in-place. ``reduce_dtype=torch.float32`` is the
    summation-error fix. And ``reshard_after_forward`` is ``False`` only for
    the last block, whose backward begins microseconds after its forward ends,
    which removes one all-gather from the critical path for the memory cost of
    one block's parameters.

    The root ``fully_shard`` at the end catches the embedding, the final norm,
    and the output head, which are not blocks and would otherwise stay
    replicated on every rank.
    """
    fully_shard, MixedPrecisionPolicy = _fsdp2()
    mp = MixedPrecisionPolicy(
        param_dtype=param_dtype,  # gather + compute
        reduce_dtype=reduce_dtype,  # grad reduction
    )
    block_list = transformer_blocks(model)
    if block_list is None:
        raise ValueError(
            "shard_model needs a per-block module list (blocks/layers/h); "
            "wrapping the whole model as one unit gathers every parameter at "
            "once and gains nothing"
        )
    checkpoint_wrapper = _checkpoint_wrapper() if ckpt else None
    blocks = list(block_list)
    for i, blk in enumerate(blocks):
        if ckpt:  # AC inside the unit
            assert checkpoint_wrapper is not None
            block_list[i] = checkpoint_wrapper(blk, preserve_rng_state=False)
        fully_shard(
            block_list[i],
            mesh=mesh,
            mp_policy=mp,
            reshard_after_forward=(i < len(blocks) - 1),
        )
    fully_shard(model, mesh=mesh, mp_policy=mp)  # root unit
    return model


def sharding_plan(
    model: nn.Module,
    ckpt: bool = True,
    *,
    param_dtype: torch.dtype = torch.bfloat16,
    reduce_dtype: torch.dtype = torch.float32,
) -> ShardingPlan:
    """Describe what :func:`shard_model` would do, without a process group.

    The point of computing this separately is that the wrapping decision is
    arithmetic you can check on a laptop, and the thing that goes wrong is a
    decision rather than a kernel. Print it, look at ``unit_params``, and if
    the units are a few hundred thousand parameters you are about to pay the
    latency term hundreds of times per step.
    """
    block_list = transformer_blocks(model)
    if block_list is None:
        raise ValueError("no per-block module list found on this model")
    blocks = list(block_list)
    counts = tuple(sum(p.numel() for p in b.parameters()) for b in blocks)
    reshard = tuple(i < len(blocks) - 1 for i in range(len(blocks)))
    return ShardingPlan(
        n_units=len(blocks),
        unit_params=counts,
        checkpointed=len(blocks) if ckpt else 0,
        param_dtype=str(param_dtype).replace("torch.", ""),
        reduce_dtype=str(reduce_dtype).replace("torch.", ""),
        reshard_after_forward=reshard,
    )


def build_device_mesh(
    world_size: int, shard_degree: int | None = None, *, device_type: str | None = None
) -> Any:
    """A one- or two-dimensional mesh for full or hybrid sharding.

    Hybrid sharding is a direct application of Chapter 19's mesh-ordering
    rule: shard within a node and replicate across nodes, so the parameter
    all-gathers stay on the fast intra-node fabric and only the gradient
    reduction crosses the slow one. It costs memory, because the sharding
    factor is now the GPUs per node rather than the whole job, and it buys
    back most of stage 3's communication penalty. On a job whose model state
    fits in eight GPUs' worth of sharding it is very often the right answer
    and very often not the default.

    Args:
        world_size: Total ranks.
        shard_degree: Ranks to shard within. ``None`` shards across all of
            them, which is plain full sharding (ZeRO stage 3).
        device_type: ``cuda`` or ``cpu``. Defaults to whichever is available,
            so the two-rank ``gloo`` smoke test builds a CPU mesh.
    """
    from torch.distributed.device_mesh import init_device_mesh

    dev = device_type or ("cuda" if torch.cuda.is_available() else "cpu")
    if shard_degree is None or shard_degree == world_size:
        return init_device_mesh(dev, (world_size,), mesh_dim_names=("dp_shard",))
    if world_size % shard_degree != 0:
        raise ValueError(
            f"world_size {world_size} not divisible by shard_degree {shard_degree}"
        )
    replicate = world_size // shard_degree
    return init_device_mesh(
        dev,
        (replicate, shard_degree),
        mesh_dim_names=("dp_replicate", "dp_shard"),
    )


def local_shard_numel(param: Any) -> int:
    """Elements of a sharded parameter that live on this rank.

    A ``DTensor`` parameter answers with ``to_local()``; an ordinary tensor
    answers with itself, so this works before and after sharding and the smoke
    test can assert the ratio.
    """
    to_local = getattr(param, "to_local", None)
    if to_local is not None:
        return int(to_local().numel())
    return int(param.numel())


def full_param_numel(param: Any) -> int:
    """Elements of a parameter across all ranks, sharded or not.

    ``DTensor.shape`` reports the *global* shape, which is exactly what makes
    the ratio against ``local_shard_numel`` the assertion worth making.
    """
    return int(torch.Size(param.shape).numel())


def summarize_shards(model: nn.Module) -> dict[str, tuple[int, int]]:
    """``name -> (local elements, full elements)`` for every parameter.

    Checklist item: under full sharding, ``local * world_size`` should equal
    ``full`` for every parameter large enough to shard. A parameter whose
    local size equals its full size was not sharded, which usually means it
    sits outside every wrapped unit — the embedding and the output head are
    the usual culprits, and the root ``fully_shard`` call in
    :func:`shard_model` is what catches them.
    """
    out: dict[str, tuple[int, int]] = {}
    for name, p in model.named_parameters():
        out[name] = (local_shard_numel(p), full_param_numel(p))
    return out


def zero3_comm_multiplier(reshard_after_forward: Iterable[bool]) -> float:
    """Communication relative to plain data parallelism.

    Stage 3 gathers parameters before the forward, frees them, gathers again
    for the backward, and reduce-scatters the gradients: two all-gathers plus
    one reduce-scatter against DDP's one all-gather plus one reduce-scatter,
    which is 1.5x. Keeping a unit resident after its forward
    (``reshard_after_forward=False``) removes one of the gathers for that unit.
    """
    units = list(reshard_after_forward)
    if not units:
        return 1.0
    gathers = sum(2 if r else 1 for r in units)
    return (gathers + len(units)) / (2.0 * len(units))
