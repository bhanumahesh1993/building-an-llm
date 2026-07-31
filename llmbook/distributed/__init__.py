"""Distributed training: the five axes and the memory budget (Chapters 19-20).

One module per axis, deliberately small, because the useful content is the
launcher and the configuration rather than the algorithm:

``ddp.py``
    The wrapper, the parameter broadcast, and the accumulation guard.
``fsdp.py``
    FSDP2 wrapping, mixed precision, and the checkpoint-ordering trap.
``memory.py``
    The five-line budget, itemized per ZeRO stage, from a ``GPTConfig``.
``tp.py``
    Column- and row-parallel linears with their collectives as explicit
    autograd functions.
``pp.py``
    The 1F1B schedule you can read against Figure 19-2.

``memory.py`` needs no GPU and no process group; the rest degrade to a world
size of one so that ``tests/test_distributed_smoke.py`` can run two ``gloo``
processes on a laptop CPU.
"""

from llmbook.distributed.ddp import (
    DEFAULT_BUCKET_CAP_MB,
    CollectiveCounter,
    ScalingPlan,
    accumulate_backward,
    allreduce_bytes,
    assert_replicas_identical,
    cleanup_ddp,
    count_collectives,
    default_backend,
    get_rank,
    get_world_size,
    hides_allreduce,
    is_distributed,
    iter_micro_batches,
    setup_ddp,
)
from llmbook.distributed.fsdp import (
    ShardingPlan,
    build_device_mesh,
    full_param_numel,
    local_shard_numel,
    shard_model,
    sharding_plan,
    summarize_shards,
    transformer_blocks,
    zero3_comm_multiplier,
)
from llmbook.distributed.memory import (
    DEFAULT_OVERHEAD_GIB,
    SWIGLU_FULL_PER_TOKEN,
    SWIGLU_SAVED_PER_TOKEN,
    SWIGLU_SELECTIVE_PER_TOKEN,
    ZERO_BYTES_PER_PARAM,
    MemoryBudget,
    activation_elements_per_token,
    budget_gib,
    checkpoint_overhead,
    checkpoint_trade_table,
    memory_budget,
    offload_hides,
    param_count,
    zero_stage_table,
)
from llmbook.distributed.pp import (
    PipelineOp,
    PipelineStage,
    bubble_fraction,
    micro_batches_for_bubble,
    peak_activations_1f1b,
    pp_send_bytes_per_step,
    render_schedule,
    run_1f1b,
    schedule_1f1b,
    split_layers,
)
from llmbook.distributed.tp import (
    ColumnParallelLinear,
    ColumnRowParallelMLP,
    RowParallelLinear,
    copy_to_parallel_region,
    gather_from_parallel_region,
    reduce_from_parallel_region,
    scatter_to_parallel_region,
    tp_bytes_per_block_per_step,
)

__all__ = [
    "DEFAULT_BUCKET_CAP_MB",
    "DEFAULT_OVERHEAD_GIB",
    "SWIGLU_FULL_PER_TOKEN",
    "SWIGLU_SAVED_PER_TOKEN",
    "SWIGLU_SELECTIVE_PER_TOKEN",
    "ZERO_BYTES_PER_PARAM",
    "CollectiveCounter",
    "ColumnParallelLinear",
    "ColumnRowParallelMLP",
    "MemoryBudget",
    "PipelineOp",
    "PipelineStage",
    "RowParallelLinear",
    "ScalingPlan",
    "ShardingPlan",
    "accumulate_backward",
    "activation_elements_per_token",
    "allreduce_bytes",
    "assert_replicas_identical",
    "bubble_fraction",
    "budget_gib",
    "build_device_mesh",
    "checkpoint_overhead",
    "checkpoint_trade_table",
    "cleanup_ddp",
    "copy_to_parallel_region",
    "count_collectives",
    "default_backend",
    "full_param_numel",
    "gather_from_parallel_region",
    "get_rank",
    "get_world_size",
    "hides_allreduce",
    "is_distributed",
    "iter_micro_batches",
    "local_shard_numel",
    "memory_budget",
    "micro_batches_for_bubble",
    "offload_hides",
    "param_count",
    "peak_activations_1f1b",
    "pp_send_bytes_per_step",
    "reduce_from_parallel_region",
    "render_schedule",
    "run_1f1b",
    "scatter_to_parallel_region",
    "schedule_1f1b",
    "setup_ddp",
    "shard_model",
    "sharding_plan",
    "split_layers",
    "summarize_shards",
    "tp_bytes_per_block_per_step",
    "transformer_blocks",
    "zero3_comm_multiplier",
    "zero_stage_table",
]
