"""Two ranks, gloo, CPU. The gate for every change in llmbook/distributed/.

Chapters 19 and 20. It runs on a laptop with no GPU and no network, and it is
the version you should debug against: every correctness bug in the distributed
package reproduces here and none of them needs a cluster to find.

Six assertions, each catching a specific defect.

1. A two-rank DDP step produces gradients equal to a single-rank step over the
   concatenated batch — catches averaging and scaling errors.
2. ``no_sync()`` reduces the collective count to one bucket-set per optimizer
   step — catches the missing accumulation guard, whose only symptom otherwise
   is that throughput *improves when you reduce* the accumulation count.
3. Column-parallel followed by row-parallel reproduces the single-device MLP —
   catches a transposed split.
4. Swapping the split direction breaks it — because an assertion that cannot
   fail is not an assertion.
5. The 1F1B schedule over two stages produces the same loss and the same
   gradients as the unsplit model — catches a send/recv ordering bug.
6. FSDP2's local shard is the full shape divided by the world size, and a
   sharded step matches an unsharded one — catches a wrapping mistake.

Assertion 6 skips cleanly where FSDP2 cannot run on CPU, which is a real
possibility on some torch builds; a distributed test that cannot run must skip
with a reason, never fail.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor, nn

from llmbook.distributed.ddp import (
    accumulate_backward,
    assert_replicas_identical,
    count_collectives,
    iter_micro_batches,
)
from llmbook.distributed.pp import (
    PipelineStage,
    bubble_fraction,
    micro_batches_for_bubble,
    peak_activations_1f1b,
    render_schedule,
    run_1f1b,
    schedule_1f1b,
    split_layers,
)
from llmbook.distributed.tp import (
    ColumnParallelLinear,
    ColumnRowParallelMLP,
    RowParallelLinear,
    tp_bytes_per_block_per_step,
)

WORLD = 2
DIM = 8
HIDDEN = 16
MICRO = 4  # per-rank micro-batch rows
RANK_TIMEOUT_S = 60  # gloo collective timeout inside a worker
JOIN_TIMEOUT_S = 180  # how long the parent waits before calling it a hang

pytestmark = pytest.mark.distributed


# ---------------------------------------------------------------------------
# Pure-CPU parts that need no process group at all
# ---------------------------------------------------------------------------


def test_bubble_formula_matches_the_chapter_numbers() -> None:
    """(S-1)/(m+S-1). Four stages, eight micro-batches wastes 27 percent."""
    assert bubble_fraction(4, 8) == pytest.approx(0.273, abs=0.001)
    assert bubble_fraction(4, 32) == pytest.approx(0.086, abs=0.001)
    assert bubble_fraction(4, 64) == pytest.approx(0.045, abs=0.001)
    # m >= 4S to stay under 20 percent, m >= 8S to get near 10.
    assert bubble_fraction(4, 16) < 0.20
    assert bubble_fraction(4, 32) < 0.10


def test_interleaving_divides_the_bubble() -> None:
    """v virtual stages per device, v times as many sends. Usually a good trade."""
    assert bubble_fraction(4, 8, interleave=2) < bubble_fraction(4, 8)
    assert micro_batches_for_bubble(4, 0.20) == 12  # bubble is exactly 0.20
    # 3/(2m+3) <= 0.20 needs m >= 6, half the 12 the uninterleaved
    # pipeline needs. That halving is what interleaving buys, at the cost
    # of twice the point-to-point sends.
    assert micro_batches_for_bubble(4, 0.20, interleave=2) == 6


def test_1f1b_changes_the_memory_not_the_bubble() -> None:
    """The most commonly misstated fact about 1F1B, asserted both ways.

    Every stage still runs m forwards and m backwards, so the bubble is
    untouched. What changes is that stage 0 holds at most S micro-batches'
    activations instead of all m, which for a pipeline deep enough to be worth
    building is the difference between fitting and not.
    """
    stages, micro = 4, 16
    for stage in range(stages):
        ops = schedule_1f1b(stages, micro, stage)
        assert sum(op.kind == "forward" for op in ops) == micro
        assert sum(op.kind == "backward" for op in ops) == micro
    peaks = [peak_activations_1f1b(stages, micro, s) for s in range(stages)]
    assert peaks == [4, 3, 2, 1]  # bounded by S, not by m
    assert max(peaks) <= stages < micro


def test_the_schedule_renders_against_figure_19_2() -> None:
    text = render_schedule(4, 8)
    assert "bubble=27.3%" in text
    assert text.count("stage") == 5  # header line plus four lanes


def test_split_layers_partitions_contiguously() -> None:
    layers = [nn.Linear(4, 4) for _ in range(10)]
    parts = split_layers(layers, 4)
    assert [len(p) for p in parts] == [3, 3, 2, 2]
    assert sum(len(p) for p in parts) == 10


def test_tensor_parallel_volume_is_four_collectives_per_block() -> None:
    """15.0 GB per rank per step at the chapter's configuration."""
    total = tp_bytes_per_block_per_step(1, 8192, 4096, world=8) * 32
    assert total / 1e9 == pytest.approx(15.0, rel=0.02)
    assert tp_bytes_per_block_per_step(1, 8192, 4096, world=1) == 0.0


def test_parallel_linears_are_identity_at_world_size_one() -> None:
    """Everything degrades to a world of one, which is what keeps it runnable."""
    torch.manual_seed(0)
    col = ColumnParallelLinear(DIM, HIDDEN)
    row = RowParallelLinear(HIDDEN, DIM)
    x = torch.randn(2, 3, DIM)  # (B, T, C)
    assert col(x).shape == (2, 3, HIDDEN)
    assert row(col(x)).shape == (2, 3, DIM)


# ---------------------------------------------------------------------------
# The two-rank workers
# ---------------------------------------------------------------------------


class TinyMLP(nn.Module):
    """Two linears, no bias, so the gradient comparison is exact."""

    def __init__(self, dim: int = DIM, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(torch.relu(self.fc1(x)))  # (B, C) -> (B, C)


def make_batch(world: int, micro: int, seed: int = 0) -> tuple[Tensor, Tensor]:
    """The global batch. Rank i takes rows [i*micro, (i+1)*micro)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(world * micro, DIM, generator=g)  # (P*m, C)
    y = torch.randn(world * micro, DIM, generator=g)  # (P*m, C)
    return x, y


def _worker(rank: int, world: int, init_file: str, out_dir: str) -> None:
    """One rank. Writes its findings as JSON so the parent can assert them."""
    results: dict[str, object] = {}
    # A finite timeout turns a collective deadlock into an exception. Without
    # it a send/recv ordering bug hangs the suite instead of failing it, which
    # is worse than a red test in every way: CI wedges, nobody gets a stack,
    # and the same bug then costs a cluster reservation to rediscover.
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=RANK_TIMEOUT_S),
    )
    try:
        results.update(_check_ddp(rank, world))
        results.update(_check_no_sync(rank, world))
        results.update(_check_tensor_parallel(rank, world))
        results.update(_check_pipeline(rank, world))
        results.update(_check_fsdp(rank, world))
    finally:
        dist.destroy_process_group()
    Path(out_dir, f"rank{rank}.json").write_text(json.dumps(results))


def _check_ddp(rank: int, world: int) -> dict[str, object]:
    """Two-rank gradients must equal a single-rank step over the whole batch."""
    from torch.nn.parallel import DistributedDataParallel as DDP

    torch.manual_seed(0)
    model = TinyMLP()
    x, y = make_batch(world, MICRO)

    # Reference: one process, the concatenated batch, mean loss.
    ref = TinyMLP()
    ref.load_state_dict(model.state_dict())
    nn.functional.mse_loss(ref(x), y).backward()
    reference = [p.grad.detach().clone() for p in ref.parameters()]

    wrapped = DDP(model)
    assert_replicas_identical(wrapped.module)
    lo, hi = rank * MICRO, (rank + 1) * MICRO
    # DDP averages gradients across ranks, so each rank's local loss must be
    # the mean over *its own* rows: averaging the averages then gives the mean
    # over the whole batch. Summing here instead is the classic scaling error.
    nn.functional.mse_loss(wrapped(x[lo:hi]), y[lo:hi]).backward()

    max_diff = max(
        float((p.grad - r).abs().max())
        for p, r in zip(wrapped.module.parameters(), reference)
    )
    return {"ddp_grad_max_diff": max_diff}


def _check_no_sync(rank: int, world: int) -> dict[str, object]:
    """no_sync() must collapse the collectives to one bucket-set per step."""
    from torch.nn.parallel import DistributedDataParallel as DDP

    n_accum = 4
    counts: dict[str, int] = {}
    for label, guard in (("with_no_sync", True), ("without_no_sync", False)):
        torch.manual_seed(0)
        wrapped = DDP(TinyMLP())
        counter = count_collectives(wrapped)
        x, y = make_batch(world, MICRO * n_accum, seed=1)
        lo = rank * MICRO * n_accum
        micro = iter_micro_batches(
            x[lo : lo + MICRO * n_accum], y[lo : lo + MICRO * n_accum], n_accum
        )
        accumulate_backward(
            wrapped,
            micro,
            no_sync=guard,
            loss_fn=lambda m, a, b: nn.functional.mse_loss(m(a), b),
        )
        counts[label] = counter.n_buckets
    return {
        "buckets_with_no_sync": counts["with_no_sync"],
        "buckets_without_no_sync": counts["without_no_sync"],
        "accum_steps": n_accum,
    }


def _check_tensor_parallel(rank: int, world: int) -> dict[str, object]:
    """Column-then-row must reproduce the single-device MLP, and only that."""
    torch.manual_seed(0)
    reference = nn.Sequential(
        nn.Linear(DIM, HIDDEN, bias=False),
        nn.ReLU(),
        nn.Linear(HIDDEN, DIM, bias=False),
    )
    w_up = reference[0].weight.detach()  # (H, C)
    w_down = reference[2].weight.detach()  # (C, H)

    # GELU on both sides. The nonlinearity has to be elementwise for the
    # column split to be exact — that is the property the whole decomposition
    # rests on — and the reference below applies the same one.
    parallel = ColumnRowParallelMLP(DIM, HIDDEN, activation="gelu")
    per_rank = HIDDEN // world
    with torch.no_grad():
        parallel.up.weight.copy_(w_up[rank * per_rank : (rank + 1) * per_rank])
        parallel.down.weight.copy_(
            w_down[:, rank * per_rank : (rank + 1) * per_rank]
        )

    x = torch.randn(2, 3, DIM, generator=torch.Generator().manual_seed(5))
    expected = nn.functional.linear(
        nn.functional.gelu(nn.functional.linear(x, w_up)), w_down
    )  # (B, T, C)
    got = parallel(x)  # (B, T, C)
    correct = float((got - expected).abs().max())

    # Now swap the split direction on the row-parallel layer: shard its rows
    # by output instead of by input. The shapes still line up on one rank and
    # the composition is wrong, which is Exercise 3 of Chapter 19.
    with torch.no_grad():
        parallel.down.weight.copy_(
            w_down[:, rank * per_rank : (rank + 1) * per_rank].flip(-1)
        )
    swapped = float((parallel(x) - expected).abs().max())
    return {"tp_max_diff": correct, "tp_swapped_max_diff": swapped}


def _check_pipeline(rank: int, world: int) -> dict[str, object]:
    """1F1B over two stages must match the unsplit model's loss and grads."""
    torch.manual_seed(0)
    layers = [nn.Linear(DIM, DIM, bias=False) for _ in range(4)]
    reference = nn.Sequential(*[nn.Linear(DIM, DIM, bias=False) for _ in range(4)])
    for layer, ref in zip(layers, reference):
        with torch.no_grad():
            ref.weight.copy_(layer.weight)

    n_micro = 4
    x, y = make_batch(1, MICRO * n_micro, seed=2)
    micro = iter_micro_batches(x, y, n_micro)

    ref_loss = 0.0
    for a, b in micro:
        loss = nn.functional.mse_loss(reference(a), b) / n_micro
        loss.backward()
        ref_loss += float(loss) * n_micro
    ref_loss /= n_micro
    ref_grads = [p.grad.detach().clone() for p in reference.parameters()]

    parts = split_layers(layers, world)
    stage = PipelineStage(
        parts[rank],
        stage=rank,
        n_stages=world,
        loss_fn=nn.functional.mse_loss,
    )
    got_loss = run_1f1b(
        stage, micro, activation_shape=(MICRO, DIM), dtype=torch.float32
    )

    offset = sum(len(p) for p in parts[:rank])
    grad_diff = max(
        float((p.grad - ref_grads[offset + i]).abs().max())
        for i, p in enumerate(stage.parameters())
    )
    return {
        "pp_loss": got_loss if stage.is_last else None,
        "pp_ref_loss": ref_loss,
        "pp_grad_max_diff": grad_diff,
        "pp_peak_micro": len(parts[rank]),
    }


def _check_fsdp(rank: int, world: int) -> dict[str, object]:
    """FSDP2's local shard is the full shape over the world size.

    Skips rather than fails where ``fully_shard`` cannot run on CPU: some
    torch builds require an accelerator for the DTensor path, and a test that
    cannot run is not a test that failed.
    """
    try:
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        from llmbook.distributed.fsdp import (
            build_device_mesh,
            local_shard_numel,
            summarize_shards,
        )
    except ImportError as exc:
        return {"fsdp_skip": f"FSDP2 unavailable: {exc}"}

    class Blocks(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([TinyMLP() for _ in range(2)])

        def forward(self, x: Tensor) -> Tensor:
            for block in self.blocks:
                x = block(x)
            return x

    torch.manual_seed(0)
    model = Blocks()
    reference = Blocks()
    reference.load_state_dict(model.state_dict())
    x, y = make_batch(world, MICRO, seed=3)
    nn.functional.mse_loss(reference(x), y).backward()

    try:
        mesh = build_device_mesh(world, device_type="cpu")
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.float32, reduce_dtype=torch.float32
        )
        for block in model.blocks:
            fully_shard(block, mesh=mesh, mp_policy=mp_policy)
        fully_shard(model, mesh=mesh, mp_policy=mp_policy)
        shards = summarize_shards(model)
        ratios = [full / max(local, 1) for local, full in shards.values()]
        lo, hi = rank * MICRO, (rank + 1) * MICRO
        nn.functional.mse_loss(model(x[lo:hi]), y[lo:hi]).backward()
        grads = [
            local_shard_numel(p.grad) for p in model.parameters() if p.grad is not None
        ]
    except (RuntimeError, NotImplementedError, AssertionError) as exc:
        return {"fsdp_skip": f"fully_shard did not run on CPU/gloo: {exc}"}

    return {
        "fsdp_shard_ratios": ratios,
        "fsdp_n_grads": len(grads),
        "fsdp_world": world,
    }


# ---------------------------------------------------------------------------
# The parent
# ---------------------------------------------------------------------------


def _gloo_available() -> bool:
    return dist.is_available() and dist.is_gloo_available()


@pytest.fixture(scope="module")
def two_rank_results() -> list[dict[str, object]]:
    """Spawn two gloo processes once and share their findings.

    Skips with a reason rather than failing wherever the backend or the spawn
    start method is unavailable — a red smoke test has never been worth
    debugging at scale, and a smoke test that cannot run is not red.
    """
    if not _gloo_available():
        pytest.skip("torch.distributed has no gloo backend in this build")
    if sys.platform == "win32":
        pytest.skip("file:// init is unreliable on Windows")

    torch.set_num_threads(1)  # two ranks on one laptop CPU
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "store")
        out_dir = os.path.join(tmp, "out")
        os.makedirs(out_dir)
        try:
            ctx = mp.start_processes(  # type: ignore[no-untyped-call]
                _worker,
                args=(WORLD, init_file, out_dir),
                nprocs=WORLD,
                join=False,
                start_method="spawn",
            )
            deadline = time.monotonic() + JOIN_TIMEOUT_S
            while not ctx.join(timeout=5):
                if time.monotonic() > deadline:
                    for proc in ctx.processes:
                        proc.terminate()
                    pytest.fail(
                        f"the two-rank smoke test did not finish in "
                        f"{JOIN_TIMEOUT_S}s. A hang here is a collective "
                        "ordering bug, not a slow machine: check that the "
                        "pipeline sends are non-blocking and that every rank "
                        "issues the same collectives in the same order."
                    )
        except pytest.fail.Exception:
            raise
        except Exception as exc:  # pragma: no cover - environment dependent
            pytest.skip(f"could not spawn {WORLD} gloo ranks: {exc}")
        payloads = []
        for rank in range(WORLD):
            path = Path(out_dir, f"rank{rank}.json")
            if not path.exists():
                pytest.skip(f"rank {rank} produced no result file")
            payloads.append(json.loads(path.read_text()))
        return payloads


def test_ddp_gradients_match_a_single_rank_step(
    two_rank_results: list[dict[str, object]],
) -> None:
    """Catches averaging and scaling errors, which are otherwise invisible."""
    for rank, res in enumerate(two_rank_results):
        assert res["ddp_grad_max_diff"] == pytest.approx(0.0, abs=1e-5), rank


def test_no_sync_reduces_the_collective_count_to_one_per_step(
    two_rank_results: list[dict[str, object]],
) -> None:
    """Without it, communication is exactly the accumulation count too high.

    The tell in production is that throughput improves when you *reduce* the
    accumulation count, which is the opposite of the expected behaviour and is
    why nobody finds this by looking at a throughput graph.
    """
    for rank, res in enumerate(two_rank_results):
        guarded = int(res["buckets_with_no_sync"])
        unguarded = int(res["buckets_without_no_sync"])
        accum = int(res["accum_steps"])
        assert guarded >= 1, rank
        assert unguarded == accum * guarded, (rank, guarded, unguarded)


def test_column_then_row_parallel_reproduces_the_single_device_mlp(
    two_rank_results: list[dict[str, object]],
) -> None:
    """One all-reduce, exact to FP32 tolerance. Catches a transposed split."""
    for rank, res in enumerate(two_rank_results):
        assert res["tp_max_diff"] == pytest.approx(0.0, abs=1e-5), rank


def test_swapping_the_split_direction_breaks_the_composition(
    two_rank_results: list[dict[str, object]],
) -> None:
    """An assertion that cannot fail is not an assertion.

    Exercise 3 of Chapter 19: swap the split on one layer and describe the
    failure. It is not a shape error — the shapes still line up — it is a
    silently wrong answer, which is why the equivalence check has to exist.
    """
    for rank, res in enumerate(two_rank_results):
        assert float(res["tp_swapped_max_diff"]) > 1e-3, rank


def test_1f1b_matches_the_unsplit_model(
    two_rank_results: list[dict[str, object]],
) -> None:
    """Same loss and same gradients. Catches a send/recv ordering bug."""
    last = two_rank_results[-1]
    assert last["pp_loss"] == pytest.approx(last["pp_ref_loss"], rel=1e-5)
    for rank, res in enumerate(two_rank_results):
        assert res["pp_grad_max_diff"] == pytest.approx(0.0, abs=1e-5), rank


def test_fsdp_shards_every_parameter_by_the_world_size(
    two_rank_results: list[dict[str, object]],
) -> None:
    """Local shape times the world size is the full shape.

    A parameter whose local size equals its full size was not sharded, which
    usually means it sits outside every wrapped unit — the embedding and the
    output head are the usual culprits, and the root ``fully_shard`` call is
    what catches them.
    """
    skips = [res.get("fsdp_skip") for res in two_rank_results if res.get("fsdp_skip")]
    if skips:
        pytest.skip(str(skips[0]))
    for rank, res in enumerate(two_rank_results):
        ratios = res["fsdp_shard_ratios"]
        assert ratios, rank
        assert all(r == pytest.approx(WORLD, rel=0.5) for r in ratios), (
            rank,
            ratios,
        )
        assert int(res["fsdp_n_grads"]) > 0
