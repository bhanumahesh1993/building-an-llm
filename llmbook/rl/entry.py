"""Config-driven entry points for ``scripts/run_rl_scale.py``.

Chapter 32 (Reinforcement Learning at Scale), the hands-on section.

The point of the exercise is not the reward curve. It is the time budget. So
these functions all end in a printable report rather than a checkpoint, and
every one of them runs on CPU with the deterministic rollout backend when no
engine is configured — because the measurement you most want, the phase
breakdown, is a property of the loop's shape and can be demonstrated without
a GPU even though its *values* cannot.

Five entries, matching the five things the script can be asked for:

* ``run(cfg)`` — the colocated loop.
* ``run_async(cfg)`` — the disaggregated one, with staleness reported.
* ``profile_steps(cfg, n_steps)`` — the per-phase breakdown and the
  generation share, which is the governing fact measured on your hardware.
* ``check_bitwise(cfg)`` — assert bitwise weight equality after a sync, on
  both the full and the delta path.
* ``measure_mismatch(cfg)`` — the per-token logprob delta distribution
  between the batch-invariant and batch-dependent paths.

Everything reads one flat config dict, which is what ``_common.load_config``
hands the scripts.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from llmbook.rl.async_loop import AsyncConfig, AsyncRLLoop, ColocatedLoop, Trajectory
from llmbook.rl.mismatch import compare_logprobs, is_weights
from llmbook.rl.rollout import (
    BackendUnavailable,
    Completion,
    DeterministicBackend,
    RolloutWorker,
    build_backend,
)
from llmbook.rl.weight_sync import (
    DeltaSync,
    FullCheckpointSync,
    InMemoryTransport,
    assert_synced,
)

Config = Mapping[str, Any]


def _seed(cfg: Config) -> int:
    return int(cfg.get("seed", 1337))


def _async_config(cfg: Config) -> AsyncConfig:
    rollout = dict(cfg.get("rollout", {}) or {})
    return AsyncConfig(
        train_batch=int(cfg.get("prompts_per_step", 8)),
        group_size=int(cfg.get("group_size", 4)),
        max_tokens=int(cfg.get("max_new_tokens", 32)),
        token_budget=(
            int(cfg["token_budget"]) if cfg.get("token_budget") else None
        ),
        sync_every=int(cfg.get("sync", 1) if str(cfg.get("sync", 1)).isdigit() else 1),
        max_staleness=int(cfg.get("max_staleness", 2)),
        steps=int(cfg.get("max_steps") or 4),
        producer_threads=int(rollout.get("workers", 2)),
    )


def _worker(cfg: Config, worker_id: str = "w0") -> RolloutWorker:
    """Build a worker from the config, degrading to the CPU backend.

    A configured engine that is not installed is a *skip*, not a crash: the
    chapter's laptop path is the mismatch tests and the sandbox, and those
    have to keep working on a machine with no vLLM.
    """
    engine = str(cfg.get("engine") or (cfg.get("rollout", {}) or {}).get("engine", "native"))
    if engine in ("native", "deterministic", ""):
        backend = DeterministicBackend(
            vocab_size=int(cfg.get("vocab_size", 64)),
            seed=_seed(cfg),
            stop_bias=float(cfg.get("stop_bias", 1.2)),
        )
        return RolloutWorker(backend, worker_id=worker_id)
    try:
        backend = build_backend(engine, model=str(cfg.get("policy") or ""))  # type: ignore[assignment]
    except BackendUnavailable:
        backend = DeterministicBackend(seed=_seed(cfg), stop_bias=1.2)
    return RolloutWorker(backend, worker_id=worker_id)


def _prompts(cfg: Config, n: int = 8) -> list[list[int]]:
    """Deterministic integer prompts, so a CPU demo is reproducible."""
    rng = torch.Generator().manual_seed(_seed(cfg))
    vocab = int(cfg.get("vocab_size", 64))
    return [
        torch.randint(1, vocab, (6,), generator=rng).tolist() for _ in range(n)
    ]


def _trainer(cfg: Config) -> tuple[Any, Any]:
    """A stand-in trainer: a parameter set and an update that perturbs it.

    Not a GRPO implementation — that is ``llmbook.posttrain.grpo``. This
    exists so the *systems* loop can be exercised end to end without a model,
    which is what makes the phase breakdown observable on a laptop.
    """
    gen = torch.Generator().manual_seed(_seed(cfg))
    state = {
        "layer.0.weight": torch.randn(16, 16, generator=gen),
        "layer.0.bias": torch.randn(16, generator=gen),
        "head.weight": torch.randn(8, 16, generator=gen),
    }

    def update(batch: Sequence[Trajectory]) -> dict[str, float]:
        rewards = [t.reward for t in batch]
        for name, tensor in state.items():
            state[name] = tensor + 1e-3 * torch.randn(
                tensor.shape, generator=gen
            )
        return {
            "mean_reward": sum(rewards) / len(rewards) if rewards else 0.0,
            "batch": float(len(batch)),
        }

    return state, update


def _reward(completion: Completion) -> float:
    """A deterministic stand-in reward with real spread across a group."""
    digest = hashlib.blake2b(
        bytes(str(completion.token_ids), "utf-8"), digest_size=2
    ).digest()
    return int.from_bytes(digest, "little") / 65535.0


def run(cfg: Config, dry_run: bool = False) -> str:
    """The colocated loop, instrumented by phase."""
    acfg = _async_config(cfg)
    if dry_run:
        return (
            "colocated GRPO loop (dry run)\n"
            f"  engine:        {cfg.get('engine', 'native')}\n"
            f"  group size:    {acfg.group_size}\n"
            f"  max tokens:    {acfg.max_tokens}\n"
            f"  steps:         {acfg.steps}\n"
            f"  partial:       {bool(cfg.get('partial_rollouts'))}\n"
            f"  sync interval: every {acfg.sync_every} step(s)"
        )
    state, update = _trainer(cfg)
    loop = ColocatedLoop(
        worker=_worker(cfg),
        prompts=_prompts(cfg, n=acfg.train_batch),
        score=_reward,
        update=update,
        state_dict_fn=lambda: state,
        config=acfg,
    )
    for _ in range(acfg.steps):
        loop.step()
    return loop.observer.phase_table(last=acfg.steps)


def run_async(cfg: Config, dry_run: bool = False) -> str:
    """The disaggregated loop, with the staleness report the trade needs."""
    acfg = _async_config(cfg)
    if dry_run:
        return (
            "disaggregated RL loop (dry run)\n"
            f"  rollout nodes:  {cfg.get('rollout_nodes', 1)}\n"
            f"  train nodes:    {cfg.get('train_nodes', 1)}\n"
            f"  max staleness:  {acfg.max_staleness}\n"
            f"  sync interval:  every {acfg.sync_every} step(s)\n"
            f"  queue size:     {acfg.queue_size}"
        )
    state, update = _trainer(cfg)
    workers = [
        _worker(cfg, worker_id=f"w{i}")
        for i in range(max(1, acfg.producer_threads))
    ]
    loop = AsyncRLLoop(
        workers=workers,
        prompts=_prompts(cfg, n=acfg.train_batch),
        score=_reward,
        update=update,
        state_dict_fn=lambda: state,
        config=acfg,
    )
    loop.run()
    report = loop.staleness_report()
    lines = [loop.observer.phase_table(last=acfg.steps), "", "staleness report:"]
    lines.extend(f"  {k:<20} {v:>10.3f}" for k, v in report.items())
    return "\n".join(lines)


def profile_steps(cfg: Config, n_steps: int = 5) -> str:
    """The per-phase breakdown. Run this before optimizing anything.

    Chapter 32's first debugging step, and its first common mistake: weeks
    spent on parallelism tuning while the trainer is a few percent of the
    step, so a 30% trainer improvement is a 1% run improvement.
    """
    local = dict(cfg)
    local["max_steps"] = n_steps
    return run(local)


def check_bitwise(cfg: Config) -> int:
    """Assert bitwise equality after a sync on both paths. 0 on success.

    Returns a process exit code rather than raising, because
    ``scripts/run_rl_scale.py --check-sync`` is a gate and a gate reports.
    """
    gen = torch.Generator().manual_seed(_seed(cfg))
    old = {
        "layer.0.weight": torch.randn(32, 32, generator=gen),
        "layer.0.bias": torch.randn(32, generator=gen),
        "frozen.weight": torch.randn(8, 8, generator=gen),
    }
    new = {k: v.clone() for k, v in old.items()}
    new["layer.0.weight"] = new["layer.0.weight"] + 1e-3
    new["layer.0.bias"] = torch.randn(32, generator=gen)

    failures: list[str] = []
    full = FullCheckpointSync(InMemoryTransport())
    full.push(new)
    try:
        assert_synced(new, full.pull())
    except RuntimeError as exc:
        failures.append(f"full: {exc}")

    for encoding in ("changed", "xor"):
        delta = DeltaSync(InMemoryTransport(), encoding=encoding)
        stats = delta.push(new, base_sd=old)
        try:
            rebuilt = delta.pull(old)
            delta.verify(new, rebuilt)
        except RuntimeError as exc:
            failures.append(f"delta:{encoding}: {exc}")
        else:
            print(
                f"delta:{encoding:<8} moved {stats.tensors_moved}/"
                f"{stats.tensors_total} tensors, {stats.bytes_moved:,} bytes"
            )
    if failures:
        for line in failures:
            print(f"WEIGHT DESYNC  {line}")
        return 1
    print("all sync paths bitwise equal (torch.equal, not allclose)")
    return 0


def measure_mismatch(cfg: Config) -> str:
    """The logprob delta between a batch-invariant and a batch-dependent path.

    Reproduces problem two without needing two inference engines installed:
    one backend scores a fixed batch with batch invariance on, another with it
    off, and the difference is the distribution you would measure between a
    trainer and a rollout engine on real hardware.
    """
    noise = float(cfg.get("logit_noise", 0.02))
    trainer = DeterministicBackend(vocab_size=64, seed=_seed(cfg))
    rollout = DeterministicBackend(
        vocab_size=64,
        seed=_seed(cfg),
        batch_invariant=False,
        logit_noise=noise,
    )
    prompts = _prompts(cfg, n=8)
    sequences = [p + [(i * 7 + j) % 64 for j in range(1, 17)] for i, p in enumerate(prompts)]
    n_prompt = [len(p) for p in prompts]
    train_lp = torch.tensor(trainer.score(sequences, n_prompt))  # (B, T)
    rollout_lp = torch.tensor(rollout.score(sequences, n_prompt))  # (B, T)
    delta = compare_logprobs(train_lp, rollout_lp)
    weights = is_weights(train_lp, rollout_lp)  # (B, T)
    return "\n".join(
        [
            f"train/rollout logprob delta over {delta.n_tokens} tokens",
            f"  mean |Δ|      {delta.mean_abs:.5f} nats",
            f"  median |Δ|    {delta.median_abs:.5f}",
            f"  p95 |Δ|       {delta.p95_abs:.5f}",
            f"  p99 |Δ|       {delta.p99_abs:.5f}   <- read this one",
            f"  max |Δ|       {delta.max_abs:.5f}",
            f"  signed mean   {delta.mean_signed:+.5f}  (this is what compounds)",
            "",
            f"importance weights: mean {weights.mean():.4f}, "
            f"max {weights.max():.4f}, "
            f"clipped {(weights >= 2.0).float().mean():.1%} of tokens",
        ]
    )
