#!/usr/bin/env python3
"""Reinforcement learning as a system: rollout fleet, weight sync, telemetry.

Chapter 32 (Reinforcement Learning at Scale).

    python scripts/run_rl_scale.py --config configs/grpo/gsm8k.yaml --colocated
    python scripts/run_rl_scale.py --config configs/grpo/gsm8k.yaml --async \\
        --rollout-nodes 1 --train-nodes 1
    python scripts/run_rl_scale.py --config configs/grpo/arith.yaml --profile

Start with `--profile`. It runs a handful of steps with the phase timers on
and prints where the wall clock actually goes: rollout, reward, weight sync,
or the optimizer. On most first configurations the answer is rollout by an
order of magnitude, and every tuning decision after that follows from it.

The measurement worth trusting least is the one nobody takes: `--check-sync`
asserts bitwise equality between the trainer's weights and the rollout
engine's after a sync. A silent divergence there produces a policy gradient
computed against a policy that did not generate the data, and the reward curve
still goes up for a while.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_rl_scale.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Colocated mode needs one GPU. Disaggregated mode needs two nodes "
            "and a reachable rollout endpoint."
        ),
    )
    parser.add_argument("--config", type=str, default="configs/grpo/gsm8k.yaml")
    parser.add_argument("--policy", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--colocated",
        action="store_true",
        help="trainer and rollout engine share the same devices (default)",
    )
    mode.add_argument(
        "--async",
        dest="asynchronous",
        action="store_true",
        help="disaggregated: rollout fleet and trainer on separate nodes",
    )
    parser.add_argument(
        "--engine",
        choices=["vllm", "sglang", "native"],
        default="native",
        help="rollout backend; native is the repo's own engine",
    )
    parser.add_argument("--rollout-nodes", dest="rollout_nodes", type=int, default=1)
    parser.add_argument("--train-nodes", dest="train_nodes", type=int, default=1)
    parser.add_argument(
        "--sync",
        choices=["full", "delta"],
        default="full",
        help="weight transport: whole state dict, or changed tensors only",
    )
    parser.add_argument(
        "--max-staleness",
        dest="max_staleness",
        type=int,
        default=1,
        help="optimizer steps a rollout may lag behind the trainer",
    )
    parser.add_argument(
        "--partial-rollouts",
        dest="partial_rollouts",
        action="store_true",
        help="cache and resume truncated generations instead of discarding them",
    )
    parser.add_argument("--max-steps", dest="max_steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--profile",
        action="store_true",
        help="run a few steps with phase timers and print the breakdown",
    )
    parser.add_argument(
        "--check-sync",
        dest="check_sync",
        action="store_true",
        help="assert bitwise equality of trainer and rollout weights after a sync",
    )
    parser.add_argument(
        "--check-mismatch",
        dest="check_mismatch",
        action="store_true",
        help="measure train/rollout logprob divergence on a fixed batch",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    rl = _common.require("llmbook.rl", what="run the rollout fleet and weight sync")
    cfg = _common.load_config(args.config)
    cfg.update(
        {
            "policy": args.policy,
            "out": args.out,
            "engine": args.engine,
            "rollout_nodes": args.rollout_nodes,
            "train_nodes": args.train_nodes,
            "sync": args.sync,
            "max_staleness": args.max_staleness,
            "partial_rollouts": args.partial_rollouts,
            "max_steps": args.max_steps,
            "seed": args.seed,
            "mode": "async" if args.asynchronous else "colocated",
        }
    )

    if args.check_sync:
        return int(rl.weight_sync.check_bitwise(cfg))
    if args.check_mismatch:
        report = rl.mismatch.measure(cfg)
        print(report if isinstance(report, str) else str(report))
        return 0
    if args.profile:
        report = rl.observability.profile_steps(cfg, n_steps=5)
        print(report if isinstance(report, str) else str(report))
        return 0

    if args.asynchronous:
        result = rl.async_loop.run(cfg, dry_run=args.dry_run)
    else:
        result = rl.run(cfg, dry_run=args.dry_run)
    print(result if isinstance(result, str) else str(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
