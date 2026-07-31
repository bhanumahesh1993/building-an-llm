#!/usr/bin/env python3
"""PPO against a learned reward model: the four-model RLHF loop.

Chapter 29 (Reward Modeling and PPO). The reward model is trained by
`llmbook.posttrain.reward_model`; evaluate it before you start the RL run,
because a proxy you have not measured is a proxy you will optimize into the
ground.

    python scripts/run_ppo.py --reward-model out/rm/latest.pt \\
        --policy out/sft-small/checkpoints/latest.pt
    python scripts/run_ppo.py --train-reward-model --config configs/prefs/default.yaml

Four copies of the model live in memory at once: policy, reference, reward,
and value. That count is the number every remaining chapter of Part II argues
against, and it is why this script refuses to start below the cloud track
unless you pass `--tiny`, which runs the whole loop at a size that proves the
plumbing and nothing else.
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
        prog="run_ppo.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Needs the cloud track: four model copies plus rollouts. --tiny "
            "runs the same loop at CPU scale to exercise the plumbing."
        ),
    )
    parser.add_argument("--config", type=str, default="configs/prefs/default.yaml")
    parser.add_argument("--policy", type=str, default=None, help="SFT checkpoint")
    parser.add_argument("--reward-model", dest="reward_model", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument(
        "--train-reward-model",
        dest="train_rm",
        action="store_true",
        help="train and evaluate the reward model, then stop",
    )
    parser.add_argument("--kl-coef", dest="kl_coef", type=float, default=0.05)
    parser.add_argument("--clip-range", dest="clip_range", type=float, default=0.2)
    parser.add_argument("--gae-lambda", dest="gae_lambda", type=float, default=0.95)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--rollout-batch", dest="rollout_batch", type=int, default=64)
    parser.add_argument("--max-steps", dest="max_steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--tiny",
        action="store_true",
        help="run the loop at CPU scale to check the wiring, not the result",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    rm = _common.require(
        "llmbook.posttrain.reward_model", what="score responses and run PPO"
    )
    cfg = _common.load_config(args.config)
    cfg.update(
        {
            "policy": args.policy,
            "reward_model": args.reward_model,
            "out": args.out,
            "kl_coef": args.kl_coef,
            "clip_range": args.clip_range,
            "gae_lambda": args.gae_lambda,
            "gamma": args.gamma,
            "rollout_batch": args.rollout_batch,
            "max_steps": args.max_steps,
            "seed": args.seed,
            "tiny": args.tiny,
        }
    )

    if args.train_rm:
        report = rm.train_and_evaluate(cfg)
        print(report if isinstance(report, str) else str(report))
        return 0

    if not args.tiny:
        _common.require_accelerator(
            min_gpus=1,
            why="PPO with a policy, reference, reward, and value model",
        )
    result = rm.run_ppo(cfg, dry_run=args.dry_run)
    print(result if isinstance(result, str) else str(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
