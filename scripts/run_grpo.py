#!/usr/bin/env python3
"""GRPO: group-relative policy optimization against a verifiable reward.

Chapter 31 (Reasoning and GRPO). `configs/grpo/arith.yaml` runs on the book's
own `small` model and reaches on a laptop; `configs/grpo/gsm8k.yaml` assumes a
small instruct checkpoint and wants a GPU.

    python scripts/run_grpo.py --config configs/grpo/arith.yaml
    python scripts/run_grpo.py --config configs/grpo/gsm8k.yaml \\
        --policy out/sft-small/checkpoints/latest.pt
    python scripts/run_grpo.py --config configs/grpo/arith.yaml --pass-at-g

Run `--pass-at-g` first. It samples G completions per prompt with the current
policy and reports how often at least one is correct. If that number is at or
near zero, every group is dead, every advantage is masked, and the run will
train on nothing while producing a completely plausible-looking log.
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
        prog="run_grpo.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "The arith config runs on CPU. The gsm8k config needs a GPU for "
            "the rollout phase, which dominates the step time."
        ),
    )
    parser.add_argument("--config", type=str, default="configs/grpo/arith.yaml")
    parser.add_argument("--policy", type=str, default=None, help="starting checkpoint")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument(
        "--group-size",
        dest="group_size",
        type=int,
        default=None,
        help="completions sampled per prompt (G)",
    )
    parser.add_argument("--max-steps", dest="max_steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--kl-coef", dest="kl_coef", type=float, default=None)
    parser.add_argument("--clip-range", dest="clip_range", type=float, default=None)
    parser.add_argument(
        "--length-normalize",
        dest="length_normalize",
        action="store_true",
        default=None,
        help="divide the token-level objective by completion length",
    )
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--pass-at-g",
        dest="pass_at_g",
        action="store_true",
        help="measure the fraction of groups with at least one correct sample",
    )
    parser.add_argument(
        "--reward",
        type=str,
        default=None,
        help="reward module name under llmbook.posttrain.rewards",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    grpo = _common.require(
        "llmbook.posttrain.grpo", what="compute group-relative advantages"
    )
    cfg = _common.load_config(args.config)
    for key in (
        "policy",
        "out",
        "group_size",
        "max_steps",
        "lr",
        "kl_coef",
        "clip_range",
        "length_normalize",
        "temperature",
        "reward",
    ):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    cfg["seed"] = args.seed

    if args.pass_at_g:
        report = grpo.measure_pass_at_g(cfg)
        print(report if isinstance(report, str) else str(report))
        return 0

    result = grpo.run(cfg, dry_run=args.dry_run)
    print(result if isinstance(result, str) else str(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
