#!/usr/bin/env python3
"""Direct preference optimization, and the five variants behind one switch.

Chapter 30 (Direct Preference Optimization). Configs live in `configs/dpo/`,
one file per variant, so an ablation is a config sweep rather than a code
change.

    python scripts/run_dpo.py --config configs/dpo/default.yaml \\
        --base out/sft-small/checkpoints/latest.pt
    python scripts/run_dpo.py --config configs/dpo/default.yaml --precompute
    python scripts/run_dpo.py --config configs/dpo/default.yaml --variant ipo

`--precompute` runs the reference model over the dataset once and caches its
log-probabilities, which removes the frozen copy from the training step. On a
single GPU that is the difference between the run fitting and not fitting.

Start by checking the log-2 assertion the chapter opens with: at
initialization the policy and the reference are the same model, every implicit
reward is zero, and the loss is exactly ln 2. If it is not, the masking is
wrong and nothing downstream is worth reading.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common

VARIANTS = ("dpo", "ipo", "cpo", "orpo", "simpo", "kto")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_dpo.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Fits on one consumer GPU with --precompute at the book's `small` "
            "size. Without it, expect two model copies in memory."
        ),
    )
    parser.add_argument("--config", type=str, default="configs/dpo/default.yaml")
    parser.add_argument(
        "--base", type=str, default=None, help="SFT checkpoint to start from"
    )
    parser.add_argument(
        "--ref",
        type=str,
        default=None,
        help="reference checkpoint; defaults to --base, which is the usual choice",
    )
    parser.add_argument("--data", type=str, default=None, help="JSONL of pairs")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument(
        "--variant",
        choices=VARIANTS,
        default=None,
        help="loss variant; default comes from the config",
    )
    parser.add_argument("--beta", type=float, default=None, help="KL strength")
    parser.add_argument(
        "--length-normalize",
        dest="length_normalize",
        action="store_true",
        default=None,
        help="divide sequence log-probs by length (SimPO does this by default)",
    )
    parser.add_argument("--max-steps", dest="max_steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--precompute",
        action="store_true",
        help="cache reference log-probs first, then train without the frozen copy",
    )
    parser.add_argument(
        "--check-init",
        action="store_true",
        help="assert the loss is ln 2 at initialization and exit",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    dpo = _common.require("llmbook.posttrain.dpo", what="compute the preference loss")
    cfg = _common.load_config(args.config)

    for key in (
        "base",
        "ref",
        "data",
        "out",
        "variant",
        "beta",
        "length_normalize",
        "max_steps",
        "lr",
    ):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    cfg["seed"] = args.seed

    if args.check_init:
        return int(dpo.check_initial_loss(cfg))

    result = dpo.run(cfg, precompute=args.precompute, dry_run=args.dry_run)
    print(result if isinstance(result, str) else str(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
