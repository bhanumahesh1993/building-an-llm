#!/usr/bin/env python3
"""Supervised fine-tuning: turn a base model into an assistant.

Chapter 27 (Supervised Fine-Tuning), using the chat templates in
`configs/chat/` and the mixture weights in `configs/sft/small.yaml`.

    python scripts/run_sft.py --config configs/sft/small.yaml \\
        --base out/small/checkpoints/latest.pt
    python scripts/run_sft.py --config configs/sft/small.yaml --print-mask 3
    python scripts/run_sft.py --config configs/sft/small.yaml --dry-run

The highest-value flag here is `--print-mask`, which dumps a rendered example
token by token with its loss weight beside it. Run it on your own data before
your first fine-tune: a template that trains on the user's turn as well as the
assistant's produces a model that completes prompts instead of answering them,
and the loss curve looks completely normal while it happens.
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
        prog="run_sft.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "The `small` config fine-tunes on CPU in tens of minutes and on one "
            "consumer GPU in a few. Larger bases need the cloud track."
        ),
    )
    parser.add_argument(
        "--config", type=str, default="configs/sft/small.yaml", help="SFT config"
    )
    parser.add_argument("--base", type=str, default=None, help="base checkpoint")
    parser.add_argument("--data", type=str, default=None, help="JSONL of conversations")
    parser.add_argument("--out", type=str, default=None, help="run directory")
    parser.add_argument(
        "--template",
        type=str,
        default=None,
        help="chat template name under configs/chat/ (default: from the config)",
    )
    parser.add_argument("--max-steps", dest="max_steps", type=int, default=None)
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--print-mask",
        nargs="?",
        const="0",
        default=None,
        metavar="INDEX_OR_FILE",
        help="dump one rendered example token by token with its loss weight",
    )
    parser.add_argument(
        "--eval-forgetting",
        action="store_true",
        help="run the base-capability suite before and after, and print the delta",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="render and pack the data, report the token budget, and stop",
    )
    args = parser.parse_args(argv)

    sft = _common.require("llmbook.posttrain.sft", what="render, mask, and pack chats")
    cfg = _common.load_config(args.config)

    if args.print_mask is not None:
        return int(sft.print_mask(args.print_mask, config=cfg, template=args.template))

    overrides = {
        k: v
        for k, v in {
            "base": args.base,
            "data": args.data,
            "out": args.out,
            "template": args.template,
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
        }.items()
        if v is not None
    }
    cfg.update(overrides)

    result = sft.run(cfg, dry_run=args.dry_run, eval_forgetting=args.eval_forgetting)
    print(result if isinstance(result, str) else str(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
