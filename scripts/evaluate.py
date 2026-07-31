#!/usr/bin/env python3
"""Run the evaluation harness and write records plus a report.

Chapter 24 (Building an Evaluation Harness), with the perplexity path from
Chapter 23 and the contamination adapter over Chapter 6's dedup machinery.

    python scripts/evaluate.py --config configs/eval/default.yaml \\
        --checkpoint out/small/checkpoints/latest.pt
    python scripts/evaluate.py --config configs/eval/mmlu_ll_5shot.yaml
    python scripts/evaluate.py --perplexity --shards data/shards/fineweb-edu
    python scripts/evaluate.py --config configs/eval/default.yaml --sensitivity

Every run writes per-item records, not just aggregates. The aggregate is what
goes in the table; the records are what let you answer "which questions did it
get wrong" without re-running anything, and they are the evidence a model
card's evaluation section points at.

`--sensitivity` runs the same task under five prompt templates and reports the
spread. A model whose score moves five points across paraphrases has a score
with a five-point error bar, whatever the headline number says.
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
        prog="evaluate.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Log-likelihood scoring runs on CPU for the book's own models. "
            "Generative tasks sample, so they want a GPU for anything larger."
        ),
    )
    parser.add_argument("--config", type=str, default="configs/eval/default.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="model to score")
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="task names to run; default is the config's task list",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="score only the first N items per task (for smoke tests)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="report directory; defaults to artifacts/eval/<config hash>",
    )
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--perplexity",
        action="store_true",
        help="run the sliding-window perplexity evaluator instead of the harness",
    )
    parser.add_argument("--shards", type=str, default=None, help="validation shards")
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="sliding-window stride for perplexity; smaller is tighter and slower",
    )
    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="run each task under five prompt templates and report the spread",
    )
    parser.add_argument(
        "--contamination",
        action="store_true",
        help="also report n-gram overlap between each eval set and the corpus",
    )
    parser.add_argument(
        "--print-hash",
        dest="print_hash",
        action="store_true",
        help="print the frozen eval-config hash and exit",
    )
    args = parser.parse_args(argv)

    if args.print_hash:
        eval_config = _common.require("llmbook.eval.eval_config")
        print(eval_config.EvalConfig.from_yaml(args.config).hash())
        return 0

    if args.perplexity:
        perplexity = _common.require(
            "llmbook.eval.perplexity", what="score held-out text"
        )
        if not args.shards:
            raise SystemExit("--perplexity needs --shards pointing at validation data")
        result = perplexity.evaluate_shards(
            checkpoint=args.checkpoint,
            shards=Path(args.shards),
            stride=args.stride,
        )
        print(result if isinstance(result, str) else str(result))
        return 0

    harness = _common.require("llmbook.eval.harness", what="run scored tasks")
    cfg = _common.load_config(args.config)
    if args.checkpoint:
        cfg["checkpoint"] = args.checkpoint
    if args.tasks:
        cfg["tasks"] = list(args.tasks)
    cfg["limit"] = args.limit
    cfg["seed"] = args.seed

    out = Path(args.out) if args.out else None
    if args.sensitivity:
        result = harness.run_sensitivity(cfg, out=out)
    else:
        result = harness.run(cfg, out=out, contamination=args.contamination)
    print(result if isinstance(result, str) else str(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
