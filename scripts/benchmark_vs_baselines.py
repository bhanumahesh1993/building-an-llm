#!/usr/bin/env python3
"""Compare this model against baselines under one frozen configuration.

Chapter 25 (Benchmarking Against Baselines).

    python scripts/benchmark_vs_baselines.py --config configs/eval/default.yaml \\
        --checkpoint out/small/checkpoints/latest.pt \\
        --baselines gpt2 pythia-160m
    python scripts/benchmark_vs_baselines.py --config configs/eval/default.yaml \\
        --print-hash

The rule the chapter enforces and this script implements: baselines are models
you run yourself under the same configuration, not numbers you copy from a
paper. Copied numbers were produced under a different prompt format, a
different few-shot count, and often a different scoring mode, and the
difference between those choices is larger than most of the gaps people report.

The eval-config hash is what makes that enforceable. Every run stamps it into
the report, and a comparison whose rows carry different hashes is refused
rather than rendered.

The report also refuses to claim an improvement that falls inside its own
bootstrap interval. A result you cannot distinguish from noise is not a
result, and the honest way to publish it is as an overlap.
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
        prog="benchmark_vs_baselines.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Running published baselines downloads weights, so this command "
            "needs network access and enough memory for the largest baseline."
        ),
    )
    parser.add_argument("--config", type=str, default="configs/eval/default.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="your model")
    parser.add_argument(
        "--baselines",
        nargs="*",
        default=None,
        help="baseline model identifiers to run under the same config",
    )
    parser.add_argument(
        "--tasks", nargs="*", default=None, help="task subset; default is the config's"
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
        help="bootstrap resamples for the confidence intervals (default: 1000)",
    )
    parser.add_argument(
        "--paired",
        action="store_true",
        help="use the paired test, which is tighter when the item sets match",
    )
    parser.add_argument(
        "--contamination",
        action="store_true",
        help="add the contamination column from the corpus manifest",
    )
    parser.add_argument("--out", type=str, default=None, help="report directory")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--print-hash",
        dest="print_hash",
        action="store_true",
        help="print the frozen eval-config hash and exit",
    )
    parser.add_argument(
        "--allow-config-mismatch",
        dest="allow_mismatch",
        action="store_true",
        help="do not refuse rows whose eval-config hash differs (not recommended)",
    )
    args = parser.parse_args(argv)

    if args.print_hash:
        eval_config = _common.require("llmbook.eval.eval_config")
        print(eval_config.EvalConfig.from_yaml(args.config).hash())
        return 0

    baselines = _common.require(
        "llmbook.eval.baselines", what="run published models under this config"
    )
    cfg = _common.load_config(args.config)
    if args.checkpoint:
        cfg["checkpoint"] = args.checkpoint
    if args.tasks:
        cfg["tasks"] = list(args.tasks)
    cfg["seed"] = args.seed

    result = baselines.compare(
        cfg,
        baselines=args.baselines,
        bootstrap=args.bootstrap,
        paired=args.paired,
        contamination=args.contamination,
        out=Path(args.out) if args.out else None,
        enforce_identical_config=not args.allow_mismatch,
    )
    print(result if isinstance(result, str) else str(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
