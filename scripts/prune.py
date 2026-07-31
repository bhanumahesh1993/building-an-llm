#!/usr/bin/env python3
"""Prune a checkpoint, recover it, and report all three numbers.

Chapter 40 (Pruning and Sparsity).

    python scripts/prune.py --config configs/prune/default.yaml \\
        --checkpoint out/small/checkpoints/latest.pt
    python scripts/prune.py --checkpoint out/small/latest.pt \\
        --structure depth --sparsity 0.25 --recover
    python scripts/prune.py --benchmark --pattern 2:4

The three-number reporting standard is the point of the chapter: quality
before pruning, quality immediately after, and quality after recovery. A
report that gives only the third number hides how much of the result came from
the recovery fine-tune, which is the part that costs compute and the part that
does not transfer to a different model.

Whether 2:4 semi-structured sparsity helps you at all is a hardware question.
`--benchmark --pattern 2:4` answers it on your card in about a minute; on
anything without sparse tensor-core support the answer is no.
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
        prog="prune.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Scoring and mask building run on CPU. Recovery is a fine-tune and "
            "wants whatever the original training run wanted."
        ),
    )
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--config", type=str, default="configs/prune/default.yaml")
    parser.add_argument(
        "--score",
        choices=["magnitude", "wanda", "sparsegpt"],
        default=None,
        help="importance criterion (default: from the config)",
    )
    parser.add_argument(
        "--structure",
        choices=["unstructured", "semi", "channel", "head", "depth"],
        default=None,
        help="what gets removed; only channel/head/depth change the shapes",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="2:4",
        help="semi-structured pattern, N:M (default: 2:4)",
    )
    parser.add_argument("--sparsity", type=float, default=None, help="fraction removed")
    parser.add_argument(
        "--calibration", type=str, default=None, help="data for activation-aware scores"
    )
    parser.add_argument(
        "--recover",
        action="store_true",
        help="run the distillation-based recovery stage after pruning",
    )
    parser.add_argument(
        "--recover-steps", dest="recover_steps", type=int, default=None
    )
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="microbenchmark the sparse pattern on this device and exit",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    prune = _common.require(
        "llmbook.optimize.prune", what="score, mask, and remove weights"
    )

    if args.benchmark:
        print(prune.benchmark_pattern(args.pattern, device=None))
        return 0

    if not args.checkpoint:
        raise SystemExit("--checkpoint is required unless --benchmark is given")

    cfg = _common.load_config(args.config)
    for key in ("score", "structure", "sparsity", "calibration", "out", "recover_steps"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    cfg["checkpoint"] = args.checkpoint
    cfg["pattern"] = args.pattern
    cfg["seed"] = args.seed

    result = prune.run(cfg, recover=args.recover, dry_run=args.dry_run)
    print(result if isinstance(result, str) else str(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
