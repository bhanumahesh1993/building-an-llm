#!/usr/bin/env python3
"""Quantize a checkpoint and report what it cost you.

Chapter 38 (Quantization).

    python scripts/quantize.py --checkpoint out/small/checkpoints/latest.pt \\
        --method awq --bits 4 --group-size 128
    python scripts/quantize.py --checkpoint out/small/latest.pt --method rtn --bits 8
    python scripts/quantize.py --report artifacts/quant/small-int4

Every run writes `quant_report.json` beside the quantized weights, recording
the method, the bit width, the group size, the calibration corpus and its
seed, the per-layer reconstruction errors, and the hash of the evaluation
config the accuracy numbers were produced under. A quantized model shipped
without that file is a model whose accuracy claim cannot be checked.

The one thing worth trying beyond the defaults is sweeping group size on your
own model. The right value is model-specific -- it trades the extra scale
parameters against the dynamic range each group has to cover -- and the sweep
takes minutes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common

METHODS = ("rtn", "gptq", "awq", "smoothquant", "nf4")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="quantize.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "RTN and the reporting path run on CPU. GPTQ and AWQ need "
            "calibration forward passes and are slow without a GPU."
        ),
    )
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--config", type=str, default=None, help="quantization YAML")
    parser.add_argument("--method", choices=METHODS, default="rtn")
    parser.add_argument("--bits", type=int, choices=[2, 3, 4, 8], default=4)
    parser.add_argument(
        "--group-size",
        dest="group_size",
        type=int,
        default=128,
        help="weights sharing one scale; -1 for per-channel (default: 128)",
    )
    parser.add_argument(
        "--symmetric",
        action="store_true",
        help="symmetric quantization; asymmetric is the default and usually better",
    )
    parser.add_argument(
        "--calibration",
        type=str,
        default=None,
        help="JSONL or shard directory used for activation statistics",
    )
    parser.add_argument(
        "--calibration-samples",
        dest="calibration_samples",
        type=int,
        default=128,
        help="sequences drawn for calibration (default: 128)",
    )
    parser.add_argument(
        "--skip-layers",
        dest="skip_layers",
        nargs="*",
        default=["lm_head"],
        help="modules left in full precision (default: lm_head)",
    )
    parser.add_argument("--out", type=str, default=None, help="output directory")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="score the quantized model and add accuracy to the report",
    )
    parser.add_argument(
        "--sweep-group-size",
        dest="sweep",
        nargs="*",
        type=int,
        default=None,
        help="quantize at several group sizes and print the trade table",
    )
    parser.add_argument(
        "--report",
        type=str,
        default=None,
        metavar="DIR",
        help="render the accuracy/size/latency table from an existing quant_report",
    )
    args = parser.parse_args(argv)

    quantize = _common.require(
        "llmbook.optimize.quantize", what="build the quantized weights"
    )

    if args.report:
        print(quantize.render_report(Path(args.report)))
        return 0

    if not args.checkpoint:
        raise SystemExit("--checkpoint is required unless --report is given")

    cfg = _common.load_config(args.config) if args.config else {}
    cfg.update(
        {
            "checkpoint": args.checkpoint,
            "method": args.method,
            "bits": args.bits,
            "group_size": args.group_size,
            "symmetric": args.symmetric,
            "calibration": args.calibration,
            "calibration_samples": args.calibration_samples,
            "skip_layers": list(args.skip_layers),
            "out": args.out,
            "seed": args.seed,
        }
    )

    if args.sweep is not None:
        sizes = args.sweep or [32, 64, 128, 256, -1]
        print(quantize.sweep_group_size(cfg, sizes))
        return 0

    result = quantize.run(cfg, evaluate=args.evaluate)
    print(result if isinstance(result, str) else str(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
