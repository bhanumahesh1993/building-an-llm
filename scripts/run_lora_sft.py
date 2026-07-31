#!/usr/bin/env python3
"""Fine-tune with LoRA or QLoRA adapters instead of full weights.

Chapter 42 (Parameter-Efficient Fine-Tuning). This is the Chapter 27 fine-tune
with the adapter path wired in, driven by `configs/peft/lora.yaml` and
`configs/peft/qlora.yaml`.

    python scripts/run_lora_sft.py --config configs/peft/lora.yaml \\
        --base out/small/checkpoints/latest.pt
    python scripts/run_lora_sft.py --config configs/peft/qlora.yaml \\
        --base <7B checkpoint> --merge

QLoRA quantizes the frozen base to NF4 and trains adapters in bf16 on top of
it, which is what puts a 7B fine-tune on one consumer GPU. The base is read-
only in both paths, so the adapter is a few tens of megabytes and several of
them can share one loaded base at serving time.

`--report` prints the rank, target modules, trainable parameter count, adapter
size, and base fingerprint. Run it before shipping any adapter: an adapter
whose base fingerprint does not match the model it is loaded onto produces
fluent nonsense, and nothing in the loading path notices.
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
        prog="run_lora_sft.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "LoRA on the book's `small` model runs on a laptop. QLoRA at 7B "
            "needs one 24 GB consumer GPU and the `gpu` extra installed."
        ),
    )
    parser.add_argument("--config", type=str, default="configs/peft/lora.yaml")
    parser.add_argument("--base", type=str, default=None, help="base checkpoint")
    parser.add_argument("--data", type=str, default=None, help="JSONL of conversations")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--rank", type=int, default=None, help="LoRA rank r")
    parser.add_argument("--alpha", type=float, default=None, help="LoRA alpha")
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument(
        "--target-modules",
        dest="target_modules",
        nargs="*",
        default=None,
        help="submodule name suffixes to adapt, e.g. q_proj v_proj",
    )
    parser.add_argument(
        "--qlora",
        action="store_true",
        help="quantize the frozen base to NF4 before attaching adapters",
    )
    parser.add_argument("--max-steps", dest="max_steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--merge",
        action="store_true",
        help="fold the adapter into the base weights after training",
    )
    parser.add_argument(
        "--report",
        type=str,
        default=None,
        metavar="ADAPTER",
        help="print an adapter's rank, targets, size, and base fingerprint",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    lora = _common.require(
        "llmbook.posttrain.lora", what="attach and train low-rank adapters"
    )

    if args.report:
        print(lora.adapter_report(args.report))
        return 0

    cfg = _common.load_config(args.config)
    for key in (
        "base",
        "data",
        "out",
        "rank",
        "alpha",
        "dropout",
        "target_modules",
        "max_steps",
        "lr",
    ):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    cfg["seed"] = args.seed
    if args.qlora:
        cfg["qlora"] = True

    if cfg.get("qlora"):
        # NF4 quantization is a CUDA kernel in bitsandbytes. There is no CPU
        # path, so say that here rather than failing inside a dependency.
        _common.require_accelerator(min_gpus=1, why="QLoRA's NF4 quantized base")

    result = lora.run_sft(cfg, merge=args.merge, dry_run=args.dry_run)
    print(result if isinstance(result, str) else str(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
