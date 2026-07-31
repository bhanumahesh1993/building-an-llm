#!/usr/bin/env python3
"""Assemble a release: weights, variants, evaluation, cards, licence.

Chapter 51 (Packaging and Publishing a Release). Everything the book has
produced converges into one directory.

    python scripts/release_package.py --checkpoint out/small/checkpoints/latest.pt \\
        --out artifacts/release/llmbook-small-v1
    python scripts/release_package.py --checkpoint out/small/latest.pt \\
        --variants bf16 int8 int4 --gguf
    python scripts/release_package.py --out artifacts/release/llmbook-small-v1 \\
        --cards-only

The directory this writes is what `scripts/check_release.py` gates. Build it,
gate it, and only then publish -- `--publish` is refused unless the gate has
passed against the same directory, because a release that fails its own gate
is the one failure mode this chapter exists to make impossible.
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
        prog="release_package.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Export and card generation run on CPU. Building and measuring the "
            "quantized variant matrix wants whatever hardware serves them."
        ),
    )
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument(
        "--out",
        type=str,
        default="artifacts/release",
        help="release directory (default: artifacts/release)",
    )
    parser.add_argument("--name", type=str, default=None, help="published model name")
    parser.add_argument("--version", type=str, default=None)
    parser.add_argument(
        "--variants",
        nargs="*",
        default=["bf16", "int8", "int4"],
        help="precision variants to build and measure",
    )
    parser.add_argument(
        "--gguf",
        action="store_true",
        help="also build the GGUF quantization matrix for llama.cpp consumers",
    )
    parser.add_argument(
        "--eval-report",
        dest="eval_report",
        type=str,
        default=None,
        help="evaluation report directory to embed; must carry a config hash",
    )
    parser.add_argument(
        "--safety-report",
        dest="safety_report",
        type=str,
        default=None,
        help="safety report from `make safety-eval`",
    )
    parser.add_argument(
        "--license-policy",
        dest="license_policy",
        type=str,
        default="configs/release/license_policy.yaml",
    )
    parser.add_argument(
        "--cards-only",
        dest="cards_only",
        action="store_true",
        help="regenerate the model and system cards in an existing directory",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="push to the Hub after the gate passes; needs HF_TOKEN in the environment",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    export = _common.require("llmbook.release.export", what="assemble the package")
    out = Path(args.out)

    if args.cards_only:
        model_card = _common.require("llmbook.release.model_card")
        print(model_card.regenerate(out))
        return 0

    if not args.checkpoint:
        raise SystemExit("--checkpoint is required unless --cards-only is given")

    result = export.build_release(
        checkpoint=Path(args.checkpoint),
        tokenizer=Path(args.tokenizer) if args.tokenizer else None,
        out=out,
        name=args.name,
        version=args.version,
        variants=list(args.variants),
        gguf=args.gguf,
        eval_report=Path(args.eval_report) if args.eval_report else None,
        safety_report=Path(args.safety_report) if args.safety_report else None,
        license_policy=args.license_policy,
        dry_run=args.dry_run,
    )
    print(result if isinstance(result, str) else str(result))

    if args.publish:
        check = _common.require("llmbook.release.check")
        findings = check.run_gate(out)
        if findings:
            print("\nrefusing to publish: the release gate found problems")
            for finding in findings:
                print(f"  * {finding}")
            return 1
        hub = _common.require("llmbook.release.hub_publish")
        print(hub.publish(out, dry_run=args.dry_run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
