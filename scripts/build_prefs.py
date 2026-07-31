#!/usr/bin/env python3
"""Generate, label, and audit preference pairs.

Chapter 28 (Preference Data). Three subcommands, in the order you use them:

    python scripts/build_prefs.py generate --policy out/sft-small/latest.pt \\
        --prompts data/prompts.jsonl --out data/prefs/raw.jsonl
    python scripts/build_prefs.py label --input data/prefs/raw.jsonl \\
        --guidelines configs/prefs/default.yaml --out data/prefs/labelled.jsonl
    python scripts/build_prefs.py audit --input data/prefs/labelled.jsonl

The audit is the highest-value command in the chapter and takes about ten
seconds. Run it on any JSONL of pairs, including a public dataset you have
downloaded, and read the output before you train anything on it. It reports
the length bias, the shortcut correlations, the annotator agreement, and the
ceiling that agreement puts on any reward model you fit to the data.

`label` always samples both orders of every pair. A judge that prefers
whichever response it sees second is a judge measuring position, and without
the control you cannot tell the difference from a judge measuring quality.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_prefs.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="`audit` runs on CPU in seconds. `generate` samples, so it wants a GPU.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="sample on-policy responses to prompts")
    gen.add_argument("--policy", type=str, required=True)
    gen.add_argument("--prompts", type=str, required=True)
    gen.add_argument("--out", type=str, required=True)
    gen.add_argument("--n", type=int, default=2, help="responses per prompt")
    gen.add_argument("--temperature", type=float, default=1.0)
    gen.add_argument("--max-new-tokens", dest="max_new_tokens", type=int, default=256)
    gen.add_argument("--seed", type=int, default=1337)

    lab = sub.add_parser("label", help="turn responses into pairs with a judge")
    lab.add_argument("--input", type=str, required=True)
    lab.add_argument("--out", type=str, required=True)
    lab.add_argument(
        "--guidelines",
        type=str,
        default="configs/prefs/default.yaml",
        help="versioned guideline file; its hash is stamped into every pair",
    )
    lab.add_argument(
        "--judge",
        type=str,
        default=None,
        help="judge model identifier; omit for the local checkpoint judge",
    )
    lab.add_argument(
        "--no-both-orders",
        dest="both_orders",
        action="store_false",
        help="skip the position control (not recommended; see the docstring)",
    )
    lab.add_argument("--seed", type=int, default=1337)

    aud = sub.add_parser("audit", help="diagnose a pair dataset before training on it")
    aud.add_argument("--input", type=str, required=True)
    aud.add_argument("--out", type=str, default=None, help="write the block here")
    aud.add_argument(
        "--balance-length",
        dest="balance_length",
        action="store_true",
        help="also emit a length-balanced subset alongside the report",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prefdata = _common.require(
        "llmbook.posttrain.prefdata", what="build and audit preference pairs"
    )

    if args.command == "generate":
        result = prefdata.generate(
            policy=args.policy,
            prompts=Path(args.prompts),
            out=Path(args.out),
            n=args.n,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
        )
    elif args.command == "label":
        result = prefdata.label(
            source=Path(args.input),
            out=Path(args.out),
            guidelines=args.guidelines,
            judge=args.judge,
            both_orders=args.both_orders,
            seed=args.seed,
        )
    else:
        result = prefdata.audit(
            source=Path(args.input),
            out=Path(args.out) if args.out else None,
            balance_length=args.balance_length,
        )

    print(result if isinstance(result, str) else str(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
