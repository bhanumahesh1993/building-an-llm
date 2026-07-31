#!/usr/bin/env python3
"""Train a byte-level BPE tokenizer and report what it costs you.

Chapter 7 (Tokenization from Scratch), with the corpus plumbing from
Chapter 6.

    python scripts/train_tokenizer.py --demo
    python scripts/train_tokenizer.py --input data/interim/corpus.jsonl \\
        --vocab-size 32000 --out data/tokenizers/corpus-32k.json

The report at the end is the part worth reading. Fertility - tokens per
whitespace word - is what converts vocabulary choices into training cost: a
tokenizer with fertility 1.6 on your corpus needs 60% more compute than one
with 1.0 to see the same text. It is measured on English, on code, and on
non-English text separately, because a vocabulary trained on English prose is
usually catastrophic on the other two and the single-number average hides it.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llmbook.data.extract import iter_jsonl
from llmbook.tokenizer.bpe import BPETokenizer, TokenizerConfig

# Held-out probes. Small on purpose: fertility is a ratio, and a paragraph is
# enough to measure it stably.
SAMPLES: dict[str, str] = {
    "english": (
        "The lighthouse keeper counted seventeen ships before the fog came "
        "in, and wrote each name in the ledger the way her father had "
        "taught her. Nothing about the work had changed in forty years "
        "except the lamp, which no longer burned oil."
    ),
    "code": (
        "def rotate(xs: list[int], k: int) -> list[int]:\n"
        "    if not xs:\n"
        "        return []\n"
        "    k %= len(xs)\n"
        "    return xs[-k:] + xs[:-k]\n"
    ),
    "multilingual": (
        "Der Leuchtturmwarter zahlte siebzehn Schiffe. "
        "El farero conto diecisiete barcos antes de la niebla. "
        "Le gardien du phare a compte dix-sept navires."
    ),
}

DEMO_TEXT = (
    "The lighthouse keeper counted seventeen ships before the fog came in. "
    "She wrote each name in the ledger, one line at a time. "
    "Marta built her first radio from a kit her uncle sent from Lisbon. "
    "It took her a week to solder the board and another week to understand "
    "why it hummed. Every Thursday the market filled the square with crates "
    "of winter apples, and the vendors argued about prices in the morning "
    "and shared coffee by noon. He learned to bake bread the year the "
    "factory closed: flour, water, salt, time. The first twelve loaves were "
    "bricks and the thirteenth was bread.\n"
)


def read_texts(path: Path, sample_bytes: int | None = None) -> Iterator[str]:
    """Yield training text from a jsonl file, a text file, or a directory."""
    files = (
        sorted(p for p in path.rglob("*") if p.suffix in (".jsonl", ".json", ".txt"))
        if path.is_dir()
        else [path]
    )
    used = 0
    for f in files:
        if f.suffix in (".jsonl", ".json"):
            for rec in iter_jsonl(f):
                text = str(rec.get("text", "") or "")
                if not text:
                    continue
                used += len(text.encode("utf-8"))
                yield text
                if sample_bytes and used >= sample_bytes:
                    return
        else:
            text = f.read_text(errors="replace")
            used += len(text.encode("utf-8"))
            yield text
            if sample_bytes and used >= sample_bytes:
                return


def report(tok: BPETokenizer, samples: dict[str, str]) -> str:
    """The Ch7 fertility and compression table."""
    rows = tok.compression_report(samples)
    lines = [
        f"{'sample':<14}{'tokens':>8}{'fertility':>11}{'bytes/token':>13}",
        "-" * 46,
    ]
    for name, vals in rows.items():
        lines.append(
            f"{name:<14}{int(vals['n_tokens']):>8}"
            f"{vals['fertility']:>11.3f}{vals['bytes_per_token']:>13.3f}"
        )
    lines.append("-" * 46)
    lines.append(
        "fertility is tokens per whitespace word; bytes/token is the raw "
        "compression ratio."
    )
    worst = max(rows, key=lambda k: rows[k]["fertility"])
    lines.append(
        f"worst sample: {worst} at {rows[worst]['fertility']:.3f} tokens/word "
        f"({rows[worst]['fertility'] / max(rows['english']['fertility'], 1e-9):.2f}x "
        "the English cost)"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", type=str, default=None)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument(
        "--special-tokens",
        type=str,
        nargs="*",
        default=["<|endoftext|>"],
    )
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument(
        "--sample-bytes",
        type=int,
        default=None,
        help="stop reading after this many bytes; BPE training is O(merges x corpus)",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="train a small tokenizer on synthetic text in a temp dir",
    )
    args = parser.parse_args(argv)

    if args.demo:
        tmp = Path(tempfile.mkdtemp(prefix="llmbook-tok-demo-"))
        src = tmp / "demo.txt"
        src.write_text(DEMO_TEXT * 40)
        input_path: Path = src
        vocab_size = 512
        out_path: Path | None = tmp / "demo-tokenizer.json"
        sample_bytes = args.sample_bytes
    else:
        if not args.input:
            parser.error("--input is required unless --demo is given")
        input_path = Path(args.input)
        vocab_size = args.vocab_size
        out_path = Path(args.out) if args.out else None
        sample_bytes = args.sample_bytes

    if not input_path.exists():
        print(f"input not found: {input_path}", file=sys.stderr)
        return 2

    cfg = TokenizerConfig(
        vocab_size=vocab_size, special_tokens=list(args.special_tokens)
    )
    tok = BPETokenizer(cfg)
    t0 = time.time()
    texts = list(read_texts(input_path, sample_bytes))
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    print(f"training on {len(texts)} texts, {n_bytes} bytes, target vocab {vocab_size}")
    tok.train_from_texts(texts, verbose=args.verbose)
    print(
        f"learned {tok.n_merges} merges in {time.time() - t0:.2f}s; "
        f"vocab_size={tok.vocab_size} "
        f"(specials: {', '.join(tok.special_tokens) or 'none'})"
    )

    probes = dict(SAMPLES)
    probes["corpus_head"] = "".join(texts)[:1000]
    print()
    print(report(tok, probes))

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tok.save(out_path)
        print(f"\nsaved to {out_path}")
        # Round-trip check. A tokenizer that cannot decode what it encoded is
        # worse than no tokenizer, and it fails silently at generation time.
        reloaded = BPETokenizer.load(out_path)
        probe = probes["corpus_head"] or DEMO_TEXT
        assert reloaded.decode(reloaded.encode_ordinary(probe)) == probe
        print("round-trip check: decode(encode(x)) == x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
