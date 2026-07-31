#!/usr/bin/env python3
"""Build a token corpus: extract, filter, dedup, tokenize, shard.

Chapter 6 (Building the Data Pipeline).

This is the whole pipeline as one command. It runs on a laptop with no
network, and ``--demo`` synthesizes a small corpus so the book can print real
output instead of a plausible-looking transcript.

    python scripts/prepare_data.py --demo
    python scripts/prepare_data.py --config configs/data/tinystories.yaml \\
        --input data/raw/stories.jsonl --out-dir data/shards/tinystories \\
        --tokenizer data/tokenizers/tinystories-4k.json

The stage order is the point: extract is cheap per document, filters are
cheap and shrink the input, dedup is expensive and should only see survivors,
and tokenization is the most expensive of all and runs last on the smallest
set.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llmbook.data.dedup import DedupStats, dedup_report, deduplicate
from llmbook.data.extract import (
    Document,
    ProvenanceManifest,
    extract_text,
    iter_jsonl,
    write_manifest,
)
from llmbook.data.filters import (
    EndsWithPunctuationFilter,
    FilterPipeline,
    LanguageFilter,
    LengthFilter,
    MeanWordLengthFilter,
    RepetitionFilter,
    StopwordFilter,
    SymbolRatioFilter,
)
from llmbook.data.shard import ShardReader, write_shards
from llmbook.tokenizer.bpe import BPETokenizer, TokenizerConfig
from llmbook.utils.config import load_yaml

DEMO_STORIES = [
    "The lighthouse keeper counted seventeen ships before the fog came in. "
    "She wrote each name in the ledger, one line at a time, the way her "
    "father had taught her when the lamp still burned oil. The fog took the "
    "harbour first and then the breakwater and then the ships themselves.",
    "Marta built her first radio from a kit her uncle sent from Lisbon. It "
    "took her a week to solder the board and another week to understand why "
    "it hummed. The answer was a ground loop, and finding it taught her more "
    "than the kit did.",
    "Every Thursday the market filled the square with crates of winter "
    "apples. The vendors argued about prices in the morning and shared "
    "coffee by noon. Nobody who grew up there could smell cinnamon without "
    "thinking of cold hands and wet cobblestones.",
    "The map was wrong about the river. It showed a single channel where "
    "there were three, and it put the ford half a mile downstream of where "
    "the ford actually was. We found this out at dusk, with the horses "
    "already tired and the light going fast.",
    "He learned to bake bread the year the factory closed. Flour, water, "
    "salt, time. The first twelve loaves were bricks. The thirteenth was "
    "bread, and he could not explain what he had done differently, which is "
    "how most skills arrive.",
]

DEMO_JUNK = [
    "Home | About | Contact | Privacy Policy | Terms of Service",
    "### ### ### ### ### ### ### ### ### ### ### ### ### ### ###",
    "Click here Click here Click here Click here Click here Click here "
    "Click here Click here Click here Click here Click here Click here "
    "Click here Click here Click here Click here Click here Click here",
    "Read more... Read more... Read more... Read more... Read more... "
    "Read more... Read more... Read more... Read more... Read more...",
]

DEMO_HTML = (
    "<html><head><style>body{color:red}</style></head><body>"
    "<nav><ul><li>Home</li><li>Shop</li></ul></nav>"
    "<article><h1>How a Water Wheel Works</h1>"
    "<p>A water wheel converts the motion of a stream into rotation. The "
    "buckets on the rim fill at the top and empty at the bottom, so the "
    "wheel is always heavier on one side than the other.</p>"
    "<p>Overshot wheels are more efficient than undershot wheels because "
    "they use the weight of the water and not only its speed. The trade is "
    "that an overshot wheel needs a head of water above it, which usually "
    "means a mill pond and a sluice gate.</p></article>"
    "<footer>&copy; 1998 Mill Museum. All rights reserved.</footer>"
    "</body></html>"
)


def build_filter_pipeline(cfg: dict[str, Any]) -> FilterPipeline:
    """Assemble the filter chain from the ``filters:`` block of a config."""
    spec = cfg.get("filters", {}) or {}
    filters: list[Any] = []

    def on(name: str) -> dict[str, Any]:
        block = spec.get(name) or {}
        return block if block.get("enabled", False) else {}

    if (b := on("length")):
        filters.append(
            LengthFilter(
                min_words=int(b.get("min_words", 50)),
                max_words=int(b.get("max_words", 100_000)),
            )
        )
    if (b := on("mean_word_length")):
        filters.append(
            MeanWordLengthFilter(
                min_len=float(b.get("min_len", 3.0)),
                max_len=float(b.get("max_len", 10.0)),
            )
        )
    if (b := on("symbol_ratio")):
        filters.append(
            SymbolRatioFilter(
                max_hash_ratio=float(b.get("max_hash_ratio", 0.1)),
                max_ellipsis_ratio=float(b.get("max_ellipsis_ratio", 0.1)),
            )
        )
    if (b := on("language")):
        filters.append(
            LanguageFilter(
                allowed=b.get("allowed", ["en"]),
                min_confidence=float(b.get("min_confidence", 0.5)),
            )
        )
    if (b := on("stopwords")):
        filters.append(StopwordFilter(min_stopwords=int(b.get("min_stopwords", 2))))
    if (b := on("ends_with_punct")):
        filters.append(
            EndsWithPunctuationFilter(min_ratio=float(b.get("min_ratio", 0.6)))
        )
    if (b := on("repetition")):
        filters.append(
            RepetitionFilter(
                max_dup_line_frac=float(b.get("max_dup_line_frac", 0.30)),
                max_dup_para_frac=float(b.get("max_dup_para_frac", 0.30)),
                top_ngram=tuple(b.get("top_ngram", (2, 0.20))),  # type: ignore[arg-type]
            )
        )
    if not filters:
        filters.append(LengthFilter(min_words=1))
    return FilterPipeline(filters)


def iter_records(path: Path, limit: int | None = None) -> Any:
    """Yield raw records from a ``.jsonl`` file, a ``.txt`` file, or a directory.

    Plain text files are split into documents on blank lines, which is the
    only structure a bare ``.txt`` has.
    """
    files: list[Path]
    if path.is_dir():
        files = sorted(
            p for p in path.rglob("*") if p.suffix in (".jsonl", ".json", ".txt")
        )
    else:
        files = [path]

    n = 0
    for f in files:
        if f.suffix in (".jsonl", ".json"):
            for rec in iter_jsonl(f):
                rec.setdefault("source", f.stem)
                yield rec
                n += 1
                if limit and n >= limit:
                    return
        else:
            blocks = [b.strip() for b in f.read_text(errors="replace").split("\n\n")]
            for block in blocks:
                if not block:
                    continue
                yield {"text": block, "source": f.stem, "license": "unknown"}
                n += 1
                if limit and n >= limit:
                    return


def make_demo_corpus(out: Path) -> Path:
    """Write a tiny JSONL corpus with prose, junk, HTML, and near-duplicates."""
    from llmbook.data.extract import write_jsonl

    records: list[dict[str, Any]] = []
    for i, story in enumerate(DEMO_STORIES * 8):
        records.append(
            {
                "text": story,
                "source": "demo-prose",
                "url": f"https://example.org/story/{i}",
                "license": "CC-BY-4.0",
            }
        )
    # Near-duplicates: the same story with one clause changed. Exact dedup
    # cannot see these; MinHash can.
    for i, story in enumerate(DEMO_STORIES):
        records.append(
            {
                "text": story.replace("The", "A", 1) + " It was a quiet year.",
                "source": "demo-nearduplicate",
                "url": f"https://mirror.example.net/story/{i}",
                "license": "CC-BY-4.0",
            }
        )
    for i, junk in enumerate(DEMO_JUNK * 4):
        records.append(
            {"text": junk, "source": "demo-junk", "url": f"https://spam.example/{i}"}
        )
    records.append(
        {"html": DEMO_HTML, "source": "demo-html", "url": "https://mill.example/wheel"}
    )
    path = out / "demo_corpus.jsonl"
    write_jsonl(records, path)
    return path


def run(
    input_path: Path,
    out_dir: Path,
    cfg: dict[str, Any],
    tokenizer_path: Path | None,
    limit: int | None,
    dry_run: bool,
) -> tuple[int, str]:
    """Run every stage and return ``(exit_code, report_text)``."""
    t0 = time.time()
    pipeline = build_filter_pipeline(cfg)
    dedup_cfg = cfg.get("dedup", {}) or {}
    shard_cfg = cfg.get("shard", {}) or {}
    tok_cfg = cfg.get("tokenizer", {}) or {}

    docs = (extract_text(rec) for rec in iter_records(input_path, limit))
    kept = list(pipeline.run(docs))

    stats = DedupStats()
    if dedup_cfg.get("minhash", False) or dedup_cfg.get("exact", False):
        kept = list(
            deduplicate(
                kept,
                threshold=float(dedup_cfg.get("threshold", 0.8)),
                num_perm=int(dedup_cfg.get("num_perm", 128)),
                shingle_size=int(dedup_cfg.get("shingle_size", 5)),
                seed=int(dedup_cfg.get("seed", 1)),
                stats=stats,
            )
        )

    if not kept:
        return 1, "no documents survived the pipeline; check your thresholds"

    tok = _load_or_train_tokenizer(tokenizer_path, kept, tok_cfg)
    eos_name = shard_cfg.get("eos_token", "<|endoftext|>")
    eos_id = tok.token_to_id(eos_name)

    lines = [
        f"input        {input_path}",
        f"out_dir      {out_dir}",
        f"documents    {pipeline.n_in} in -> {pipeline.n_out} filtered -> "
        f"{len(kept)} after dedup",
        "",
        pipeline.report(),
    ]
    if stats.n_in:
        lines += ["", dedup_report(stats)]

    manifest = ProvenanceManifest.from_documents(
        kept, source=str(cfg.get("name", input_path.stem))
    )
    if dry_run:
        lines += ["", "dry run: no shards written", "", manifest.summary()]
        lines.append(f"elapsed      {time.time() - t0:.2f}s")
        return 0, "\n".join(lines)

    out_dir.mkdir(parents=True, exist_ok=True)
    token_docs = (tok.encode_ordinary(d.text) for d in kept)
    paths = write_shards(
        token_docs,
        out_dir,
        shard_size=int(shard_cfg.get("shard_size", 20_000_000)),
        prefix=str(shard_cfg.get("prefix", "train")),
        dtype=str(shard_cfg.get("dtype", "uint16")),
        vocab_size=tok.vocab_size,
        eos_id=eos_id,
    )
    write_manifest(manifest, out_dir / "manifest.json")

    total = sum(ShardReader(p).n_tokens for p in paths)
    lines += ["", manifest.summary(), ""]
    for p in paths:
        r = ShardReader(p)
        lines.append(f"shard  {p.name}  {r.n_tokens} tokens  {r.n_docs} docs")
    lines.append(f"total        {total} tokens, vocab {tok.vocab_size}")
    lines.append(f"manifest     {out_dir / 'manifest.json'}")
    lines.append(f"elapsed      {time.time() - t0:.2f}s")
    return 0, "\n".join(lines)


def _load_or_train_tokenizer(
    path: Path | None,
    docs: list[Document],
    tok_cfg: dict[str, Any],
) -> BPETokenizer:
    """Load a tokenizer, or train a small one on the fly if none was given."""
    if path is not None and path.exists():
        return BPETokenizer.load(path)
    specials = list(tok_cfg.get("special_tokens", ["<|endoftext|>"]))
    vocab = min(int(tok_cfg.get("vocab_size", 4096)), 1024)
    tok = BPETokenizer(TokenizerConfig(vocab_size=vocab, special_tokens=specials))
    tok.train_from_texts([d.text for d in docs])
    if path is not None:
        tok.save(path)
    return tok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--input", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", type=str, default=None)
    parser.add_argument(
        "--demo",
        action="store_true",
        help="synthesize a tiny corpus in a temp dir and run every stage",
    )
    args = parser.parse_args(argv)

    if args.demo:
        tmp = Path(tempfile.mkdtemp(prefix="llmbook-data-demo-"))
        cfg = load_yaml("data/tinystories.yaml")
        # Turn on the two filters TinyStories does not need but the demo
        # corpus does, so the survival table has something to show.
        cfg["filters"]["symbol_ratio"] = {"enabled": True}
        cfg["filters"]["ends_with_punct"] = {"enabled": True, "min_ratio": 0.6}
        cfg["dedup"] = {"exact": True, "minhash": True, "threshold": 0.7}
        cfg["shard"]["shard_size"] = 5000
        src = make_demo_corpus(tmp)
        print(f"demo corpus: {src}")
        code, report = run(src, tmp / "shards", cfg, None, None, False)
        print(report)
        return code

    if not args.input:
        parser.error("--input is required unless --demo is given")
    cfg = load_yaml(args.config) if args.config else {}
    out_dir = Path(args.out_dir or cfg.get("paths", {}).get("shards", "data/shards"))
    tok_path = Path(args.tokenizer) if args.tokenizer else None
    code, report = run(
        Path(args.input), out_dir, cfg, tok_path, args.limit, args.dry_run
    )
    print(report)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(report + "\n")
        print(f"report written to {args.report}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
