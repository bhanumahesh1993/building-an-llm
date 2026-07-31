# artifacts/

**Nothing in here is checked in.** These are outputs — they appear when you
run something. The directory exists so the paths the book prints resolve to
an explanation rather than a 404.

| Path | Produced by | Contains |
|---|---|---|
| `artifacts/tokenizer.json` | `make train-tokenizer` | The trained byte-level BPE: merges, vocabulary, special tokens (Part I, Ch 7) |
| `artifacts/bigram/` | `python part1_bigram/bigram.py` | Loss curve and samples from the character bigram (Part I, Ch 1) |
| `artifacts/release/` | `make release` | The release package: safetensors shards, index, model card, licence, eval config (Part III, Ch 51) |

Everything here is in `.gitignore`, so a real run does not dirty the tree.

If you cloned this repository and expected files here, you have not run
anything yet. Start with `make check-env`.
