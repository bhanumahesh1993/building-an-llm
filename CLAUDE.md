# Guidance for agents working in this repository

This is the companion code for **Building an LLM** (The Production AI Series, Volume 4, in three parts). The book quotes this code directly, so a change here is a change to the book. Read this before editing.

## The governing rule

**Implement the mechanism by hand, then abstract it. Never abstract something the reader has not yet written.**

The repository is a progressive build, and the order is load-bearing:

1. `part1_bigram/bigram.py` — an embedding table and nothing else.
2. `part3_nanogpt/gpt.py` — a complete transformer in one file, no abstractions, nothing imported from `llmbook`.
3. `llmbook/` — the same model packaged, configured, and tested.

Stage 2 must stay readable top to bottom by someone who has read stage 1. Do not "improve" it by extracting helpers, adding a config system, or importing from `llmbook`. Its lack of abstraction *is* the feature.

## Style

- Python 3.11+, type-hinted, `from __future__ import annotations`.
- Line length ≤ 88 in the repository. Code the book quotes must fit ≤ 80, because the printed column is 6 inches wide.
- Comment every line that changes a tensor's shape, with the shape: `x = x.view(B, T, nh, hs)  # (B, T, nh, hs)`.
- No hidden magic. If a line calls a framework function that does something non-obvious, the next comment says what it does underneath.
- Dataclass configs, not dictionaries of strings.
- No emojis. No real keys or tokens; `os.environ[...]` always.
- Heavy optional dependencies (vLLM, SGLang, flash-attn, bitsandbytes, transformers, safetensors) are imported lazily and degrade gracefully, so the CPU test suite always runs.

## Comments explain *why*

A comment that restates the code is noise. A comment that records why the code is shaped the way it is, or what breaks without it, is the most valuable thing in the file. The best comments here document a defect that has actually happened. For example, in `llmbook/tokenizer/bpe.py`, the note on why `|_` appears in the split pattern exists because its absence silently deleted every underscore.

Prefer that register. If you fix a subtle bug, leave the explanation behind.

## Testing

**Every new module ships a test in `tests/`.** The suite is the repository's correctness contract, not a coverage exercise. It must:

- run on CPU, with no GPU and no network, in seconds;
- test a *property the book argues for*, not an implementation detail;
- fail loudly and specifically when the property breaks.

The properties already encoded, each of which has caught a real defect:

- `decode(encode(x)) == x` for every input, including emoji, RTL, and combining marks.
- Tokenizer training is deterministic, because a tie broken by dictionary order silently invalidates every checkpoint.
- An untrained model's cross-entropy is about `ln(vocab_size)`.
- Attention is causal: perturbing token *t+1* cannot change the logits at *t*.
- The KV cache produces identical logits to full recomputation.
- One batch can be overfit to near-zero loss.

Run `pytest` before every commit. If a test is slow, make it smaller, not optional.

## Citations and honesty

- Cite primary sources with arXiv IDs in module docstrings where a design follows a paper. **Never invent an arXiv ID.**
- Muon has no paper: cite `kellerjordan.github.io/posts/muon/` and `github.com/KellerJordan/Muon`.
- Label frontier techniques as experimental where they are single-source and unreplicated at accessible scale — Kimi Delta Attention, Stable LatentMoE, Quantile Balancing, Per-Head Muon, Attention Residuals.
- Benchmark numbers are attributed to their source, never asserted as fact.
- Do not claim a module is complete when it is a stub. `README.md` carries an honest per-package status table; keep it accurate. A repository that pretends to be finished wastes more of a reader's time than one that admits what it is.

## What not to do

- Do not add a dependency to solve something the book teaches you to implement.
- Do not vendor code from another repository. Study designs, write originals, credit in the README.
- Do not leave `pass  # TODO` or `raise NotImplementedError` unless the docstring explicitly documents an unimplemented backend and says why.
- Do not change `part3_nanogpt/` to share code with `llmbook/`.
