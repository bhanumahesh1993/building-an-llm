# Chapter 7 — Tokenization from Scratch — answers

**1. Why byte-level needs no `<unk>`, and what it costs.**

Every string has a UTF-8 encoding, and every UTF-8 encoding is a sequence of
bytes in $[0, 255]$. If all 256 byte values are in the vocabulary, then every
possible input — including text in a script the tokenizer has never seen,
malformed UTF-8, and binary data — has *some* representation. There is nothing
left over to be unknown.

The cost is **256 vocabulary slots spent on single bytes**, most of which will
almost never be emitted alone once merges cover common text. On a 32,000-token
vocabulary that is 0.8% of the budget, which is cheap. The larger cost is
indirect: text in scripts with no merge coverage falls back toward one token
per byte, and a Devanagari or CJK character is three bytes in UTF-8, so
uncovered text costs roughly 3× what its character count suggests. The
guarantee is that it *encodes*, not that it encodes efficiently.

**2. Why the merge table is ordered.**

BPE learns merges greedily: merge 1 is the most frequent pair in the raw byte
stream, merge 2 is the most frequent pair *after merge 1 has been applied*,
and so on. Each merge's statistics are conditional on all preceding merges.
Apply them in a different order and you are applying rules learned under a
distribution that no longer holds — you get a different tokenization of the
same string, and therefore different token IDs for text the model was trained
on.

Encoding cannot "apply whichever merges match" because several may match at
once and the choice is not arbitrary: the correct answer is the one the
training procedure would have produced, which is the *lowest-ranked* applicable
merge, applied repeatedly. `llmbook/tokenizer/bpe.py` implements exactly that
— find the applicable pair with the smallest merge index, apply it, repeat.
Greedy left-to-right matching gives a different and wrong answer.

**3. Perplexity 40% lower than a published baseline.**

First question: **what tokenizer produced each number?**

Perplexity is per *token*, so it is a property of the model *and* its
tokenizer. A tokenizer that compresses better puts more text into each token,
which raises the per-token difficulty and therefore the perplexity — so a
worse-compressing tokenizer produces a lower perplexity for the same model
quality. A 40% gap is entirely achievable by tokenizer choice alone.

The metric that settles it: **bits per byte** (or bits per character).

$$\text{bpb} = \frac{\text{loss in nats} \times n_{\text{tokens}}}{\ln 2 \times n_{\text{bytes}}}$$

It normalizes by the underlying text rather than by the tokenization, so it is
comparable across tokenizers. `llmbook/eval/perplexity.py` reports both, and
Chapter 23 argues that bits per byte is the only one worth putting in a
comparison table.

**4. English versus Hindi under an English-trained byte-level tokenizer.**

Hindi produces far more tokens — commonly **4–8×** as many.

Decomposing the factor: Devanagari code points sit in U+0900–U+097F, which
UTF-8 encodes in **3 bytes** each. So even with perfect merge coverage, Hindi
starts at 3× the byte count of comparable English text (English being mostly
1-byte ASCII). That factor of ~3 is attributable purely to UTF-8 and would
persist under any byte-level scheme.

The rest — typically another 1.5–2.5× — is merge coverage. An English-trained
merge table has learned pairs like `_the` and `tion` and has learned nothing
about Devanagari, so Hindi bytes merge barely at all and land near one token
per byte, while English lands near four bytes per token. That part *is*
fixable, by including the language in tokenizer training.

Run `python scripts/train_tokenizer.py --measure-only` on your own corpus to
see the split; the fertility report prints it per language slice.

**5. Adding three chat role markers to a pretrained model.**

Cheapest correct way: **reserve the slots before pretraining**. Failing that
(which is the situation the question describes), add the three tokens to the
vocabulary, **extend the embedding matrix and the output head by three rows**,
and initialize the new rows to the mean of the existing embeddings — not to
random values, and not to zero. Then fine-tune, so the new rows get gradient.
If embeddings are tied, extending one extends both; if not, extend both.

What goes wrong if you just append to the special-token registry: the
registry now maps a string to an ID that is **out of range for the embedding
table**. If you are lucky, the first forward pass raises an index error. If you
are unlucky — because the ID happens to fall inside a vocabulary that was
padded up to a multiple of 64 or 128 for tensor-core alignment — it indexes a
row that was never trained and is full of initialization noise, and the model
produces confident nonsense whenever the marker appears. The second case is
the dangerous one, because nothing errors and the failure appears only in
generation quality.

This is why `configs/data/*.yaml` declares `special_tokens` at tokenizer
training time and why `TokenizerConfig` reserves them before the merge loop
runs.
