"""A character-level bigram language model in one file.

This is the smallest thing that is honestly a language model. It has an
embedding table and nothing else: no attention, no blocks, no positions. Token
`i` looks up row `i` of a `(V, V)` table and that row *is* the logits over the
next token. Training it is counting, done with gradient descent.

It exists so that next-token prediction is concrete before any transformer
machinery arrives. Everything the book builds later -- the loss, the shifted
labels, the sampling loop, the training step -- is already here, at a scale you
can hold in your head. When the packaged model confuses you, come back and read
this again; the shape of the problem has not changed.

Run it:

    python part1_bigram/bigram.py

It trains on a CPU in well under a minute and then generates. Expect the output
to be word-shaped nonsense: a bigram model can learn that "q" is followed by "u"
and that a space follows a period, and it cannot learn anything that depends on
more than one character of history. That ceiling is the motivation for the rest
of the book.

Referenced by Chapter 1 and the capstone.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

# A tiny built-in corpus so the file runs with no downloads. Pass --data to
# point it at any UTF-8 text file instead.
CORPUS = (
    "the quick brown fox jumps over the lazy dog. "
    "the quiet queen quickly questioned the quaint quartet. "
    "pack my box with five dozen liquor jugs. "
    "how vexingly quick daft zebras jump! "
) * 200


class BigramLM(nn.Module):
    """Logits for the next token are a lookup, not a computation."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        # Row i holds the unnormalized scores for whatever follows token i.
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits = self.table(idx)  # (B, T) -> (B, T, V)
        if targets is None:
            return logits, None
        b, t, v = logits.shape
        # Cross-entropy wants (N, C) and (N,), so flatten the batch and time
        # axes together. The targets are already shifted by the caller.
        loss = F.cross_entropy(logits.view(b * t, v), targets.reshape(b * t))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        for _ in range(max_new_tokens):
            # Only the last position matters: this model has no memory.
            logits, _ = self(idx[:, -1:])
            probs = F.softmax(logits[:, -1, :], dim=-1)  # (B, V)
            nxt = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, nxt), dim=1)
        return idx


def get_batch(
    data: torch.Tensor, batch_size: int, block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a batch, with targets shifted one position left."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x, y


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=str, default=None, help="UTF-8 text file")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--generate", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)

    text = CORPUS if args.data is None else Path(args.data).read_text(encoding="utf-8")

    # The whole "tokenizer": every distinct character is a token. Chapter 7
    # replaces this with byte-level BPE, and the contract stays the same --
    # encode to ids, decode back, round-trip exactly.
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = dict(enumerate(chars))
    vocab_size = len(chars)

    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    model = BigramLM(vocab_size)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    print(f"vocab {vocab_size} chars | {len(data):,} tokens | "
          f"{sum(p.numel() for p in model.parameters()):,} params")

    # An untrained model has learned nothing, so every token looks equally
    # likely and the loss should sit near ln(vocab_size). If it does not, the
    # bug is in the data or the loss, not the model. This is the first sanity
    # check in the book and it never stops being useful.
    x, y = get_batch(train_data, args.batch_size, args.block_size)
    _, loss0 = model(x, y)
    print(f"initial loss {loss0.item():.4f} "
          f"(ln(V) = {math.log(vocab_size):.4f})")

    for step in range(1, args.steps + 1):
        x, y = get_batch(train_data, args.batch_size, args.block_size)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % 500 == 0 or step == 1:
            model.eval()
            with torch.no_grad():
                vx, vy = get_batch(val_data, args.batch_size, args.block_size)
                _, vloss = model(vx, vy)
            model.train()
            print(f"step {step:5d} | train {loss.item():.4f} "
                  f"| val {vloss.item():.4f}")

    start = torch.zeros((1, 1), dtype=torch.long)
    out = model.generate(start, args.generate)[0].tolist()
    print("\n--- sample ---")
    print("".join(itos[i] for i in out))


if __name__ == "__main__":
    main()
