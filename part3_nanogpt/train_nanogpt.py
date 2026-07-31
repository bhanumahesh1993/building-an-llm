"""A minimal training loop for the single-file GPT.

Deliberately small. There is no checkpointing, no resume, no distributed
support, no mixed precision, and no logging beyond print. Those are exactly the
things Chapter 14 adds, and leaving them out here makes it obvious what they
cost and why they are worth their complexity.

Run it:

    python part3_nanogpt/train_nanogpt.py                # tiny, CPU, ~1 min
    python part3_nanogpt/train_nanogpt.py --data in.txt --steps 5000

Referenced by Chapter 12 and Chapter 14.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from gpt import GPT, GPTConfig

CORPUS = (
    "the quick brown fox jumps over the lazy dog. "
    "the quiet queen quickly questioned the quaint quartet. "
    "pack my box with five dozen liquor jugs. "
    "how vexingly quick daft zebras jump! "
) * 400


def get_batch(
    data: torch.Tensor, batch_size: int, block_size: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: GPT, data: torch.Tensor, batch_size: int, block_size: int,
    device: str, iters: int = 20,
) -> float:
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = get_batch(data, batch_size, block_size, device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def lr_at(step: int, total: int, peak: float, warmup: int) -> float:
    """Linear warmup, then cosine decay to 10% of peak. See Chapter 15."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.1 * peak + 0.45 * peak * (1 + math.cos(math.pi * progress)) * 2 / 2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=str, default=None)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--generate", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = args.device or (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    text = CORPUS if args.data is None else Path(args.data).read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = dict(enumerate(chars))

    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    cfg = GPTConfig(
        vocab_size=len(chars),
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
    )
    model = GPT(cfg).to(device)

    print(f"device {device} | vocab {cfg.vocab_size} | "
          f"{len(data):,} tokens | {model.num_params():,} non-embedding params")

    # The check that catches a broken loss before it wastes a run: an untrained
    # model has no information, so cross-entropy should sit near ln(V).
    x, y = get_batch(train_data, args.batch_size, args.block_size, device)
    _, loss0 = model(x, y)
    print(f"initial loss {loss0.item():.4f} "
          f"(ln(V) = {math.log(cfg.vocab_size):.4f})")

    # Decoupled weight decay, applied only to matrices. Biases, norms and
    # embeddings are excluded, which is the convention Chapter 15 explains.
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
    )

    t0 = time.time()
    for step in range(args.steps):
        lr = lr_at(step, args.steps, args.lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr

        x, y = get_batch(train_data, args.batch_size, args.block_size, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        # Clip by global norm. Without this a single bad batch can move every
        # weight far enough to end the run. See Chapter 14.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.eval_every == 0 or step == args.steps - 1:
            vl = estimate_loss(
                model, val_data, args.batch_size, args.block_size, device
            )
            print(f"step {step:5d} | train {loss.item():.4f} | val {vl:.4f} "
                  f"| lr {lr:.2e} | {time.time() - t0:.1f}s")

    start = torch.zeros((1, 1), dtype=torch.long, device=device)
    out = model.generate(start, args.generate, temperature=0.8, top_k=20)
    print("\n--- sample ---")
    print("".join(itos[i] for i in out[0].tolist()))


if __name__ == "__main__":
    main()
