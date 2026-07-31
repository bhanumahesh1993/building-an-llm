#!/usr/bin/env python3
"""Pretrain a GPT. The entry point for `make train-tiny` and `make train-small`.

Chapter 14 (The Complete Training Loop), with the optimizer and schedule from
Chapter 15 and the objective from Chapter 13.

    python scripts/train.py --demo                       # CPU, ~2 minutes
    python scripts/train.py --config configs/train/local.yaml
    python scripts/train.py --config configs/train/cloud.yaml \\
        --model configs/model/small.yaml --data data/shards/fineweb-edu
    python scripts/train.py --config configs/train/local.yaml \\
        --resume out/small/checkpoints/latest.pt

Every run writes `out_dir/report.md` with the config hash, the metric history,
and the checkpoint manifest, because a loss curve with no configuration beside
it is an anecdote. `--demo` trains a character-level model on text compiled
into this file, so the command works with no corpus, no tokenizer, and no
network -- which is the state a reader is in the first time they run it.

Config keys are read from the training YAML as:

    model:     a GPTConfig block, or `preset: small`
    train:     a TrainConfig block (optimizer and schedule nested inside)
    data:      shards path and a DataLoaderConfig block
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Enough real prose that a character-level model has something to learn. The
# demo is not a toy: the loss has to fall from ln(vocab) to well under it, or
# the sanity check the book asks readers to run has no teeth.
DEMO_TEXT = (
    "The lighthouse keeper counted seventeen ships before the fog came in, "
    "and wrote each name in the ledger the way her father had taught her. "
    "Nothing about the work had changed in forty years except the lamp, "
    "which no longer burned oil. She kept the ledger anyway, because the "
    "harbour master read it every spring and because the counting was the "
    "part she liked. Marta built her first radio from a kit her uncle sent "
    "from Lisbon. It took her a week to solder the board and another week "
    "to understand why it hummed. The answer was a ground loop, and finding "
    "it taught her more than the kit did. Every Thursday the market filled "
    "the square with crates of winter apples, and the vendors argued about "
    "prices in the morning and shared coffee by noon. He learned to bake "
    "bread the year the factory closed: flour, water, salt, time. The first "
    "twelve loaves were bricks and the thirteenth was bread, and he could "
    "not explain what he had done differently, which is how most skills "
    "arrive. "
)


def build_model_config(cfg: dict[str, Any], override: str | None) -> Any:
    """Resolve the model config from a preset name, a YAML path, or a block."""
    from llmbook.model.config import GPTConfig, get_preset

    if override:
        if override in ("tiny", "small", "medium", "moe"):
            return get_preset(override)
        return GPTConfig.from_yaml(override)

    block = cfg.get("model", {}) or {}
    if isinstance(block, str):
        return get_preset(block)
    if "preset" in block:
        base = get_preset(str(block.pop("preset")))
        return base.replace(**block) if block else base
    return GPTConfig.from_dict(block) if block else get_preset("tiny")


def build_train_config(cfg: dict[str, Any], args: argparse.Namespace) -> Any:
    """Resolve the TrainConfig, letting explicit CLI flags win over the file."""
    from llmbook.train.optim import OptimizerConfig
    from llmbook.train.schedules import ScheduleConfig
    from llmbook.train.trainer import TrainConfig

    block = dict(cfg.get("train", {}) or {})
    if isinstance(block.get("optimizer"), dict):
        block["optimizer"] = OptimizerConfig(**block["optimizer"])
    if isinstance(block.get("schedule"), dict):
        block["schedule"] = ScheduleConfig(**block["schedule"])

    for name in ("out_dir", "max_steps", "batch_size", "seq_len", "precision"):
        value = getattr(args, name, None)
        if value is not None:
            block[name] = value
    if args.resume:
        block["resume"] = args.resume
    if args.compile:
        block["compile"] = True

    train_cfg = TrainConfig(**block)
    # A schedule whose total_steps disagrees with max_steps is the single most
    # common config bug in this repo's history: the LR anneals to its floor
    # a third of the way in and the run looks like it plateaued.
    if train_cfg.schedule.total_steps != train_cfg.max_steps:
        train_cfg.schedule.total_steps = train_cfg.max_steps
    return train_cfg


def demo_loaders(model_cfg: Any, train_cfg: Any) -> tuple[Any, Any, Any]:
    """A character-level corpus, a matching model config, and two loaders."""
    import numpy as np

    from llmbook.data.loader import DataLoaderConfig, build_loader
    from llmbook.tokenizer.bpe import CharTokenizer

    text = DEMO_TEXT * 40
    tok = CharTokenizer.from_text(text)
    ids = np.asarray(tok.encode(text), dtype=np.uint16)
    split = int(0.9 * len(ids))

    model_cfg = model_cfg.replace(vocab_size=tok.vocab_size)
    # The loader cannot hand the model more context than it has positions for,
    # and silently truncating is worse than correcting the reported number.
    train_cfg.seq_len = min(train_cfg.seq_len, model_cfg.block_size)
    loader_cfg = DataLoaderConfig(
        batch_size=train_cfg.batch_size,
        seq_len=train_cfg.seq_len,
        seed=train_cfg.seed,
        infinite=True,
    )
    train = build_loader(ids[:split], loader_cfg)
    val = build_loader(ids[split:], loader_cfg)
    return model_cfg, train, val


def shard_loaders(cfg: dict[str, Any], train_cfg: Any, data: str | None) -> tuple:
    """Loaders over tokenized shards written by `scripts/prepare_data.py`."""
    from llmbook.data.loader import DataLoaderConfig, build_loader

    block = dict(cfg.get("data", {}) or {})
    shards = data or block.get("shards")
    if not shards:
        raise SystemExit(
            "no training data: pass --data <shard dir>, set data.shards in the "
            "config, or use --demo. Build shards with:\n"
            "    python scripts/prepare_data.py --config configs/data/"
            "tinystories.yaml --input <corpus>"
        )
    path = Path(shards)
    if not path.exists():
        raise SystemExit(
            f"shard directory not found: {path}\n"
            "run `make prepare-data` first, or pass --demo for the CPU corpus"
        )

    loader_block = {
        k: v
        for k, v in (block.get("loader", {}) or {}).items()
        if k in DataLoaderConfig.__dataclass_fields__
    }
    loader_block.setdefault("batch_size", train_cfg.batch_size)
    loader_block.setdefault("seq_len", train_cfg.seq_len)
    loader_block.setdefault("seed", train_cfg.seed)
    loader_cfg = DataLoaderConfig(**loader_block)

    train = build_loader(path, loader_cfg)
    val_path = block.get("val_shards")
    val = build_loader(Path(val_path), loader_cfg) if val_path else None
    return train, val


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="train.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Runs on CPU with --demo. Anything larger than `tiny` wants a GPU.",
    )
    parser.add_argument("--config", type=str, default=None, help="training YAML")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="model preset name (tiny/small/medium/moe) or a YAML path",
    )
    parser.add_argument("--data", type=str, default=None, help="shard directory")
    parser.add_argument("--out-dir", dest="out_dir", type=str, default=None)
    parser.add_argument("--max-steps", dest="max_steps", type=int, default=None)
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=None)
    parser.add_argument("--seq-len", dest="seq_len", type=int, default=None)
    parser.add_argument(
        "--precision", choices=["fp32", "bf16", "fp16"], default=None
    )
    parser.add_argument("--resume", type=str, default=None, help="checkpoint path")
    parser.add_argument("--compile", action="store_true", help="use torch.compile")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="train a character-level model on built-in text; no corpus needed",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build everything, print the plan, and exit without training",
    )
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="dotted config overrides, e.g. train.optimizer.lr=1e-3",
    )
    args = parser.parse_args(argv)

    from llmbook.model.gpt import GPT
    from llmbook.train.trainer import Trainer
    from llmbook.utils.config import apply_overrides, load_yaml
    from llmbook.utils.env import get_hardware_info

    cfg: dict[str, Any] = load_yaml(args.config) if args.config else {}
    if args.override:
        cfg = apply_overrides(cfg, list(args.override))

    model_cfg = build_model_config(cfg, args.model)
    train_cfg = build_train_config(cfg, args)

    if args.demo:
        model_cfg, train_loader, eval_loader = demo_loaders(model_cfg, train_cfg)
        if args.max_steps is None and not cfg:
            train_cfg.max_steps = 200
            train_cfg.schedule.total_steps = 200
            train_cfg.schedule.warmup_steps = 20
            train_cfg.eval_every = 50
            train_cfg.log_every = 25
    else:
        train_loader, eval_loader = shard_loaders(cfg, train_cfg, args.data)

    print(get_hardware_info().summary())
    print()
    print(model_cfg.summary())
    print(
        f"train      {train_cfg.max_steps} steps  batch {train_cfg.batch_size}"
        f"x{train_cfg.seq_len}  accum {train_cfg.grad_accum_steps}  "
        f"precision {train_cfg.precision}"
    )
    tokens = (
        train_cfg.max_steps
        * train_cfg.batch_size
        * train_cfg.seq_len
        * train_cfg.grad_accum_steps
    )
    print(f"budget     {tokens / 1e6:.2f}M tokens  out_dir {train_cfg.out_dir}")

    if args.dry_run:
        print("\ndry run: nothing trained")
        return 0

    model = GPT(model_cfg)
    trainer = Trainer(model, train_cfg, train_loader, eval_loader)
    try:
        metrics = trainer.train()
    finally:
        trainer.close()

    out_dir = Path(train_cfg.out_dir)
    (out_dir / "model_config.json").write_text(
        json.dumps(model_cfg.to_dict(), indent=2) + "\n"
    )
    print("\nfinal metrics: " + json.dumps(metrics, default=str))
    print(f"report:  {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
