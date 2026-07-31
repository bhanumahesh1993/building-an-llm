#!/usr/bin/env python3
"""Render a learning-rate schedule before you spend a GPU-hour on it.

Chapter 15 (Optimization Algorithms).

    python scripts/plot_schedule.py --kind cosine --total-steps 10000
    python scripts/plot_schedule.py --config configs/train/cloud.yaml
    python scripts/plot_schedule.py --config configs/train/cloud.yaml --csv \\
        --out artifacts/schedule.csv

The failure this catches is a mis-set `total_steps`. A cosine schedule whose
total is a third of the real run anneals to its floor early and then trains
for two thirds of the budget at the minimum learning rate; the loss curve
looks like a plateau and nothing in the logs says why. Plotting the curve
takes a second, and the shape is unmistakable.

Output is an ASCII plot by default, so it works over ssh with no display and
no matplotlib. `--png` writes a real figure if matplotlib is installed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common

PLOT_HEIGHT = 20
PLOT_WIDTH = 72


def ascii_plot(values: list[float], width: int, height: int) -> str:
    """A block plot of a monotone-ish curve. No dependencies, works over ssh."""
    if not values:
        return "(empty)"
    lo, hi = min(values), max(values)
    span = hi - lo or 1.0
    step = max(1, len(values) // width)
    sampled = values[::step][:width]

    grid = [[" "] * len(sampled) for _ in range(height)]
    for x, value in enumerate(sampled):
        y = round((value - lo) / span * (height - 1))
        grid[height - 1 - y][x] = "*"

    lines = []
    for row_index, row in enumerate(grid):
        level = hi - (row_index / (height - 1)) * span if height > 1 else hi
        lines.append(f"{level:>10.3e} |" + "".join(row))
    lines.append(" " * 11 + "+" + "-" * len(sampled))
    lines.append(" " * 12 + f"0{' ' * (len(sampled) - 8)}{len(values):>6}")
    return "\n".join(lines)


def schedule_from_config(path: str) -> object:
    """Pull the `train.schedule` block out of a training YAML."""
    schedules = _common.require("llmbook.train.schedules")
    config = _common.require("llmbook.utils.config")
    data = config.load_yaml(path)
    block = dict(config.get_dotted(data, "train.schedule", {}) or {})
    if not block:
        raise SystemExit(
            f"{path} has no train.schedule block; pass --kind and --total-steps "
            "instead, or add one to the config"
        )
    # max_steps is the authority. A schedule that disagrees with it is the bug
    # this script exists to catch, so report it rather than silently fixing it.
    max_steps = config.get_dotted(data, "train.max_steps")
    if max_steps and block.get("total_steps") not in (None, max_steps):
        print(
            f"warning: train.max_steps is {max_steps} but "
            f"schedule.total_steps is {block['total_steps']}; the LR will "
            "reach its floor at the wrong point",
            file=sys.stderr,
        )
    return schedules.ScheduleConfig(**block)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="plot_schedule.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="CPU only. It evaluates a closed-form function, nothing else.",
    )
    parser.add_argument("--config", type=str, default=None, help="training YAML")
    parser.add_argument(
        "--kind",
        choices=["constant", "linear", "cosine", "wsd", "inverse_sqrt"],
        default=None,
        help="schedule shape when no config is given",
    )
    parser.add_argument("--lr", type=float, default=3e-4, help="peak LR")
    parser.add_argument("--min-lr-ratio", dest="min_lr_ratio", type=float, default=0.1)
    parser.add_argument("--warmup-steps", dest="warmup_steps", type=int, default=100)
    parser.add_argument("--total-steps", dest="total_steps", type=int, default=1000)
    parser.add_argument("--decay-steps", dest="decay_steps", type=int, default=None)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="overlay every schedule kind as a table instead of one plot",
    )
    parser.add_argument("--csv", action="store_true", help="emit step,lr as CSV")
    parser.add_argument("--png", type=str, default=None, help="write a PNG here")
    parser.add_argument("--out", type=str, default=None, help="write text output here")
    args = parser.parse_args(argv)

    schedules = _common.require("llmbook.train.schedules")

    if args.config:
        cfg = schedule_from_config(args.config)
    else:
        cfg = schedules.ScheduleConfig(
            kind=args.kind or "cosine",
            lr=args.lr,
            min_lr_ratio=args.min_lr_ratio,
            warmup_steps=args.warmup_steps,
            total_steps=args.total_steps,
            decay_steps=args.decay_steps,
        )

    if args.compare:
        kinds = ["constant", "linear", "cosine", "wsd", "inverse_sqrt"]
        marks = [0, cfg.total_steps // 4, cfg.total_steps // 2, cfg.total_steps - 1]
        rows = []
        for kind in kinds:
            variant = schedules.ScheduleConfig(
                kind=kind,
                lr=cfg.lr,
                min_lr_ratio=cfg.min_lr_ratio,
                warmup_steps=cfg.warmup_steps,
                total_steps=cfg.total_steps,
                decay_steps=cfg.decay_steps,
            )
            rows.append(
                [kind] + [f"{schedules.get_lr(s, variant):.3e}" for s in marks]
            )
        _common.print_table(rows, ["kind"] + [f"step {s}" for s in marks])
        return 0

    values = [schedules.get_lr(step, cfg) for step in range(cfg.total_steps)]
    peak_step = max(range(len(values)), key=lambda i: values[i])

    header = (
        f"{cfg.kind} schedule: peak {cfg.lr:.3e} at step {peak_step}, "
        f"floor {cfg.min_lr:.3e}, warmup {cfg.warmup_steps}, "
        f"total {cfg.total_steps}"
    )

    if args.csv:
        text = "step,lr\n" + "\n".join(f"{i},{v:.10g}" for i, v in enumerate(values))
    else:
        text = header + "\n\n" + ascii_plot(values, PLOT_WIDTH, PLOT_HEIGHT)
        text += "\n\n" + schedules.describe(cfg)
    print(text)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")
        print(f"\nwritten to {args.out}")

    if args.png:
        plt = _common.optional("matplotlib.pyplot")
        if plt is None:
            print(
                "matplotlib is not installed; the ASCII plot above is the same "
                "curve. `pip install matplotlib` if you want the figure.",
                file=sys.stderr,
            )
            return 0
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot(values, linewidth=1.6)
        ax.set_xlabel("step")
        ax.set_ylabel("learning rate")
        ax.set_title(header, fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        Path(args.png).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.png, dpi=150)
        print(f"figure written to {args.png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
