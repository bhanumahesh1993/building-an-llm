#!/usr/bin/env python3
"""Distributed pretraining: build the mesh, shard the model, run the loop.

Chapter 19 (Distributed Training) builds the mesh and the parallelism
primitives; Chapter 20 (Memory-Efficient Training) adds the ZeRO stage and the
activation-checkpointing policy. The trainer underneath is Chapter 14's,
unchanged -- that is the claim this script exists to demonstrate.

    torchrun --nproc-per-node 8 scripts/train_fsdp.py \\
        --config configs/train/cloud.yaml --zero 3 --checkpoint selective
    torchrun --nnodes 4 --nproc-per-node 8 scripts/train_fsdp.py \\
        --config configs/train/research.yaml --tp 2 --pp 2
    python scripts/train_fsdp.py --config configs/train/cloud.yaml --plan

`--plan` prints the mesh, the per-rank memory budget, and the predicted
throughput without launching anything, which is the command to run before you
ask a scheduler for eight hours of a cluster.

Mesh degrees multiply: dp x tp x pp must equal the world size. The script
refuses to start otherwise rather than deadlocking in the first collective,
which is what happens when they disagree and is genuinely hard to debug from
a hung job.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="train_fsdp.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Launch with torchrun. `--plan` is the only mode that runs on a "
            "single process and needs no accelerator."
        ),
    )
    parser.add_argument("--config", type=str, default="configs/train/cloud.yaml")
    parser.add_argument("--model", type=str, default=None, help="preset or YAML path")
    parser.add_argument("--data", type=str, default=None, help="shard directory")
    parser.add_argument("--out-dir", dest="out_dir", type=str, default=None)
    parser.add_argument(
        "--zero",
        type=int,
        choices=[0, 1, 2, 3],
        default=None,
        help="sharding stage: 0 DDP, 1 optimizer, 2 +gradients, 3 +parameters",
    )
    parser.add_argument(
        "--checkpoint",
        choices=["none", "selective", "full"],
        default=None,
        help="activation checkpointing policy",
    )
    parser.add_argument("--dp", type=int, default=None, help="data-parallel degree")
    parser.add_argument("--tp", type=int, default=None, help="tensor-parallel degree")
    parser.add_argument("--pp", type=int, default=None, help="pipeline-parallel degree")
    parser.add_argument(
        "--precision", choices=["fp32", "bf16", "fp16"], default=None
    )
    parser.add_argument("--max-steps", dest="max_steps", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--plan",
        action="store_true",
        help="print the mesh and the per-rank memory budget, then exit",
    )
    args = parser.parse_args(argv)

    config_mod = _common.require("llmbook.utils.config")
    cfg = config_mod.load_yaml(args.config)
    mesh_cfg = dict(config_mod.get_dotted(cfg, "distributed", {}) or {})
    for key in ("dp", "tp", "pp", "zero", "checkpoint"):
        value = getattr(args, key)
        if value is not None:
            mesh_cfg[key] = value

    if args.plan:
        # Planning is arithmetic over the config, so it works on a laptop and
        # is the right place to discover that the run will not fit.
        memory = _common.require("llmbook.distributed.memory")
        print(memory.plan(cfg, mesh_cfg))
        return 0

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size == 1:
        raise SystemExit(
            "train_fsdp.py must be launched with torchrun.\n"
            "  torchrun --nproc-per-node <gpus> scripts/train_fsdp.py "
            f"--config {args.config}\n"
            "  Use `python scripts/train.py` for the single-process loop, or "
            "`--plan` to size the run without launching it."
        )

    dp = mesh_cfg.get("dp") or world_size // (
        (mesh_cfg.get("tp") or 1) * (mesh_cfg.get("pp") or 1)
    )
    tp = mesh_cfg.get("tp") or 1
    pp = mesh_cfg.get("pp") or 1
    if dp * tp * pp != world_size:
        raise SystemExit(
            f"mesh degrees do not cover the world: dp={dp} x tp={tp} x pp={pp} "
            f"= {dp * tp * pp}, but WORLD_SIZE={world_size}.\n"
            "  Fix the degrees rather than letting the first collective hang."
        )

    fsdp = _common.require("llmbook.distributed.fsdp", what="shard the model")
    result = fsdp.run(
        cfg,
        mesh=dict(mesh_cfg, dp=dp, tp=tp, pp=pp),
        model=args.model,
        data=args.data,
        out_dir=args.out_dir,
        precision=args.precision,
        max_steps=args.max_steps,
        resume=args.resume,
        seed=args.seed,
    )
    print(result if isinstance(result, str) else str(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
