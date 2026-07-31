#!/usr/bin/env python3
"""Measure this machine's bandwidth, throughput, and ridge point.

Chapter 18 (Hardware and Numerics), with the collective sweep added by
Chapter 19 (Distributed Training).

    python scripts/bench_hardware.py                       # ~2 minutes
    python scripts/bench_hardware.py --model small --out reports/hardware.md
    torchrun --nproc-per-node 2 scripts/bench_hardware.py --collectives

The ridge point is the number this chapter exists to produce: the arithmetic
intensity, in FLOPs per byte, at which your machine stops being memory-bound
and starts being compute-bound. Every operator in the model is then placed on
one side of it or the other, which is what decides whether a kernel rewrite
in Chapter 21 will help at all.

Measured, not quoted. A datasheet peak is a number the vendor achieved once;
what your code can reach is what this script prints, and the two differ by
enough that planning against the wrong one wastes real money.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common

# Message sizes for the collective sweep, in elements. The small end is where
# latency dominates and the large end is where bandwidth does; the interesting
# part is the knee between them.
COLLECTIVE_SIZES = (2**12, 2**16, 2**20, 2**22, 2**24, 2**26)


@dataclass
class Measurement:
    name: str
    value: float
    unit: str
    note: str = ""


def _sync(device: object) -> None:
    torch = _common.require("torch")
    if getattr(device, "type", None) == "cuda":
        torch.cuda.synchronize()
    elif getattr(device, "type", None) == "mps":
        torch.mps.synchronize()


def time_op(fn: object, device: object, warmup: int = 3, iters: int = 10) -> float:
    """Median seconds per call, after warmup. Median, not mean: one slow
    iteration from a page fault or a clock ramp should not move the answer."""
    times: list[float] = []
    for _ in range(warmup):
        fn()  # type: ignore[operator]
    _sync(device)
    for _ in range(iters):
        start = time.perf_counter()
        fn()  # type: ignore[operator]
        _sync(device)
        times.append(time.perf_counter() - start)
    times.sort()
    return times[len(times) // 2]


def measure_bandwidth(device: object, n_bytes: int = 256 << 20) -> Measurement:
    """Achievable memory bandwidth, from a large streaming copy.

    A copy reads one buffer and writes another, so the traffic is twice the
    buffer size. Using a buffer far larger than any cache is what makes this
    a memory measurement rather than a cache measurement.
    """
    torch = _common.require("torch")
    n = n_bytes // 4
    src = torch.empty(n, dtype=torch.float32, device=device)  # (n,)
    dst = torch.empty_like(src)  # (n,)
    seconds = time_op(lambda: dst.copy_(src), device)
    gbps = (2 * n_bytes / 2**30) / seconds
    return Measurement("memory bandwidth", gbps, "GiB/s", "large streaming copy")


def measure_matmul(device: object, dtype_name: str = "bf16") -> Measurement:
    """Achievable dense throughput from a square matmul.

    Square and large: a 4096-cubed matmul is 137 GFLOPs of work against 100 MB
    of operands, which is far enough past the ridge point that the number
    reflects the multipliers rather than the memory system.
    """
    torch = _common.require("torch")
    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dtypes[dtype_name]
    size = 4096 if getattr(device, "type", "cpu") != "cpu" else 1024

    try:
        a = torch.randn(size, size, dtype=dtype, device=device)  # (n, n)
        b = torch.randn(size, size, dtype=dtype, device=device)  # (n, n)
    except (RuntimeError, TypeError) as exc:
        return Measurement(f"{dtype_name} matmul", 0.0, "TFLOP/s", f"unsupported: {exc}")

    seconds = time_op(lambda: torch.mm(a, b), device)
    tflops = (2.0 * size**3) / seconds / 1e12
    return Measurement(
        f"{dtype_name} matmul", tflops, "TFLOP/s", f"{size}x{size}x{size}"
    )


def ridge_point(tflops: float, gib_per_s: float) -> float:
    """FLOPs per byte at which compute and memory take equally long."""
    if gib_per_s <= 0:
        return float("inf")
    return (tflops * 1e12) / (gib_per_s * 2**30)


def operator_table(model_spec: str, batch: int, seq: int) -> list[list[object]]:
    """Per-operator arithmetic intensity for one config.

    Intensity here is FLOPs per byte of parameter and activation traffic for a
    single forward pass at this shape, which is the quantity the roofline
    compares against the ridge point.
    """
    config = _common.require("llmbook.model.config")
    cfg = (
        config.get_preset(model_spec)
        if model_spec in ("tiny", "small", "medium", "moe")
        else config.GPTConfig.from_yaml(model_spec)
    )
    d = cfg.n_embd
    tokens = batch * seq
    rows: list[list[object]] = []

    def add(name: str, flops: float, bytes_moved: float) -> None:
        intensity = flops / bytes_moved if bytes_moved else float("inf")
        rows.append([name, f"{flops / 1e9:.2f}", f"{bytes_moved / 2**20:.1f}", f"{intensity:.1f}"])

    # A projection reads its weight matrix once and streams tokens through it,
    # so intensity rises with batch and is the reason small batches are slow.
    for name, out_dim in (
        ("q_proj", cfg.n_head * cfg.head_dim),
        ("kv_proj", 2 * cfg.n_kv_heads * cfg.head_dim),
        ("o_proj", d),
    ):
        flops = 2.0 * tokens * d * out_dim
        moved = 2.0 * (d * out_dim + tokens * d + tokens * out_dim)
        add(name, flops, moved)

    n_mat = 3 if cfg.mlp_impl == "swiglu" else 2
    mlp_flops = 2.0 * tokens * d * cfg.hidden_dim * n_mat
    mlp_bytes = 2.0 * (n_mat * d * cfg.hidden_dim + tokens * (d + cfg.hidden_dim))
    add("mlp", mlp_flops, mlp_bytes)

    # Attention scores are the quadratic term. Their intensity is independent
    # of batch, which is why they do not improve with a bigger one.
    attn_flops = 2.0 * batch * cfg.n_head * seq * seq * cfg.head_dim * 2
    attn_bytes = 2.0 * batch * cfg.n_head * (2 * seq * cfg.head_dim + seq * seq)
    add("attention (scores+av)", attn_flops, attn_bytes)

    # Elementwise operators move data and compute almost nothing. They are
    # always memory-bound, at any batch size, on any hardware.
    add("rmsnorm", 4.0 * tokens * d, 2.0 * 2 * tokens * d)
    add("softmax", 5.0 * batch * cfg.n_head * seq * seq, 2.0 * 2 * batch * cfg.n_head * seq * seq)
    add("residual add", float(tokens * d), 2.0 * 3 * tokens * d)
    return rows


def run_collectives(sizes: tuple[int, ...] = COLLECTIVE_SIZES) -> list[list[object]]:
    """All-reduce and all-to-all bandwidth at each message size.

    Requires a launched process group, which is what `torchrun` provides.
    """
    torch = _common.require("torch")
    dist = _common.require("torch.distributed")
    if not dist.is_initialized():
        raise SystemExit(
            "collective sweep needs a process group.\n"
            "  torchrun --nproc-per-node 2 scripts/bench_hardware.py --collectives"
        )
    world = dist.get_world_size()
    device = _common.resolve_device()
    rows: list[list[object]] = []
    for n in sizes:
        buf = torch.ones(n, dtype=torch.float32, device=device)  # (n,)
        # Bind the buffer as a default argument: a bare closure over `buf`
        # would all-reduce whatever the loop variable points at when the
        # lambda runs, which is the last buffer, not this one.
        seconds = time_op(
            lambda b=buf: dist.all_reduce(b), device, warmup=5, iters=20
        )
        # Ring all-reduce moves 2(N-1)/N times the buffer per rank.
        moved = buf.numel() * 4 * 2 * (world - 1) / world
        rows.append(
            [
                f"{n * 4 / 2**20:.2f} MiB",
                "all_reduce",
                f"{seconds * 1e6:.0f}",
                f"{moved / seconds / 2**30:.1f}",
            ]
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bench_hardware.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Runs on CPU, MPS, or CUDA. The collective sweep needs torchrun "
            "and more than one process."
        ),
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--model",
        type=str,
        default="small",
        help="config for the operator intensity table (default: small)",
    )
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seq", type=int, default=1024)
    parser.add_argument(
        "--dtypes",
        nargs="*",
        default=["bf16", "fp16", "fp32"],
        help="matmul dtypes to time",
    )
    parser.add_argument(
        "--collectives",
        action="store_true",
        help="sweep all-reduce bandwidth; requires torchrun",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="smaller buffers and fewer iterations; seconds instead of minutes",
    )
    parser.add_argument(
        "--out", type=str, default=None, help="write a Markdown report here"
    )
    args = parser.parse_args(argv)

    device = _common.resolve_device(args.device)
    print(f"device     {device}")

    if args.collectives:
        rows = run_collectives(COLLECTIVE_SIZES[:3] if args.quick else COLLECTIVE_SIZES)
        _common.print_table(rows, ["message", "op", "usec", "GiB/s"])
        return 0

    measurements = [measure_bandwidth(device, (32 if args.quick else 256) << 20)]
    for dtype in args.dtypes:
        measurements.append(measure_matmul(device, dtype))

    _common.print_table(
        [[m.name, f"{m.value:.2f}", m.unit, m.note] for m in measurements],
        ["measurement", "value", "unit", "note"],
    )

    bandwidth = measurements[0].value
    best = max((m for m in measurements[1:] if m.value > 0), key=lambda m: m.value, default=None)
    ridge = ridge_point(best.value, bandwidth) if best else float("inf")
    print(
        f"\nridge point  {ridge:.1f} FLOP/byte "
        f"({best.name if best else 'n/a'} against measured bandwidth)"
    )
    print(
        "operators below this line are memory-bound: making them compute less "
        "will not help, making them move less will."
    )

    print()
    rows = operator_table(args.model, args.batch, args.seq)
    for row in rows:
        row.append("compute" if float(row[3]) >= ridge else "memory")
    _common.print_table(
        rows, ["operator", "GFLOP", "MiB moved", "FLOP/byte", "bound by"]
    )

    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Hardware report",
            "",
            f"- device: `{device}`",
            f"- ridge point: **{ridge:.1f} FLOP/byte**",
            "",
            "| measurement | value | unit | note |",
            "|---|---|---|---|",
        ]
        lines += [f"| {m.name} | {m.value:.2f} | {m.unit} | {m.note} |" for m in measurements]
        lines += [
            "",
            f"## Operator intensity ({args.model}, batch {args.batch}, seq {args.seq})",
            "",
            "| operator | GFLOP | MiB moved | FLOP/byte | bound by |",
            "|---|---|---|---|---|",
        ]
        lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
        path.write_text("\n".join(lines) + "\n")
        print(f"\nreport written to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
