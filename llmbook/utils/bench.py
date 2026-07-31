"""A timing harness: warmup, repeats, and variance reporting.

Chapter 21 (Efficient Attention and Kernels).

GPU work is asynchronous, so a naive ``time.perf_counter()`` around a kernel
launch measures the launch, not the work. The fix is the one every benchmark
in Part II uses: warm up (so the first, slow, JIT/cache-fill call is not in
the sample), synchronize the device, and take a *median* rather than a mean,
because a single descheduled iteration moves the mean and leaves the median
alone.

:func:`bench` is Chapter 21's printed function, unchanged in signature and
behavior on CUDA, extended to run on CPU/MPS too so this module's own test
suite -- and every reader without a CUDA card -- gets a real, working timer
rather than one that only compiles. :func:`bench_stats` is the superset: the
same measurement, reported with the spread that tells you whether a
difference between two implementations is real or noise.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch


def _synchronize(device: torch.device | None) -> None:
    """Drain whatever queue the accelerator has, or time the queue instead of the work."""
    if device is None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()
    # CPU has no queue to drain; perf_counter around the call is the timing.


def bench(
    fn: Callable[[], Any],
    warmup: int = 10,
    iters: int = 50,
    *,
    device: torch.device | None = None,
) -> float:
    """Median milliseconds per call, with the device queue drained.

    This is Chapter 21's printed benchmarking function. The book's version
    uses ``torch.cuda.Event`` timing, which only exists on CUDA; this one
    keeps the same warmup/iters contract and return value (median
    milliseconds) but times with ``perf_counter`` plus an explicit
    synchronize when ``torch.cuda.Event`` is not available, so the same
    function that benchmarks the Triton kernel on a GPU also benchmarks the
    CPU reference path this repository's test suite actually runs.

    Args:
        fn: Zero-argument callable to time.
        warmup: Calls made and discarded before timing starts.
        iters: Timed calls.
        device: Device to synchronize against. Inferred from CUDA
            availability when omitted.

    Returns:
        Median wall-clock time per call, in milliseconds.
    """
    for _ in range(warmup):
        fn()
    _synchronize(device)

    if device is not None and device.type == "cuda":
        # torch.cuda.Event timing: what Ch21 prints, kept for the case this
        # actually runs on the hardware it was derived for.
        times: list[float] = []
        for _ in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize(device)
            times.append(start.elapsed_time(end))
        return statistics.median(times)

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        _synchronize(device)
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


@dataclass(frozen=True, slots=True)
class BenchResult:
    """Full timing harness output: not just the median, but enough to trust it."""

    name: str
    warmup: int
    iters: int
    median_ms: float
    mean_ms: float
    stdev_ms: float
    min_ms: float
    max_ms: float
    samples_ms: tuple[float, ...]

    @property
    def relative_spread(self) -> float:
        """Coefficient of variation. Above ~0.10, treat small differences as noise."""
        return self.stdev_ms / self.mean_ms if self.mean_ms else 0.0

    def __str__(self) -> str:
        return (
            f"{self.name:<28s} {self.median_ms:8.3f} ms  "
            f"(mean {self.mean_ms:.3f}, sd {self.stdev_ms:.3f}, n={self.iters})"
        )


def bench_stats(
    fn: Callable[[], Any],
    *,
    name: str = "fn",
    warmup: int = 10,
    iters: int = 50,
    device: torch.device | None = None,
) -> BenchResult:
    """Time ``fn`` and report the full distribution, not just one number.

    Superset of :func:`bench`: same warmup/synchronize discipline, but keeps
    every sample so the caller can see the spread. A 5% difference between
    two medians whose runs vary by 20% is not a result -- ``relative_spread``
    on the returned object is what tells you that before you write it down.
    """
    if iters < 2:
        raise ValueError("iters must be at least 2 to report a spread")
    for _ in range(warmup):
        fn()
    _synchronize(device)

    samples: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        _synchronize(device)
        samples.append((time.perf_counter() - t0) * 1e3)

    return BenchResult(
        name=name,
        warmup=warmup,
        iters=iters,
        median_ms=statistics.median(samples),
        mean_ms=statistics.fmean(samples),
        stdev_ms=statistics.stdev(samples),
        min_ms=min(samples),
        max_ms=max(samples),
        samples_ms=tuple(samples),
    )


def compare(results: list[BenchResult]) -> str:
    """A table of results relative to the fastest, with a noise warning."""
    if not results:
        return "no results"
    best = min(r.median_ms for r in results)
    lines = [f"{'implementation':<28s} {'median (ms)':>12s} {'vs best':>9s}"]
    for r in sorted(results, key=lambda x: x.median_ms):
        lines.append(f"{r.name:<28s} {r.median_ms:12.3f} {r.median_ms / best:8.2f}x")
    noisy = [r.name for r in results if r.relative_spread > 0.10]
    if noisy:
        lines.append("")
        lines.append(
            "  spread over 10% in: " + ", ".join(noisy) + " -- treat small differences as noise"
        )
    return "\n".join(lines)


__all__ = ["BenchResult", "bench", "bench_stats", "compare"]
