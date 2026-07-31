#!/usr/bin/env python3
"""Report what this machine is and which of the book's three tracks it is on.

Chapter 1 (What Is an LLM?) tells readers to run this before anything else,
so it has to work on a bare CPU laptop with nothing installed but the four
core dependencies. It therefore imports torch lazily and survives its absence:
a reader whose install is broken needs a diagnosis, not a traceback.

    python scripts/check_env.py
    python scripts/check_env.py --json
    python scripts/check_env.py --require cloud    # exit 1 below that track

The three tracks come from the README's hardware table and are the vocabulary
every later chapter uses to say what it needs:

    local     consumer GPU, Apple Silicon, or CPU
    cloud     one to eight datacentre GPUs (40 GB or more each)
    research  multiple nodes with a real interconnect
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Track ordering, weakest first. `--require` compares against this.
TRACKS = ("local", "cloud", "research")

# A datacentre part is distinguished from a consumer one by memory, not by
# name: an 80 GB A100 and an 80 GB H100 differ in speed, but what decides
# whether a 7B model fits is the number below.
DATACENTRE_GPU_GIB = 40.0

MIN_PYTHON = (3, 11)
MIN_TORCH = (2, 4)


@dataclass
class EnvReport:
    """Everything `make check-env` prints, in a form that also serialises."""

    python: str
    python_ok: bool
    executable: str
    in_venv: bool
    platform: str
    machine: str
    cpu_count: int
    host_memory_gib: float | None
    host_memory_available_gib: float | None
    torch: str | None
    torch_ok: bool
    accelerator: str
    accelerator_detail: str
    n_gpu: int
    gpu_memory_gib: list[float] = field(default_factory=list)
    cuda: str | None = None
    bf16: bool = False
    world_size: int = 1
    n_nodes: int = 1
    track: str = "local"
    findings: list[str] = field(default_factory=list)
    packages: dict[str, str | None] = field(default_factory=dict)
    git_commit: str | None = None


def host_memory_gib() -> tuple[float | None, float | None]:
    """Total and available host RAM, without adding a psutil dependency.

    `SC_PHYS_PAGES` is not in POSIX but is present on Linux and macOS, which
    is every platform this book supports. Windows readers are told to use WSL,
    where the Linux path applies.
    """
    total: float | None = None
    available: float | None = None
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        total = os.sysconf("SC_PHYS_PAGES") * page / 2**30
    except (ValueError, OSError, AttributeError):
        pass

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) / 2**20  # kB -> GiB
                break
    elif sys.platform == "darwin":
        # vm_stat reports free + inactive + speculative pages; on macOS the
        # "available" number a user cares about is closer to that sum than to
        # free alone, because inactive pages are reclaimable on demand.
        try:
            out = subprocess.run(
                ["vm_stat"], capture_output=True, text=True, timeout=5, check=False
            ).stdout
            page_size = 4096
            counts: dict[str, int] = {}
            for line in out.splitlines():
                if "page size of" in line:
                    page_size = int(line.split("page size of")[1].split()[0])
                elif ":" in line:
                    key, _, value = line.partition(":")
                    digits = value.strip().rstrip(".")
                    if digits.isdigit():
                        counts[key.strip()] = int(digits)
            free = (
                counts.get("Pages free", 0)
                + counts.get("Pages inactive", 0)
                + counts.get("Pages speculative", 0)
            )
            if free:
                available = free * page_size / 2**30
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return total, available


def _version_tuple(text: str) -> tuple[int, ...]:
    """Leading numeric components of a version string, e.g. '2.4.1+cu121'."""
    parts: list[int] = []
    for chunk in text.replace("+", ".").split("."):
        if chunk.isdigit():
            parts.append(int(chunk))
        else:
            break
    return tuple(parts)


def _package_versions() -> dict[str, str | None]:
    """Versions of the optional extras, so a reader can see what is missing."""
    from importlib.metadata import PackageNotFoundError, version

    names = [
        "numpy",
        "pyyaml",
        "tqdm",
        "fastapi",
        "uvicorn",
        "safetensors",
        "transformers",
        "datasets",
        "vllm",
        "triton",
        "bitsandbytes",
    ]
    out: dict[str, str | None] = {}
    for name in names:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def classify_track(n_gpu: int, gpu_memory_gib: list[float], n_nodes: int) -> str:
    """Map hardware onto the book's three tracks.

    The rule is deliberately coarse. Its job is to tell a reader which of
    three sets of instructions to follow, and a wrong answer at the boundary
    costs them one command, not a run.
    """
    if n_nodes > 1:
        return "research"
    big = [m for m in gpu_memory_gib if m >= DATACENTRE_GPU_GIB]
    if len(big) >= 8:
        # Eight datacentre GPUs in one box is the top of the cloud track and
        # the bottom of the research one. The interconnect decides, and a
        # single node cannot have one, so it stays cloud.
        return "cloud"
    if big:
        return "cloud"
    if n_gpu:
        return "local"
    return "local"


def collect() -> EnvReport:
    """Gather everything. Never raises; a broken install is a finding."""
    total_mem, avail_mem = host_memory_gib()
    findings: list[str] = []

    python_ok = sys.version_info[:2] >= MIN_PYTHON
    if not python_ok:
        findings.append(
            f"python {platform.python_version()} is below the required "
            f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]}; the repo uses match statements "
            "and PEP 604 unions"
        )

    report = EnvReport(
        python=platform.python_version(),
        python_ok=python_ok,
        executable=sys.executable,
        in_venv=sys.prefix != sys.base_prefix,
        platform=f"{platform.system()} {platform.release()}",
        machine=platform.machine(),
        cpu_count=os.cpu_count() or 0,
        host_memory_gib=total_mem,
        host_memory_available_gib=avail_mem,
        torch=None,
        torch_ok=False,
        accelerator="none",
        accelerator_detail="CPU only",
        n_gpu=0,
    )

    if not report.in_venv:
        findings.append(
            "not running inside a virtualenv; `pip install -e .` will write "
            "into the system Python"
        )

    try:
        import torch
    except ImportError as exc:
        findings.append(f"torch is not importable ({exc}); run `pip install -e .`")
        report.findings = findings
        report.packages = _package_versions()
        report.git_commit = _git_commit()
        return report

    report.torch = torch.__version__
    report.torch_ok = _version_tuple(torch.__version__) >= MIN_TORCH
    if not report.torch_ok:
        findings.append(
            f"torch {torch.__version__} is below the pinned floor "
            f"{MIN_TORCH[0]}.{MIN_TORCH[1]}; scaled_dot_product_attention's "
            "GQA path and torch.compile defaults both changed in 2.4"
        )

    if torch.cuda.is_available():
        report.accelerator = "cuda"
        report.n_gpu = torch.cuda.device_count()
        report.cuda = torch.version.cuda
        names = []
        for i in range(report.n_gpu):
            props = torch.cuda.get_device_properties(i)
            report.gpu_memory_gib.append(props.total_memory / 2**30)
            names.append(props.name)
        unique = sorted(set(names))
        report.accelerator_detail = ", ".join(
            f"{names.count(n)}x {n} ({report.gpu_memory_gib[names.index(n)]:.1f} GiB)"
            for n in unique
        )
        report.bf16 = torch.cuda.is_bf16_supported()
        if not report.bf16:
            findings.append(
                "this GPU has no bf16; the book's configs default to it, so "
                "set precision: fp16 and expect to need loss scaling"
            )
    elif getattr(torch.backends, "mps", None) is not None and (
        torch.backends.mps.is_available()
    ):
        report.accelerator = "mps"
        report.accelerator_detail = "Apple Silicon (unified memory)"
        findings.append(
            "MPS has no bf16 autocast and no FlashAttention; the trainer runs "
            "in fp32 here, which is correct but roughly 2x slower"
        )
    else:
        report.accelerator_detail = "CPU only"

    report.world_size = int(os.environ.get("WORLD_SIZE", "1") or 1)
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "0") or 0)
    if local_world > 0:
        report.n_nodes = max(1, report.world_size // local_world)
    elif os.environ.get("SLURM_NNODES"):
        report.n_nodes = int(os.environ["SLURM_NNODES"])

    report.track = classify_track(report.n_gpu, report.gpu_memory_gib, report.n_nodes)

    if report.accelerator == "none" and total_mem is not None and total_mem < 8:
        findings.append(
            f"{total_mem:.1f} GiB of host RAM is below the 8 GiB the CPU "
            "training examples assume; reduce batch_size in "
            "configs/train/local.yaml"
        )

    report.findings = findings
    report.packages = _package_versions()
    report.git_commit = _git_commit()
    return report


def render(report: EnvReport, verbose: bool = False) -> str:
    """The human-readable form. This is what the book prints."""
    def gib(value: float | None) -> str:
        return "unknown" if value is None else f"{value:.1f} GiB"

    lines = [
        "llmbook environment check",
        "=" * 52,
        f"{'python':<14}{report.python}"
        + ("" if report.python_ok else "   BELOW MINIMUM 3.11"),
        f"{'interpreter':<14}{report.executable}",
        f"{'virtualenv':<14}{'yes' if report.in_venv else 'no'}",
        f"{'platform':<14}{report.platform} ({report.machine})",
        f"{'torch':<14}{report.torch or 'NOT INSTALLED'}",
        f"{'accelerator':<14}{report.accelerator}: {report.accelerator_detail}",
        f"{'cpus':<14}{report.cpu_count}",
        f"{'host memory':<14}{gib(report.host_memory_gib)} total, "
        f"{gib(report.host_memory_available_gib)} available",
    ]
    if report.n_gpu:
        total_gpu = sum(report.gpu_memory_gib)
        lines.append(
            f"{'gpu memory':<14}{total_gpu:.1f} GiB across {report.n_gpu} device"
            f"{'s' if report.n_gpu != 1 else ''}   cuda {report.cuda}"
        )
        lines.append(f"{'bf16':<14}{'yes' if report.bf16 else 'no'}")
    if report.world_size > 1:
        lines.append(
            f"{'distributed':<14}world_size={report.world_size} "
            f"nodes={report.n_nodes}"
        )
    if report.git_commit:
        lines.append(f"{'git':<14}{report.git_commit}")

    lines += ["", f"{'track':<14}{report.track}", "", TRACK_NOTES[report.track]]

    if verbose:
        lines += ["", "optional packages"]
        for name, version in sorted(report.packages.items()):
            lines.append(f"  {name:<16}{version or '-'}")

    if report.findings:
        lines += ["", "findings"]
        lines += [f"  * {f}" for f in report.findings]
    else:
        lines += ["", "no findings; this environment is ready"]
    return "\n".join(lines)


TRACK_NOTES = {
    "local": (
        "The local track runs both single-file models, the tokenizer, the\n"
        "data pipeline, the whole test suite, and 5M-125M parameter training.\n"
        "Start with:  python part1_bigram/bigram.py  then  make test"
    ),
    "cloud": (
        "The cloud track runs 125M-1.5B dense models, a small MoE, and the\n"
        "supervised and preference tuning of Part II.\n"
        "Start with:  make train-small  then  make sft-small"
    ),
    "research": (
        "The research track runs 1B+ dense models, multi-node distributed\n"
        "training, and reinforcement learning at scale.\n"
        "Start with:  make bench-collectives  then  make train-fsdp"
    ),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="check_env.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Run this before anything else. It never needs an accelerator.",
    )
    parser.add_argument(
        "--json", action="store_true", help="emit the report as JSON on stdout"
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="also list optional package versions",
    )
    parser.add_argument(
        "--require",
        choices=TRACKS,
        default=None,
        help="exit non-zero if the machine is below this track",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit non-zero if there is any finding at all",
    )
    args = parser.parse_args(argv)

    report = collect()
    if args.json:
        print(json.dumps(asdict(report), indent=2, default=str))
    else:
        print(render(report, verbose=args.verbose))

    if not report.python_ok or report.torch is None:
        return 1
    if args.require and TRACKS.index(report.track) < TRACKS.index(args.require):
        print(
            f"\nrequired track {args.require!r}, detected {report.track!r}",
            file=sys.stderr,
        )
        return 1
    if args.strict and report.findings:
        return 1
    return 0


def summary() -> dict[str, Any]:
    """Programmatic entry point, used by tests/test_env.py."""
    return asdict(collect())


if __name__ == "__main__":
    raise SystemExit(main())
