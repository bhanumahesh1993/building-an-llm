"""Environment inspection and the reproducibility record.

Chapter 4 (PyTorch for LLM Development), Chapter 22 (Infrastructure).

``make check-env`` calls this. It answers the two questions every bug report
should already contain: what hardware is this, and what code is this.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass
class HardwareInfo:
    """What the machine is."""

    platform: str
    python: str
    torch: str
    device: str
    n_gpu: int = 0
    gpu_names: list[str] = field(default_factory=list)
    gpu_memory_gb: list[float] = field(default_factory=list)
    cuda: str | None = None
    mps: bool = False
    cpu_count: int = 0

    def summary(self) -> str:
        lines = [
            f"platform  {self.platform}",
            f"python    {self.python}",
            f"torch     {self.torch}",
            f"device    {self.device}",
            f"cpus      {self.cpu_count}",
        ]
        if self.n_gpu:
            for name, mem in zip(self.gpu_names, self.gpu_memory_gb):
                lines.append(f"gpu       {name} ({mem:.1f} GB)")
            lines.append(f"cuda      {self.cuda}")
        elif self.mps:
            lines.append("mps       available (Apple Silicon unified memory)")
        else:
            lines.append("gpu       none — CPU track; see README hardware guide")
        return "\n".join(lines)


def best_device() -> torch.device:
    """CUDA, then MPS, then CPU. Every script in the repo uses this."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_hardware_info() -> HardwareInfo:
    info = HardwareInfo(
        platform=f"{platform.system()} {platform.release()} ({platform.machine()})",
        python=sys.version.split()[0],
        torch=torch.__version__,
        device=str(best_device()),
        cpu_count=os.cpu_count() or 0,
    )
    if torch.cuda.is_available():
        info.n_gpu = torch.cuda.device_count()
        info.cuda = torch.version.cuda
        for i in range(info.n_gpu):
            props = torch.cuda.get_device_properties(i)
            info.gpu_names.append(props.name)
            info.gpu_memory_gb.append(props.total_memory / 2**30)
    mps = getattr(torch.backends, "mps", None)
    info.mps = bool(mps is not None and mps.is_available())
    return info


def supports_bf16() -> bool:
    """bf16 needs Ampere or newer; fp16 is the fallback, fp32 the floor."""
    if not torch.cuda.is_available():
        return False
    return torch.cuda.is_bf16_supported()


def autocast_dtype(prefer: str = "bf16") -> torch.dtype | None:
    """Resolve the AMP dtype actually usable here.

    Returns ``None`` when autocast should be skipped entirely, which is the
    correct answer on CPU and MPS for the book's model sizes.
    """
    if prefer == "fp32" or not torch.cuda.is_available():
        return None
    if prefer == "bf16":
        return torch.bfloat16 if supports_bf16() else torch.float16
    if prefer == "fp16":
        return torch.float16
    return None


def git_revision(path: str | Path = ".") -> dict[str, Any]:
    """Commit, branch, and dirty flag. Recorded into every checkpoint."""
    out: dict[str, Any] = {"commit": None, "branch": None, "dirty": None}
    try:
        run = lambda args: subprocess.run(  # noqa: E731
            args, cwd=str(path), capture_output=True, text=True, timeout=5, check=False
        )
        commit = run(["git", "rev-parse", "HEAD"])
        if commit.returncode == 0:
            out["commit"] = commit.stdout.strip()
            branch = run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
            out["branch"] = branch.stdout.strip() or None
            status = run(["git", "status", "--porcelain"])
            out["dirty"] = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):  # pragma: no cover
        pass
    return out


def run_record(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """The minimum viable provenance record for a run."""
    record: dict[str, Any] = {
        "hardware": asdict(get_hardware_info()),
        "git": git_revision(Path(__file__).resolve().parents[2]),
        "argv": sys.argv,
        "env": {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("CUDA_", "TORCH", "NCCL_", "RANK", "WORLD_", "LLMBOOK_"))
        },
    }
    if extra:
        record.update(extra)
    return record


def main() -> int:
    """``make check-env``."""
    info = get_hardware_info()
    print(info.summary())
    print()
    print(f"bf16      {'yes' if supports_bf16() else 'no'}")
    git = git_revision(Path(__file__).resolve().parents[2])
    print(f"git       {(git['commit'] or 'unknown')[:12]} ({git['branch']})")
    if os.environ.get("LLMBOOK_JSON"):
        print(json.dumps(run_record(), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
