"""Shared plumbing for the scripts. Imports nothing heavier than the stdlib.

Every entry point in this directory has to answer `--help` on a machine with
no GPU, no CUDA toolkit, and possibly no torch, because that is the state a
reader is in when they are deciding whether they can run it at all. So the
argument parser is built before anything is imported, and the helpers here
are what turn a missing module or a missing accelerator into one sentence
naming what is needed instead of a traceback naming a symbol.

This module deliberately lives beside the scripts rather than inside the
`llmbook` package: importing `llmbook.utils` pulls in torch, and `--help`
should not cost two seconds of import time.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

# What each pending package is for, and which chapter builds it. Used to turn
# an ImportError into a sentence a reader can act on.
CHAPTER_OF: dict[str, str] = {
    "llmbook.distributed": "Chapters 19-20 (distributed and memory-efficient training)",
    "llmbook.eval": "Chapters 23-26 (evaluation)",
    "llmbook.posttrain": "Chapters 27-33, 39, 42 (post-training)",
    "llmbook.rl": "Chapter 32 (reinforcement learning at scale)",
    "llmbook.optimize": "Chapters 38, 40-41 (quantization, pruning, speculation)",
    "llmbook.rag": "Chapter 43 (retrieval-augmented generation)",
    "llmbook.release": "Chapters 50-51 (release and distribution)",
    "llmbook.agent": "Chapter 47 (agentic systems)",
    "llmbook.multimodal": "Chapter 46 (multimodal)",
    "llmbook.serve": "Chapters 34, 36-37 (serving)",
    "llmbook.data.synth": "Chapter 49 (synthetic data)",
}


def add_repo_to_path() -> None:
    """Make `llmbook` importable when running from a source checkout."""
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def require(module: str, *, what: str = "") -> ModuleType:
    """Import a module, or exit with a message naming what is missing.

    The repository is a progressive build and some packages land with the
    chapter that explains them. A script that needs one of those must say so
    plainly rather than failing on an import line the reader did not write.
    """
    add_repo_to_path()
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        top = ".".join(module.split(".")[:2])
        chapter = CHAPTER_OF.get(module) or CHAPTER_OF.get(top)
        lines = [f"cannot import {module}: {exc}"]
        if chapter:
            lines.append(f"  {module} is built in {chapter}.")
            lines.append(
                "  See the status table in README.md for what has landed."
            )
        if what:
            lines.append(f"  This script needs it to {what}.")
        raise SystemExit("\n".join(lines)) from exc


def optional(module: str) -> ModuleType | None:
    """Import a module if it is installed, otherwise return None."""
    add_repo_to_path()
    try:
        return importlib.import_module(module)
    except ImportError:
        return None


def require_accelerator(
    *, min_gpus: int = 1, why: str, allow_mps: bool = False
) -> str:
    """Exit unless the machine has the accelerator this script needs.

    `why` names the work, so the message reads as a hardware requirement
    rather than as a failure: the reader is not doing anything wrong, they are
    on the wrong track for this command.
    """
    torch = require("torch")
    if torch.cuda.is_available() and torch.cuda.device_count() >= min_gpus:
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if allow_mps and mps is not None and mps.is_available():
        return "mps"
    have = torch.cuda.device_count() if torch.cuda.is_available() else 0
    raise SystemExit(
        f"{why} needs at least {min_gpus} CUDA GPU"
        f"{'s' if min_gpus != 1 else ''}; this machine has {have}.\n"
        "  Run `python scripts/check_env.py` to see your track.\n"
        "  The local track can still run the CPU-scale variant of this "
        "chapter; see the Makefile target with the -small or -tiny suffix."
    )


def resolve_device(preferred: str | None = None) -> Any:
    """CUDA, then MPS, then CPU, unless the caller pinned one."""
    torch = require("torch")
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def base_parser(prog: str, description: str, epilog: str = "") -> argparse.ArgumentParser:
    """An ArgumentParser with the flags every script in this repo accepts."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description=description,
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--seed", type=int, default=1337, help="base RNG seed (default: 1337)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="force a device string; default picks cuda, then mps, then cpu",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="output directory or file; defaults are per-script",
    )
    return parser


def artifacts_dir(*parts: str) -> Path:
    """Resolve a path under `artifacts/`, creating it.

    Everything a run produces goes here so `.gitignore` needs one entry and a
    reader can delete the directory without losing anything that is not
    reproducible from a config.
    """
    root = Path(os.environ.get("LLMBOOK_ARTIFACTS", REPO_ROOT / "artifacts"))
    path = root.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_config(path: str | Path | None, **defaults: Any) -> dict[str, Any]:
    """Load a YAML config, falling back to the caller's defaults."""
    if path is None:
        return dict(defaults)
    add_repo_to_path()
    import yaml

    p = Path(path)
    if not p.exists():
        p = REPO_ROOT / "configs" / str(path)
    if not p.exists():
        raise SystemExit(f"config not found: {path}")
    data = yaml.safe_load(p.read_text()) or {}
    merged = dict(defaults)
    merged.update(data)
    return merged


def print_table(rows: list[list[Any]], headers: list[str]) -> str:
    """A fixed-width table. The book prints these, so they must not wrap."""
    cells = [[str(c) for c in row] for row in rows]
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in cells)) if cells else len(headers[i])
        for i in range(len(headers))
    ]
    line = "  ".join(h.ljust(w) for h, w in zip(headers, widths)).rstrip()
    out = [line, "-" * len(line)]
    for row in cells:
        out.append("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip())
    text = "\n".join(out)
    print(text)
    return text
