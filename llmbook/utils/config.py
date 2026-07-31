"""YAML configuration loading with includes and CLI overrides.

Chapter 4 (PyTorch for LLM Development).

Hydra-shaped behaviour without the dependency: a config file may ``include``
others, and any leaf can be overridden from the command line with dotted
keys. The whole resolved config is dumped into the run directory, because a
config you cannot reconstruct is a run you cannot reproduce.
"""

from __future__ import annotations

import ast
import copy
from pathlib import Path
from typing import Any

import yaml

CONFIG_ROOT = Path(__file__).resolve().parents[2] / "configs"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_yaml(path: str | Path, root: Path | None = None) -> dict[str, Any]:
    """Load a YAML file, resolving an ``include:`` list first.

    ``include`` entries are relative to ``configs/`` and are merged in order,
    with the including file winning.
    """
    root = root or CONFIG_ROOT
    p = Path(path)
    if not p.exists() and not p.is_absolute():
        p = root / path
    if not p.exists():
        raise FileNotFoundError(f"config not found: {path}")
    data = yaml.safe_load(p.read_text()) or {}

    includes = data.pop("include", [])
    if isinstance(includes, str):
        includes = [includes]
    merged: dict[str, Any] = {}
    for inc in includes:
        merged = deep_merge(merged, load_yaml(inc, root=root))
    return deep_merge(merged, data)


def _coerce(value: str) -> Any:
    """Turn a CLI string into the obvious Python value."""
    lowered = value.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    if lowered in ("none", "null", "~"):
        return None
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def set_dotted(data: dict[str, Any], key: str, value: Any) -> None:
    """``set_dotted(cfg, "model.n_layer", 12)``."""
    parts = key.split(".")
    node = data
    for part in parts[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            raise TypeError(f"cannot descend into {key!r}: {part} is not a mapping")
    node[parts[-1]] = value


def get_dotted(data: dict[str, Any], key: str, default: Any = None) -> Any:
    node: Any = data
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``key.path=value`` strings from the command line."""
    out = copy.deepcopy(config)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override {item!r} is not key=value")
        key, _, raw = item.partition("=")
        set_dotted(out, key.strip(), _coerce(raw.strip()))
    return out


def load_config(
    *paths: str | Path,
    overrides: list[str] | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Merge several config files left to right, then apply CLI overrides."""
    merged: dict[str, Any] = {}
    for p in paths:
        merged = deep_merge(merged, load_yaml(p, root=root))
    if overrides:
        merged = apply_overrides(merged, overrides)
    return merged


def dump_config(config: dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(config, sort_keys=True, default_flow_style=False))
    return p


def split_known_args(argv: list[str]) -> tuple[list[str], list[str]]:
    """Split ``argv`` into flags and ``key=value`` overrides."""
    flags, overrides = [], []
    for token in argv:
        if "=" in token and not token.startswith("-"):
            overrides.append(token)
        else:
            flags.append(token)
    return flags, overrides
