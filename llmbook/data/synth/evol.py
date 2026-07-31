"""Alias for ``llmbook.data.synth.evolve``.

Chapter 48's "In the repo" section names this module ``evolve.py``, and the
book is the contract a reader follows. This file exists because the
repository's own tooling refers to it as ``evol.py``, and a path that
resolves in one place and not in the other costs a reader more than a
re-export costs the repository.

Everything lives in the other module. Edit that one.
"""

from __future__ import annotations

from llmbook.data.synth import evolve as _impl

globals().update(
    {name: getattr(_impl, name) for name in dir(_impl) if not name.startswith("_")}
)

__all__ = [name for name in dir(_impl) if not name.startswith("_")]
