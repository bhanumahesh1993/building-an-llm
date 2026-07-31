"""Structured logging and experiment tracking.

Chapter 4 (PyTorch for LLM Development).

One rule: a run that did not write down what it did did not happen. Every
trainer step emits a JSON line, and every run writes a ``report.md`` — the
nanochat-style artifact that turns "I think it was around 3.2" into a file
someone else can check.

Weights & Biases and TensorBoard are supported but never required. They are
imported inside the constructor so a laptop with neither installed still runs
the whole book.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_LEVEL = os.environ.get("LLMBOOK_LOG_LEVEL", "INFO").upper()


def get_logger(name: str = "llmbook") -> logging.Logger:
    """A console logger that only configures itself once."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-7s %(name)s %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(_LEVEL)
        logger.propagate = False
    return logger


def is_main_process() -> bool:
    """True on rank 0, or when not running under torchrun at all."""
    return int(os.environ.get("RANK", "0")) == 0


@dataclass
class MetricRecord:
    """One row of the metrics stream."""

    step: int
    values: dict[str, float]
    wall_time: float = field(default_factory=time.time)

    def to_json(self) -> str:
        payload = {"step": self.step, "wall_time": self.wall_time, **self.values}
        return json.dumps(payload, sort_keys=True)


class MetricLogger:
    """Fan-out metric sink: JSONL always, W&B and TensorBoard optionally.

    Args:
        run_dir: Where ``metrics.jsonl`` and ``report.md`` are written.
        backends: Any of ``"jsonl"``, ``"wandb"``, ``"tensorboard"``,
            ``"console"``.
        project: W&B project name.
        run_name: Human-readable run name.
        config: Hyperparameters recorded once at the top of the run.
        rank: Process rank. Non-zero ranks log nothing, which is what you want
            unless you enjoy 512 copies of the same line.
    """

    def __init__(
        self,
        run_dir: str | Path,
        backends: tuple[str, ...] = ("jsonl", "console"),
        project: str = "llmbook",
        run_name: str | None = None,
        config: dict[str, Any] | None = None,
        rank: int = 0,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.rank = rank
        self.enabled = rank == 0
        self.backends = tuple(backends) if self.enabled else ()
        self.run_name = run_name or self.run_dir.name
        self.config = config or {}
        self.log = get_logger("llmbook.metrics")
        self._history: list[MetricRecord] = []
        self._wandb = None
        self._tb = None
        self._fh = None
        self._t0 = time.time()

        if not self.enabled:
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "config.json").write_text(
            json.dumps(self.config, indent=2, default=str) + "\n"
        )
        if "jsonl" in self.backends:
            self._fh = (self.run_dir / "metrics.jsonl").open("a")
        if "wandb" in self.backends:
            try:
                import wandb

                self._wandb = wandb.init(
                    project=project, name=self.run_name, config=self.config
                )
            except Exception as exc:  # pragma: no cover - optional dependency
                self.log.warning("wandb unavailable (%s); continuing without it", exc)
        if "tensorboard" in self.backends:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._tb = SummaryWriter(str(self.run_dir / "tb"))
            except Exception as exc:  # pragma: no cover - optional dependency
                self.log.warning("tensorboard unavailable (%s)", exc)

    def log_metrics(self, step: int, **values: float) -> None:
        if not self.enabled:
            return
        clean = {k: float(v) for k, v in values.items() if v is not None}
        record = MetricRecord(step=step, values=clean)
        self._history.append(record)
        if self._fh is not None:
            self._fh.write(record.to_json() + "\n")
            self._fh.flush()
        if self._wandb is not None:
            self._wandb.log(clean, step=step)
        if self._tb is not None:
            for k, v in clean.items():
                self._tb.add_scalar(k, v, step)
        if "console" in self.backends:
            body = "  ".join(f"{k} {v:.4g}" for k, v in sorted(clean.items()))
            self.log.info("step %-7d %s", step, body)

    def history(self, key: str) -> list[tuple[int, float]]:
        return [(r.step, r.values[key]) for r in self._history if key in r.values]

    def summary(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for record in self._history:
            out.update(record.values)
        return out

    def write_report(self, extra: dict[str, Any] | None = None) -> Path | None:
        """Emit ``report.md``: config, final metrics, and wall time."""
        if not self.enabled:
            return None
        lines = [
            f"# Run report: {self.run_name}",
            "",
            f"- Wall time: {time.time() - self._t0:.1f}s",
            f"- Steps logged: {len(self._history)}",
            "",
            "## Configuration",
            "",
            "```json",
            json.dumps(self.config, indent=2, default=str),
            "```",
            "",
            "## Final metrics",
            "",
            "| metric | value |",
            "| --- | --- |",
        ]
        for k, v in sorted(self.summary().items()):
            lines.append(f"| {k} | {v:.6g} |")
        if extra:
            lines += ["", "## Notes", ""]
            for k, v in extra.items():
                lines.append(f"- **{k}**: {v}")
        path = self.run_dir / "report.md"
        path.write_text("\n".join(lines) + "\n")
        return path

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        if self._tb is not None:
            self._tb.close()
        if self._wandb is not None:  # pragma: no cover - optional dependency
            self._wandb.finish()

    def __enter__(self) -> MetricLogger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.write_report()
        self.close()


@contextmanager
def timed(name: str, logger: logging.Logger | None = None) -> Iterator[dict[str, float]]:
    """Time a block and yield a dict that receives ``elapsed``."""
    log = logger or get_logger()
    out: dict[str, float] = {}
    t0 = time.perf_counter()
    try:
        yield out
    finally:
        out["elapsed"] = time.perf_counter() - t0
        log.debug("%s took %.3fs", name, out["elapsed"])


def format_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} TiB"


def format_count(n: float) -> str:
    for unit in ("", "K", "M", "B", "T"):
        if abs(n) < 1000 or unit == "T":
            return f"{n:.2f}{unit}"
        n /= 1000
    return f"{n:.2f}T"
