"""The training loop, with the parts that are usually left out.

Chapters 14 (The Training Loop) and 17 (Training Stability).

A training loop that only does forward, backward, step is twenty lines and is
not what anybody actually runs. The other four hundred lines here are the ones
that decide whether a two-week run survives:

**Mixed precision.** ``torch.autocast`` on CUDA with bf16 where the hardware
has it, fp16 plus a ``GradScaler`` where it does not, and plain fp32 on CPU
and MPS. bf16 needs no scaler because it has fp32's exponent range; fp16 does,
because its gradients underflow to zero below about 6e-8 and a silently-zero
gradient looks exactly like convergence.

**Gradient accumulation.** The global batch you want rarely fits. Accumulating
``k`` micro-batches gives you the same global batch at ``1/k`` the memory. The
loss must be divided by ``k`` before ``backward()`` -- see the comment in
:meth:`Trainer.train_step`, because that is the single most common bug in this
file's subject area.

**Atomic checkpointing.** Write to a temp file in the same directory, then
``os.replace``. A crash halfway through a 60 GB ``torch.save`` leaves a
truncated file that loads as a confident, wrong tensor or fails to load at
all, and the run that wrote it has already deleted the previous checkpoint.

**Exact resume.** Weights, optimizer state, scheduler position, step counter,
token counter, best loss, every RNG stream, and the dataloader's position.
Miss any one and the loss curve steps at the resume point. The repo's test
suite asserts continuation to 1e-6.

**Divergence rollback.** The Ch17 protocol: if the loss exceeds
``divergence_factor`` times a running median, do not hope it recovers. Restore
the last good checkpoint, skip the batch that caused it, log it, continue.
Most spikes are one bad document -- a repeated token run, a base64 blob -- and
skipping it costs one batch instead of the day it takes to notice the run went
sideways.

**Monitoring.** Gradient norm, per-layer activation RMS, attention-logit
magnitude, tokens/s, MFU, and MoE load-balance CV. These are the six numbers
that tell you a run is dying before the loss does.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import statistics
import time
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from llmbook.model.gpt import GPT, ModelOutput
from llmbook.model.moe import balance_all, load_balance_cv, moe_layers
from llmbook.train.determinism import (
    deterministic_context,
    get_rng_state,
    set_rng_state,
    set_seed,
)
from llmbook.train.optim import OptimizerConfig, build_optimizer
from llmbook.train.schedules import ScheduleConfig, build_scheduler
from llmbook.utils.env import autocast_dtype, best_device
from llmbook.utils.logging import MetricLogger, get_logger

LLMBOOK_VERSION = "1.0.0"

Batch = tuple[Tensor, Tensor] | dict[str, Tensor]


@dataclass
class TrainConfig:
    """Everything the loop needs. Every field has a default.

    Attributes:
        out_dir: Run directory. Checkpoints go in ``out_dir/checkpoints``.
        max_steps: Optimizer steps, not micro-batches.
        batch_size: Sequences per micro-batch, per rank.
        grad_accum_steps: Micro-batches per optimizer step. The global batch
            is ``batch_size * seq_len * grad_accum_steps * world_size``
            tokens.
        seq_len: Context length, used only for token accounting and for the
            demo loaders; the real length comes from the batches.
        grad_clip: Global-norm clip. 1.0 is the near-universal default.
            0 disables it.
        precision: ``fp32``, ``bf16``, or ``fp16``.
        optimizer: Optimizer configuration.
        schedule: LR schedule configuration.
        log_every: Steps between metric lines.
        eval_every: Steps between eval passes. 0 disables.
        ckpt_every: Steps between checkpoints. 0 disables periodic saves.
        keep_last: How many step checkpoints to retain.
        seed: Base seed.
        deterministic: Ask torch for deterministic kernels.
        compile: Wrap the model in ``torch.compile``. Failures are logged and
            the run continues eagerly.
        device: Override device string. ``None`` picks the best available.
        backends: Metric sinks passed to ``MetricLogger``.
        resume: Checkpoint path to resume from before the first step.
        divergence_factor: Loss/median ratio that triggers a rollback.
        peak_flops: Device peak FLOP/s for the MFU calculation. 0 reports
            MFU as 0 rather than inventing a denominator.
        eval_batches: Default batch count for :meth:`Trainer.evaluate`.
        monitor_every: Steps between activation/attention probes. 0 disables.
        run_name: Name recorded in the metric log.
        max_rollbacks: Consecutive divergences tolerated before giving up.
    """

    out_dir: str = "out/run"
    max_steps: int = 100
    batch_size: int = 8
    grad_accum_steps: int = 1
    seq_len: int = 128
    grad_clip: float = 1.0
    precision: str = "fp32"
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    log_every: int = 10
    eval_every: int = 0
    ckpt_every: int = 0
    keep_last: int = 3
    seed: int = 1337
    deterministic: bool = False
    compile: bool = False
    device: str | None = None
    backends: tuple[str, ...] = ("jsonl",)
    resume: str | None = None
    divergence_factor: float = 4.0
    # --- additions beyond the frozen contract; all optional, all defaulted.
    peak_flops: float = 0.0
    eval_batches: int = 20
    monitor_every: int = 0
    run_name: str | None = None
    max_rollbacks: int = 5

    def __post_init__(self) -> None:
        if self.precision not in ("fp32", "bf16", "fp16"):
            raise ValueError(f"unknown precision {self.precision!r}")
        if self.grad_accum_steps < 1:
            raise ValueError("grad_accum_steps must be >= 1")
        if isinstance(self.optimizer, dict):
            self.optimizer = OptimizerConfig(**self.optimizer)
        if isinstance(self.schedule, dict):
            self.schedule = ScheduleConfig(**self.schedule)
        self.backends = tuple(self.backends)


class ActivationMonitor:
    """Forward hooks that sample activation and attention-logit magnitudes.

    Off by default. Hooks are cheap but not free, and the per-head logit probe
    materializes a small score matrix, so it is sampled every ``monitor_every``
    steps rather than every step.

    Two signals, both from Ch17:

    ``activation RMS per layer``
        The residual stream should grow slowly and smoothly with depth. A
        layer whose RMS jumps by an order of magnitude over its neighbours is
        the layer that will overflow first in bf16.

    ``attention logit magnitude``
        Attention entropy collapse announces itself as logits climbing past
        roughly 50-100 before the loss moves at all. This probe reads the
        ``q_proj`` and ``k_proj`` outputs, so it measures the pre-RoPE dot
        product for head 0 over a truncated window. RoPE is a rotation and
        preserves norms, so the magnitude is representative even though the
        exact value is not the post-RoPE one.
    """

    def __init__(self, model: nn.Module, max_positions: int = 64) -> None:
        self.model = model
        self.max_positions = max_positions
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self.layer_rms: dict[str, float] = {}
        self.attn_logit_max: float = 0.0
        self._q: dict[int, Tensor] = {}
        self._k: dict[int, Tensor] = {}
        self.active = False

    def attach(self) -> None:
        """Register hooks. Idempotent."""
        if self._handles:
            return
        from llmbook.model.block import Block

        for name, module in self.model.named_modules():
            if isinstance(module, Block):
                self._handles.append(
                    module.register_forward_hook(self._make_block_hook(name))
                )
            elif isinstance(module, nn.Linear) and name.endswith((".q_proj", ".k_proj")):
                owner = id(module)
                is_q = name.endswith(".q_proj")
                parent_name = name.rsplit(".", 1)[0]
                parent = self.model.get_submodule(parent_name)
                self._handles.append(
                    module.register_forward_hook(
                        self._make_qk_hook(id(parent), is_q, parent)
                    )
                )
                del owner

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    @contextlib.contextmanager
    def sampling(self) -> Iterator[ActivationMonitor]:
        """Enable capture for one forward pass."""
        self.layer_rms.clear()
        self.attn_logit_max = 0.0
        self._q.clear()
        self._k.clear()
        self.active = True
        try:
            yield self
        finally:
            self.active = False
            self._q.clear()
            self._k.clear()

    # ------------------------------------------------------------ the hooks

    def _make_block_hook(self, name: str) -> Any:
        def hook(module: nn.Module, inputs: Any, output: Any) -> None:
            if not self.active:
                return
            tensor = output[0] if isinstance(output, tuple) else output
            self.layer_rms[name] = float(tensor.detach().float().pow(2).mean().sqrt())

        return hook

    def _make_qk_hook(self, key: int, is_q: bool, parent: nn.Module) -> Any:
        def hook(module: nn.Module, inputs: Any, output: Tensor) -> None:
            if not self.active:
                return
            store = self._q if is_q else self._k
            store[key] = output.detach()
            if key in self._q and key in self._k:
                self._score(key, parent)

        return hook

    def _score(self, key: int, parent: nn.Module) -> None:
        q, k = self._q.pop(key), self._k.pop(key)
        head_dim = int(getattr(parent, "head_dim", 0)) or q.shape[-1]
        p = min(self.max_positions, q.shape[1], k.shape[1])
        qs = q[0, :p, :head_dim].float()
        ks = k[0, :p, :head_dim].float()
        logits = (qs @ ks.transpose(0, 1)) / math.sqrt(head_dim)
        self.attn_logit_max = max(self.attn_logit_max, float(logits.abs().max()))


class Trainer:
    """Pretraining loop for a :class:`~llmbook.model.gpt.GPT`.

    Args:
        model: The model. May already be wrapped in DDP or FSDP; the trainer
            unwraps it for state-dict and config access.
        config: Training configuration.
        train_loader: Re-iterable yielding ``(x, y)`` or dicts with
            ``input_ids`` / ``labels`` / optional ``loss_mask``.
        eval_loader: Optional held-out loader.
        logger: Optional ``MetricLogger``. One is created if omitted.
    """

    def __init__(
        self,
        model: GPT | nn.Module,
        config: TrainConfig | None = None,
        train_loader: Iterable[Batch] | None = None,
        eval_loader: Iterable[Batch] | None = None,
        logger: MetricLogger | None = None,
    ) -> None:
        self.config = config or TrainConfig()
        self.log = get_logger("llmbook.train")
        set_seed(self.config.seed, self.config.deterministic)

        self.device = torch.device(self.config.device or best_device())
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.eval_loader = eval_loader

        self.rank = int(os.environ.get("RANK", "0"))
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))

        self.out_dir = Path(self.config.out_dir)
        self.ckpt_dir = self.out_dir / "checkpoints"
        if self.rank == 0:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = build_optimizer(self.unwrapped, self.config.optimizer)
        self.scheduler = build_scheduler(self.optimizer, self.config.schedule)

        # Precision. autocast_dtype returns None on CPU and MPS, which is the
        # correct answer: autocast there is either unsupported or slower than
        # fp32 at the sizes this book trains.
        self.amp_dtype = autocast_dtype(self.config.precision)
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.amp_dtype is torch.float16
        )

        self.step = 0
        self.tokens_seen = 0
        self.best_loss = float("inf")
        self.rollbacks = 0

        self._train_iter: Iterator[Batch] | None = None
        self._loss_window: deque[float] = deque(maxlen=64)
        self._last_good: Path | None = None
        self._t_last = time.perf_counter()
        self._has_moe = bool(moe_layers(self.unwrapped))

        self.monitor = ActivationMonitor(self.unwrapped)
        if self.config.monitor_every > 0:
            self.monitor.attach()

        self._call = self._build_callable()
        self.logger = logger or MetricLogger(
            self.out_dir,
            backends=self.config.backends,
            run_name=self.config.run_name or self.out_dir.name,
            config=self._provenance(),
            rank=self.rank,
        )
        self._owns_logger = logger is None

        if self.config.resume:
            self.load_checkpoint(self.config.resume)

    # ------------------------------------------------------------- plumbing

    @property
    def unwrapped(self) -> nn.Module:
        """The bare model underneath DDP/FSDP/compile wrappers."""
        m = self.model
        for attr in ("module", "_orig_mod"):
            while hasattr(m, attr) and isinstance(getattr(m, attr), nn.Module):
                m = getattr(m, attr)
        return m

    def _build_callable(self) -> Any:
        """Return the callable used for the forward pass.

        ``torch.compile`` raises lazily, on the first call, so the guard here
        only catches construction failures; :meth:`_forward` catches the rest
        and permanently falls back to eager.
        """
        if not self.config.compile:
            return self.model
        try:
            compiled = torch.compile(self.model)
            self._compiled = True
            self.log.info("torch.compile enabled")
            return compiled
        except Exception as exc:  # pragma: no cover - backend dependent
            self.log.warning("torch.compile unavailable (%s); running eagerly", exc)
            self._compiled = False
            return self.model

    def _provenance(self) -> dict[str, Any]:
        cfg = asdict(self.config)
        model_cfg = getattr(self.unwrapped, "config", None)
        if model_cfg is not None and hasattr(model_cfg, "to_dict"):
            cfg["model"] = model_cfg.to_dict()
        cfg["world_size"] = self.world_size
        cfg["device"] = str(self.device)
        cfg["amp_dtype"] = str(self.amp_dtype)
        return cfg

    def _autocast(self) -> Any:
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    def _next_batch(self) -> Batch:
        if self.train_loader is None:
            raise RuntimeError("Trainer has no train_loader")
        if self._train_iter is None:
            self._train_iter = iter(self.train_loader)
        try:
            return next(self._train_iter)
        except StopIteration:
            # Finite loader: start another epoch. Infinite loaders never get
            # here, which is why the epoch counter lives in the loader.
            self._train_iter = iter(self.train_loader)
            return next(self._train_iter)

    def _unpack(self, batch: Batch) -> tuple[Tensor, Tensor, Tensor | None]:
        """Accept ``(x, y)`` tuples or ``input_ids``/``labels`` dicts."""
        if isinstance(batch, dict):
            x = batch["input_ids"]
            y = batch.get("labels", batch.get("targets"))
            mask = batch.get("loss_mask")
            if y is None:
                raise KeyError("batch dict needs 'labels' (or 'targets')")
        else:
            x, y = batch[0], batch[1]
            mask = batch[2] if len(batch) > 2 else None  # type: ignore[index]
        x = x.to(self.device, non_blocking=True)
        y = y.to(self.device, non_blocking=True)
        if mask is not None:
            mask = mask.to(self.device, non_blocking=True)
        return x, y, mask

    def _forward(self, x: Tensor, y: Tensor, mask: Tensor | None) -> ModelOutput:
        try:
            return self._call(x, y, loss_mask=mask)
        except Exception as exc:
            if self._call is self.model:
                raise
            self.log.warning("compiled forward failed (%s); falling back to eager", exc)
            self._call = self.model
            return self._call(x, y, loss_mask=mask)

    # ------------------------------------------------------------ one step

    def train_step(self, batch: Batch) -> dict[str, float]:
        """One optimizer step, including all gradient accumulation.

        ``batch`` is the first micro-batch. When ``grad_accum_steps > 1`` the
        remaining micro-batches are pulled from the train loader, so this
        method always corresponds to exactly one optimizer step and one entry
        in the loss curve.

        Returns:
            ``loss``, ``lm_loss``, ``aux_loss``, ``grad_norm``, ``lr``, and
            ``tokens``.
        """
        model = self.model
        model.train()
        accum = self.config.grad_accum_steps
        self.optimizer.zero_grad(set_to_none=True)

        totals = {"loss": 0.0, "lm_loss": 0.0, "aux_loss": 0.0}
        tokens = 0
        probe = self.config.monitor_every > 0 and self.step % self.config.monitor_every == 0

        for micro in range(accum):
            data = batch if micro == 0 else self._next_batch()
            x, y, mask = self._unpack(data)

            # DDP synchronizes gradients inside backward(). Doing that on
            # every micro-batch sends the same bucket k times for one step;
            # no_sync accumulates locally and communicates once, cutting
            # gradient traffic by a factor of grad_accum_steps.
            sync_ctx: Any = contextlib.nullcontext()
            if micro < accum - 1 and hasattr(model, "no_sync"):
                sync_ctx = model.no_sync()

            with sync_ctx:
                with self._autocast():
                    if probe and micro == 0:
                        with self.monitor.sampling():
                            out = self._forward(x, y, mask)
                    else:
                        out = self._forward(x, y, mask)
                    assert out.loss is not None
                    # THE bug. Each backward() adds into .grad, so after k
                    # micro-batches the gradient is the SUM of k mean losses,
                    # i.e. k times too large. Dividing here makes the
                    # accumulated gradient the mean over the whole global
                    # batch, which is what a single large batch would have
                    # produced. Skip it and your effective learning rate is
                    # silently multiplied by grad_accum_steps -- the run does
                    # not crash, it just trains worse than the unaccumulated
                    # baseline and nobody can say why.
                    loss = out.loss / accum
                self._backward(loss)

            totals["loss"] += float(loss.detach())
            if out.lm_loss is not None:
                totals["lm_loss"] += float(out.lm_loss.detach()) / accum
            if out.aux_loss is not None:
                totals["aux_loss"] += float(out.aux_loss.detach()) / accum
            tokens += int(x.numel())

        grad_norm = self._clip_gradients()
        lr = float(self.optimizer.param_groups[0]["lr"])
        self._optimizer_step()
        self.scheduler.step()

        # The aux-free MoE bias update is not a gradient step, so it runs
        # after the optimizer and reads the load from the forward pass that
        # just happened (Ch44).
        if self._has_moe:
            balance_all(self.unwrapped)

        self.tokens_seen += tokens * self.world_size
        metrics = {
            **totals,
            "grad_norm": grad_norm,
            "lr": lr,
            "tokens": float(tokens * self.world_size),
        }
        return metrics

    def _backward(self, loss: Tensor) -> None:
        if self.scaler.is_enabled():
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

    def _clip_gradients(self) -> float:
        """Clip by global norm, returning the norm *before* clipping.

        The pre-clip norm is the number worth logging. A clipped norm is
        always <= grad_clip by construction and therefore tells you nothing;
        the raw norm is the one that spikes an order of magnitude two hundred
        steps before the loss does.
        """
        if self.scaler.is_enabled():
            # Unscale first or the norm you measure is the fp16 loss scale,
            # not the gradient.
            self.scaler.unscale_(self.optimizer)
        params = [p for p in self.model.parameters() if p.grad is not None]
        if not params:
            return 0.0
        if self.config.grad_clip and self.config.grad_clip > 0:
            total = torch.nn.utils.clip_grad_norm_(params, self.config.grad_clip)
        else:
            total = torch.nn.utils.get_total_norm([p.grad for p in params])
        return float(total)

    def _optimizer_step(self) -> None:
        if self.scaler.is_enabled():
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

    # --------------------------------------------------------------- driver

    def train(self) -> dict[str, float]:
        """Run until ``max_steps``. Returns the final metrics dict."""
        if self.train_loader is None:
            raise RuntimeError("Trainer.train() needs a train_loader")
        metrics: dict[str, float] = {}
        self._t_last = time.perf_counter()

        while self.step < self.config.max_steps:
            batch = self._next_batch()
            metrics = self.train_step(batch)
            loss = metrics["loss"]

            if self._is_divergent(loss) and self._handle_divergence(loss):
                continue

            self._loss_window.append(loss)
            self.step += 1

            now = time.perf_counter()
            dt = now - self._t_last
            self._t_last = now

            if self.config.log_every and self.step % self.config.log_every == 0:
                self._log_step(metrics, dt)
            if self.config.eval_every and self.step % self.config.eval_every == 0:
                self._run_eval()
            if self.config.ckpt_every and self.step % self.config.ckpt_every == 0:
                self.save_checkpoint(tag=f"step{self.step:08d}")

        if self.config.eval_every:
            self._run_eval()
        final = {**metrics, "step": float(self.step), "tokens_seen": float(self.tokens_seen)}
        if self._owns_logger:
            self.logger.write_report({"rollbacks": self.rollbacks})
            self.logger.close()
        return final

    def _log_step(self, metrics: dict[str, float], dt: float) -> None:
        tokens = metrics.get("tokens", 0.0)
        payload = dict(metrics)
        payload["tokens_per_s"] = tokens / dt if dt > 0 else 0.0
        payload["mfu"] = self._mfu(int(tokens), dt)
        payload["ms_per_step"] = dt * 1000.0
        if self._has_moe:
            payload["moe_cv"] = load_balance_cv(self.unwrapped)
        if self.config.monitor_every and self.monitor.layer_rms:
            rms = list(self.monitor.layer_rms.values())
            payload["act_rms_max"] = max(rms)
            payload["act_rms_last"] = rms[-1]
            payload["attn_logit_max"] = self.monitor.attn_logit_max
        payload.pop("tokens", None)
        self.logger.log_metrics(self.step, **payload)

    def _mfu(self, tokens: int, dt: float) -> float:
        peak = self.config.peak_flops
        if peak <= 0 or dt <= 0:
            return 0.0
        model = self.unwrapped
        if not hasattr(model, "estimate_mfu"):
            return 0.0
        return float(model.estimate_mfu(tokens, dt, peak * self.world_size))

    def _run_eval(self) -> None:
        if self.eval_loader is None:
            return
        stats = self.evaluate(self.config.eval_batches)
        self.logger.log_metrics(self.step, **{f"eval_{k}": v for k, v in stats.items()})
        if stats["loss"] < self.best_loss:
            self.best_loss = stats["loss"]
            self.save_checkpoint(tag="best")

    # ----------------------------------------------------------- divergence

    def _is_divergent(self, loss: float) -> bool:
        """Ch17: compare against a running median, not the previous step.

        The median is robust to the spike itself. A running *mean* gets
        dragged upward by the very value you are testing, so a big enough
        spike makes its own threshold and never fires.
        """
        if not math.isfinite(loss):
            return True
        if len(self._loss_window) < 8:
            return False
        median = statistics.median(self._loss_window)
        return loss > self.config.divergence_factor * median

    def _handle_divergence(self, loss: float) -> bool:
        """Roll back and skip the offending batch. True if the step is voided."""
        self.rollbacks += 1
        median = statistics.median(self._loss_window) if self._loss_window else float("nan")
        self.log.warning(
            "divergence at step %d: loss %.4f vs median %.4f (x%.1f)",
            self.step,
            loss,
            median,
            loss / median if median else float("inf"),
        )
        self.logger.log_metrics(
            self.step, divergence_loss=loss, divergence_median=median
        )
        if self.rollbacks > self.config.max_rollbacks:
            raise RuntimeError(
                f"{self.rollbacks} divergences at step {self.step}; the run is not "
                "recoverable by rollback. Lower the learning rate or check the data."
            )
        if self._last_good is not None and self._last_good.exists():
            self.load_checkpoint(self._last_good)
            # Skip past the batch that blew up. The loader state came back
            # with the checkpoint, so without this we would feed it again and
            # loop forever on the same poisoned document.
            for _ in range(self.config.grad_accum_steps):
                with contextlib.suppress(StopIteration):
                    self._next_batch()
            return True
        # No checkpoint yet: the best we can do is drop the step's gradients
        # and move on. Nothing was applied that we can undo.
        self.optimizer.zero_grad(set_to_none=True)
        return True

    # ---------------------------------------------------------- evaluation

    def evaluate(self, max_batches: int = 20) -> dict[str, float]:
        """Mean loss and perplexity over the eval loader.

        Runs inside :func:`deterministic_context` so the eval pass does not
        advance the training RNG stream. Without that, a run that evaluates
        every 100 steps and one that evaluates every 500 diverge from each
        other for no reason anybody can find.
        """
        if self.eval_loader is None:
            return {"loss": float("nan"), "ppl": float("nan")}
        was_training = self.model.training
        self.model.eval()
        total, count = 0.0, 0
        with deterministic_context(), torch.no_grad():
            for i, batch in enumerate(self.eval_loader):
                if i >= max_batches:
                    break
                x, y, mask = self._unpack(batch)
                with self._autocast():
                    out = self._forward(x, y, mask)
                loss = out.lm_loss if out.lm_loss is not None else out.loss
                assert loss is not None
                total += float(loss)
                count += 1
        if was_training:
            self.model.train()
        mean = total / count if count else float("nan")
        # Clamp before exp: a diverged model gives loss 20+, and exp(20+) is
        # an inf that poisons every downstream average.
        ppl = math.exp(min(mean, 20.0)) if math.isfinite(mean) else float("inf")
        return {"loss": mean, "ppl": ppl}

    # --------------------------------------------------------- checkpoints

    def state_dict(self) -> dict[str, Any]:
        """The full resume payload. See the contract in the module docstring."""
        model_cfg = getattr(self.unwrapped, "config", None)
        loader_state = None
        if hasattr(self.train_loader, "state_dict"):
            loader_state = self.train_loader.state_dict()
        return {
            "model": self.unwrapped.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "best_loss": self.best_loss,
            "rng": get_rng_state(),
            "config": asdict(self.config),
            "model_config": model_cfg.to_dict() if model_cfg is not None else None,
            "loader_state": loader_state,
            "llmbook_version": LLMBOOK_VERSION,
            "scaler": self.scaler.state_dict() if self.scaler.is_enabled() else None,
        }

    def save_checkpoint(self, path: str | Path | None = None, *, tag: str = "latest") -> Path:
        """Write a checkpoint atomically and rotate the old ones.

        The write goes to ``<path>.tmp`` **in the same directory** and is then
        moved with ``os.replace``, which is atomic on POSIX and on Windows for
        a same-volume rename. Two reasons this matters more than it sounds:

        1. A crash, an OOM-kill, or a preemption in the middle of a multi-
           gigabyte ``torch.save`` leaves a truncated file. A truncated
           checkpoint is worse than no checkpoint, because the run that made
           it has usually already rotated away the last good one, and you
           discover the corruption only when you try to resume.
        2. A same-directory temp file guarantees the rename stays on one
           filesystem. ``/tmp`` is often a different mount, and a cross-device
           ``os.replace`` raises instead of being atomic.

        Args:
            path: Explicit destination. Defaults to
                ``out_dir/checkpoints/<tag>.pt``.
            tag: Name used when ``path`` is omitted.

        Returns:
            The path written.
        """
        target = Path(path) if path is not None else self.ckpt_dir / f"{tag}.pt"
        if self.rank != 0:
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        torch.save(self.state_dict(), tmp)
        os.replace(tmp, target)

        self._last_good = target
        if tag.startswith("step"):
            latest = self.ckpt_dir / "latest.pt"
            shutil.copyfile(target, latest.with_name(latest.name + ".tmp"))
            os.replace(latest.with_name(latest.name + ".tmp"), latest)
            self._rotate()
        (self.ckpt_dir / "meta.json").write_text(
            json.dumps(
                {
                    "step": self.step,
                    "tokens_seen": self.tokens_seen,
                    "best_loss": self.best_loss,
                    "last": target.name,
                },
                indent=2,
            )
            + "\n"
        )
        return target

    def _rotate(self) -> None:
        """Keep only the newest ``keep_last`` step checkpoints."""
        if self.config.keep_last <= 0:
            return
        steps = sorted(self.ckpt_dir.glob("step*.pt"))
        for old in steps[: max(len(steps) - self.config.keep_last, 0)]:
            with contextlib.suppress(OSError):
                old.unlink()

    def load_checkpoint(self, path: str | Path) -> None:
        """Restore everything needed for the loss curve to continue.

        ``weights_only=False`` is required because the RNG payload holds
        NumPy and Python generator state, which is not a tensor. Only load
        checkpoints you produced.
        """
        p = Path(path)
        if p.is_dir():
            p = p / "latest.pt"
        state = torch.load(p, map_location=self.device, weights_only=False)

        self.unwrapped.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.step = int(state["step"])
        self.tokens_seen = int(state["tokens_seen"])
        self.best_loss = float(state["best_loss"])
        set_rng_state(state.get("rng", {}))
        if state.get("scaler") is not None and self.scaler.is_enabled():
            self.scaler.load_state_dict(state["scaler"])

        loader_state = state.get("loader_state")
        if loader_state is not None and hasattr(self.train_loader, "load_state_dict"):
            self.train_loader.load_state_dict(loader_state)
        # Drop the live iterator so the next batch is drawn from the restored
        # loader position rather than from the generator we were part-way
        # through. Forgetting this is the subtle version of "resume worked but
        # the data is off by half an epoch".
        self._train_iter = None
        self._last_good = p
        self.log.info(
            "resumed from %s at step %d (%d tokens seen)",
            p,
            self.step,
            self.tokens_seen,
        )

    def close(self) -> None:
        self.monitor.detach()
        if self._owns_logger:
            self.logger.close()

    def __repr__(self) -> str:
        return (
            f"Trainer(step={self.step}, tokens={self.tokens_seen}, "
            f"device={self.device}, precision={self.config.precision})"
        )


__all__ = ["ActivationMonitor", "Batch", "TrainConfig", "Trainer"]
