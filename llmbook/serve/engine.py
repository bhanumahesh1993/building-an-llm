"""The continuous-batching inference engine.

Chapter 36 (Production LLM Serving).

Static batching forms a batch at admission and runs it to completion, so a
slot whose sequence stopped at step 3 sits idle until step 12 and every queued
request waits outside that whole time. Continuous batching, also called
iteration-level scheduling, moves the decision to the engine step: before each
step the scheduler rebuilds the running set, finished sequences leave, queued
sequences with enough free KV blocks join, and the step runs over whatever
that produced. Nothing got faster. The scheduler was allowed to look more
often.

Two prerequisites come from Chapter 35 and are why paging and continuous
batching arrived together: sequences in one step have different lengths, and
sequences join and leave constantly, so the KV allocator must hand out and
reclaim memory in small fixed units without fragmenting. This module builds on
``llmbook/model/kv_cache.py``'s ``PagedKVCache`` rather than reimplementing it.

Three scheduling decisions happen every step, and each is where production
behaviour is decided:

**Admission.** A queued request needs blocks for its prompt plus headroom.
Admitting whenever a block is free fills the pool and forces preemption a few
steps later, so ``EngineConfig.admission_reserve_blocks`` holds a reserve — a
running sequence that cannot allocate its next block is more expensive to fix
than a queued sequence that waits one more step.

**Prefill against decode.** A 4,000-token prompt at 300 ms shows up as a
300 ms hole in every other user's stream, with no cause the user can see.
Chunked prefill caps the tokens any step may process, so inter-token latency
becomes a function of ``max_tokens_per_step`` rather than of the longest
prompt anybody sends. Setting the budget equal to the batch size disables
chunking entirely, which is a useful thing to be able to do in an experiment.

**Preemption.** Recompute drops the victim's blocks and re-prefills it later;
swap copies them to host memory. Recompute usually wins, because prefill is
compute-bound and fast while a swap moves the same bytes over PCIe at a small
fraction of HBM bandwidth. Preemption in steady state is a signal that
admission is overcommitting; it is a safety valve whose firing rate belongs on
the dashboard, not a mechanism you tune to run frequently.

Sources: PagedAttention (Kwon et al., arXiv:2309.06180) for the paged cache,
continuous batching, and both preemption policies; SGLang (Zheng et al.,
arXiv:2312.07104) for prefix reuse as the dominant factor in multi-turn TTFT.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import torch
from torch import Tensor

from llmbook.model.gpt import GPT
from llmbook.model.kv_cache import PagedKVCache
from llmbook.serve.sampler import SamplingParams, sample_from_logits


class SeqState(StrEnum):
    """Where a sequence is in its life. ``str`` so it logs readably."""

    WAITING = "waiting"
    RUNNING = "running"
    PREEMPTED = "preempted"
    FINISHED = "finished"
    ABORTED = "aborted"


class PreemptionPolicy(StrEnum):
    RECOMPUTE = "recompute"
    SWAP = "swap"


@dataclass(frozen=True)
class StepMetrics:
    """One row per engine step; the whole dashboard derives from this."""
    step_id: int
    n_running: int              # sequences decoding
    n_waiting: int              # requests queued
    n_prefill_tokens: int       # this step's chunked-prefill work
    kv_utilization: float       # allocated blocks / total blocks
    preempted: int              # victims this step
    step_seconds: float


@dataclass
class StepOutput:
    """What one sequence produced this step."""

    seq_id: int
    request_id: str
    token_id: int | None
    finished: bool = False
    finish_reason: str | None = None


@dataclass
class EngineConfig:
    """The two numbers that decide the engine's scheduling behaviour.

    Attributes:
        max_tokens_per_step: The chunked-prefill budget. Bounds inter-token
            latency directly; set it from the ITL SLO.
        max_running: Cap on concurrently decoding sequences.
        block_size: Tokens per KV block.
        n_blocks: Pool size. With ``block_size``, this is the whole memory
            budget for the cache.
        admission_reserve_blocks: Blocks never handed to a new admission.
        preemption: ``recompute`` or ``swap``.
        max_model_len: Context limit. Chapter 37's validator checks
            ``n_prompt + max_tokens <= max_model_len`` *before* the GPU.
        dtype: Cache storage dtype.
    """

    max_tokens_per_step: int = 256
    max_running: int = 16
    block_size: int = 16
    n_blocks: int = 256
    admission_reserve_blocks: int = 4
    preemption: PreemptionPolicy = PreemptionPolicy.RECOMPUTE
    max_model_len: int = 1024
    dtype: torch.dtype = torch.float32


@dataclass
class Request:
    """What arrives at the queue."""

    request_id: str
    prompt_ids: list[int]
    params: SamplingParams = field(default_factory=SamplingParams)
    arrival_time: float = field(default_factory=time.perf_counter)
    session_id: str | None = None


@dataclass
class Sequence:
    """A request's state inside the engine."""

    seq_id: int
    request: Request
    state: SeqState = SeqState.WAITING
    n_prefilled: int = 0
    output_ids: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    n_preemptions: int = 0
    queued_at: float = field(default_factory=time.perf_counter)
    first_token_at: float | None = None

    @property
    def params(self) -> SamplingParams:
        return self.request.params

    @property
    def all_ids(self) -> list[int]:
        """Prompt plus everything generated. What a recompute re-prefills."""
        return self.request.prompt_ids + self.output_ids

    @property
    def total_len(self) -> int:
        return len(self.request.prompt_ids) + len(self.output_ids)

    @property
    def prefill_done(self) -> bool:
        return self.n_prefilled >= self.total_len

    def queue_wait(self) -> float:
        start = self.first_token_at or time.perf_counter()
        return start - self.queued_at


@dataclass
class BatchEntry:
    """One sequence's work for one step: a prefill chunk or a decode token."""

    seq: Sequence
    n_tokens: int
    is_prefill: bool
    start_pos: int
    token_ids: list[int]

    @property
    def params(self) -> SamplingParams:
        return self.seq.params

    @property
    def emits_token(self) -> bool:
        """A chunk that does not reach the end of the prompt emits nothing.

        The step still samples a row for it, because keeping the batch
        rectangular is worth one wasted softmax and because branching here is
        how an off-by-one between the logits row and the sequence creeps in.
        The sample is discarded in ``_append_and_emit``.
        """
        return not self.is_prefill or (
            self.start_pos + self.n_tokens >= self.seq.total_len
        )


class PagedCacheView:
    """A ``KVCache``-shaped view of one sequence's pages.

    ``GPT.forward`` takes a cache with ``update(layer_idx, k, v, start_pos)``
    and gets back the whole prefix. ``PagedKVCache`` speaks in sequence ids
    and blocks. This adapter is the whole of the translation, and writing it
    rather than teaching the model about block tables is what keeps
    ``llmbook/model/`` unaware that a scheduler exists.
    """

    def __init__(self, cache: PagedKVCache, seq_id: int) -> None:
        self.cache = cache
        self.seq_id = seq_id

    @property
    def n_layer(self) -> int:
        return self.cache.n_layer

    @property
    def seq_len(self) -> int:
        return self.cache.lengths[self.seq_id]

    def update(
        self, layer_idx: int, k: Tensor, v: Tensor, start_pos: int
    ) -> tuple[Tensor, Tensor]:
        """Append and return the full prefix, ``(1, H_kv, L, D)``."""
        return self.cache.append(layer_idx, self.seq_id, k, v)


def sample_batch(
    logits: Tensor,
    params: list[SamplingParams],
    generators: list[torch.Generator | None] | None = None,
) -> Tensor:
    """Sample one token per row under each row's own parameters.

    ``(S, V)`` in, ``(S, 1)`` out. Rows are sampled independently because
    every request brought its own temperature, its own top-p, and possibly its
    own seed, which is the thing a naive batched sampler flattens and the
    reason two clients sending identical requests get correlated output.
    """
    gens = generators or [None] * len(params)
    rows = [
        sample_from_logits(logits[i:i + 1], p, generator=g)
        for i, (p, g) in enumerate(zip(params, gens))
    ]
    return torch.cat(rows, dim=0)                     # (S, 1)


class BatchedModel:
    """Runs a batch of ragged entries against the paged cache.

    One forward pass per entry. A production engine packs the whole step into
    a single ragged kernel that reads the block tables directly, which is
    where PagedAttention's name comes from; the loop is here because the book
    explains the fast version rather than hiding behind it, and because on CPU
    at the ``tiny`` config the loop is what actually runs.
    """

    def __init__(self, model: GPT) -> None:
        self.model = model
        self.model.eval()
        self.n_submissions = 0

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @torch.no_grad()
    def forward_batch(self, batch: list[BatchEntry], cache: PagedKVCache) -> Tensor:
        rows = []
        for entry in batch:
            self.n_submissions += 1
            ids = torch.tensor(
                [entry.token_ids], dtype=torch.long, device=self.device
            )                                          # (1, n_tokens)
            view = PagedCacheView(cache, entry.seq.seq_id)
            out = self.model(ids, cache=view, start_pos=entry.start_pos)
            rows.append(out.logits[0, -1])             # (V,)
        return torch.stack(rows, dim=0)                # (S, V)


class InferenceEngine:
    """Continuous batching over a paged KV cache.

    The whole chapter is visible in ``step``. Everything else is bookkeeping
    that exists so ``step`` can stay that short.
    """

    def __init__(
        self,
        model: GPT,
        cfg: EngineConfig | None = None,
        *,
        eos_id: int | None = None,
    ) -> None:
        self.cfg = cfg or EngineConfig()
        self.model = BatchedModel(model)
        self.model_config = model.config
        self.eos_id = eos_id
        n_kv = (
            model.config.n_head
            if model.config.attn_impl == "mla"
            else model.config.n_kv_heads
        )
        self.cache = PagedKVCache(
            n_layer=model.config.n_layer,
            n_blocks=self.cfg.n_blocks,
            block_size=self.cfg.block_size,
            n_kv_head=n_kv,
            head_dim=model.config.head_dim,
            dtype=self.cfg.dtype,
            device=next(model.parameters()).device,
        )
        self.waiting: list[Sequence] = []
        self.running: list[Sequence] = []
        self.finished: dict[int, Sequence] = {}
        self.metrics: list[StepMetrics] = []
        self._ids = itertools.count()
        self._step_id = 0
        self._step_prefill_tokens = 0
        self._step_preempted = 0
        self._step_n_running = 0
        self._step_reserved_blocks = 0
        self._step_prefilled: set[int] = set()
        self.total_preemptions = 0

    # ------------------------------------------------------------- admission

    def add_request(self, request: Request) -> Sequence:
        """Queue a request. Raises if it cannot ever fit.

        The context check belongs at the API edge (Chapter 37), where the
        error can name the numbers. This one is the engine refusing to accept
        work it can provably never do, which is a different guarantee and is
        worth having twice.
        """
        need = len(request.prompt_ids) + request.params.max_tokens
        if need > self.cfg.max_model_len:
            raise ValueError(
                f"request needs {need} tokens "
                f"({len(request.prompt_ids)} prompt + "
                f"{request.params.max_tokens} max_tokens) but this model "
                f"supports {self.cfg.max_model_len}"
            )
        seq = Sequence(seq_id=next(self._ids), request=request)
        self.waiting.append(seq)
        return seq

    def abort(self, seq_id: int) -> bool:
        """Cancel a sequence and return its blocks.

        Called from the API's ``finally`` block when a client disconnects. If
        the cancellation stops at the HTTP layer the engine keeps decoding
        into a dead socket, holding KV blocks and a scheduler slot until
        ``max_tokens``, and on a busy server abandoned generations become a
        meaningful fraction of capacity.
        """
        for pool in (self.running, self.waiting):
            for seq in list(pool):
                if seq.seq_id != seq_id:
                    continue
                pool.remove(seq)
                self._free(seq)
                seq.state = SeqState.ABORTED
                seq.finish_reason = "abort"
                self.finished[seq_id] = seq
                return True
        return False

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    # ------------------------------------------------------------------ step

    def step(self) -> list[StepOutput]:
        """One engine iteration: reschedule, run, retire."""
        with self._step_record():
            self._retire_finished()                  # frees KV blocks first
            budget = self.cfg.max_tokens_per_step
            batch = self._pick_decodes(budget)       # running seqs, 1 token each
            budget -= len(batch)
            while budget > 0 and self.waiting:
                chunk = self._next_prefill_chunk(budget)   # chunked prefill
                if chunk is None:
                    break
                batch.append(chunk)
                budget -= chunk.n_tokens
            if not batch:
                return []
            logits = self.model.forward_batch(batch, self.cache)  # (S, V)
            toks = sample_batch(logits, [s.params for s in batch])  # (S, 1)
            return self._append_and_emit(batch, toks)

    def run_until_complete(self, max_steps: int = 10_000) -> dict[int, Sequence]:
        """Drive the engine until nothing is left. For tests and simulation."""
        steps = 0
        while self.has_work and steps < max_steps:
            self.step()
            steps += 1
        return self.finished

    # -------------------------------------------------------------- internals

    @contextmanager
    def _step_record(self) -> Iterator[None]:
        """Emit one ``StepMetrics`` per step, including empty ones.

        A gap in the series is indistinguishable from a stall, so the record
        is written even when the scheduler found nothing to do, and it is
        written from a context manager so the early return in ``step`` cannot
        skip it.
        """
        self._step_prefill_tokens = 0
        self._step_preempted = 0
        self._step_n_running = 0
        self._step_reserved_blocks = 0
        self._step_prefilled = set()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            stats = self.cache.stats()
            self.metrics.append(
                StepMetrics(
                    step_id=self._step_id,
                    n_running=self._step_n_running,
                    n_waiting=len(self.waiting),
                    n_prefill_tokens=self._step_prefill_tokens,
                    kv_utilization=stats.utilization,
                    preempted=self._step_preempted,
                    step_seconds=time.perf_counter() - t0,
                )
            )
            self._step_id += 1

    def _retire_finished(self) -> None:
        """Free finished sequences' blocks *before* anything is admitted.

        Retiring first is what lets a queued request enter on the same step
        its predecessor left. Reversing the order costs one step of latency
        per request for no reason at all.
        """
        for seq in list(self.running):
            if seq.state in (SeqState.FINISHED, SeqState.ABORTED):
                self.running.remove(seq)
                self._free(seq)
                self.finished[seq.seq_id] = seq

    def _free(self, seq: Sequence) -> None:
        if seq.seq_id in self.cache.block_tables:
            self.cache.free_sequence(seq.seq_id)

    def _blocks_for(self, n_tokens: int) -> int:
        bs = self.cfg.block_size
        return (n_tokens + bs - 1) // bs

    def _reserve_blocks(self, seq: Sequence, n_tokens: int, reserve: int) -> bool:
        """Claim this step's share of the pool for one sequence.

        The blocks are not allocated here -- ``PagedKVCache.append`` does that
        when the forward pass runs -- so without a running tally of what the
        step has already promised, a prefill admitted after a decode was
        scheduled takes the very block that decode was counting on and the
        allocator raises from inside the model's forward pass. That failure is
        invisible with a roomy pool and immediate with a full one, which is
        the worst combination: it ships.
        """
        need = self._blocks_for(n_tokens)
        held = len(self.cache.block_tables.get(seq.seq_id, []))
        extra = max(need - held, 0)
        available = self.cache.allocator.n_free - self._step_reserved_blocks
        if available - extra < reserve:
            return False
        self._step_reserved_blocks += extra
        return True

    def _n_prefilling(self) -> int:
        """Admitted sequences whose prompt is still being chunked in.

        They live in ``waiting`` rather than ``running`` on purpose. The step
        loop's guard is ``while budget > 0 and self.waiting``, so a sequence
        promoted to ``running`` before its prefill finished would become
        invisible to the only code that can finish it, and the engine would
        stall the moment the queue emptied behind it.
        """
        return sum(1 for seq in self.waiting if seq.state is SeqState.RUNNING)

    def _pick_decodes(self, budget: int) -> list[BatchEntry]:
        """One token each for the running sequences, preempting if needed.

        Decodes are picked before prefill chunks because a running sequence's
        next token is more urgent than a queued request's first one, and
        because it keeps the ITL bound tight. Everything in ``running`` has
        finished its prefill, so there is no branch here for half-filled
        sequences.
        """
        picked: list[BatchEntry] = []
        for seq in list(self.running):
            if len(picked) >= budget or len(picked) >= self.cfg.max_running:
                break
            if seq not in self.running:
                continue          # evicted earlier in this same pass
            if not self._reserve_blocks(seq, seq.total_len + 1, reserve=0):
                protected = {entry.seq.seq_id for entry in picked}
                if not (
                    self._preempt_for(seq, protected)
                    and self._reserve_blocks(seq, seq.total_len + 1, reserve=0)
                ):
                    if picked:
                        continue  # wait for a neighbour to retire
                    # Nothing was picked and nothing could be evicted, so this
                    # is the last sequence standing and the pool is genuinely
                    # too small for it. Finishing it with "length" is the
                    # honest answer -- it reached the length its cache could
                    # hold -- and it beats a scheduler that spins forever.
                    seq.state = SeqState.FINISHED
                    seq.finish_reason = "length"
                    continue
            picked.append(
                BatchEntry(
                    seq=seq,
                    n_tokens=1,
                    is_prefill=False,
                    start_pos=seq.total_len - 1,
                    token_ids=[seq.all_ids[-1]],
                )
            )
        self._step_n_running = len(picked)
        return picked

    def _preempt_for(self, victim_of: Sequence, protected: set[int]) -> bool:
        """Free blocks by evicting the newest running sequence.

        Newest-first, because the newest has generated the least and therefore
        has the least work to recompute. Recompute drops the blocks and
        returns the sequence to the queue; swap would copy them to host
        memory, which is only worth it when the context is very long and the
        interconnect is very good.
        """
        for seq in reversed(self.running):
            if seq is victim_of or seq.seq_id in protected:
                # Never evict a sequence already scheduled into this step: its
                # BatchEntry still points at a block table the forward pass is
                # about to write through, and freeing it turns a capacity
                # problem into a KeyError from inside the model.
                continue
            self.running.remove(seq)
            self._free(seq)
            seq.state = SeqState.PREEMPTED
            seq.n_preemptions += 1
            if self.cfg.preemption is PreemptionPolicy.RECOMPUTE:
                # The prompt for the resumed sequence is prompt + everything
                # generated so far, so the recompute is exact and the emitted
                # tokens are identical to an uninterrupted run.
                seq.n_prefilled = 0
            # Ahead of never-run work, but behind anything already mid-prefill:
            # cutting in front of a half-filled sequence would strand the
            # blocks it is already holding.
            self.waiting.insert(self._n_prefilling(), seq)
            self._step_preempted += 1
            self.total_preemptions += 1
            return True
        return False

    def _next_prefill_chunk(self, budget: int) -> BatchEntry | None:
        """Admit or continue a prefill, capped at ``budget`` tokens.

        Returns ``None`` when the head of the queue cannot be admitted, which
        stops the loop rather than skipping past it: admitting a later,
        shorter request ahead of a blocked one is a starvation policy dressed
        up as an optimization. A sequence already chunked *this* step is
        skipped rather than blocking, because taking two chunks of the same
        prompt in one step would double-count the reservation and hand the
        model the same tokens twice.
        """
        for seq in self.waiting:
            if seq.seq_id in self._step_prefilled:
                continue
            admitted = seq.state is SeqState.RUNNING
            if not admitted:
                if len(self.running) + self._n_prefilling() >= self.cfg.max_running:
                    return None
                # A preempted sequence returning is not a new admission: it
                # was already accepted and has generated tokens somebody is
                # waiting for, so it does not clear the reserve a fresh
                # request must.
                reserve = (
                    0
                    if seq.state is SeqState.PREEMPTED
                    else self.cfg.admission_reserve_blocks
                )
            else:
                reserve = 0
            if not self._reserve_blocks(seq, seq.total_len, reserve):
                return None
            if seq.seq_id not in self.cache.block_tables:
                self.cache.add_sequence(seq.seq_id)
            seq.state = SeqState.RUNNING
            self._step_prefilled.add(seq.seq_id)
            return self._chunk_for(seq, budget)
        return None

    def _chunk_for(self, seq: Sequence, budget: int) -> BatchEntry | None:
        remaining = seq.total_len - seq.n_prefilled
        n = min(remaining, budget)
        if n <= 0:
            return None
        start = seq.n_prefilled
        self._step_prefill_tokens += n
        return BatchEntry(
            seq=seq,
            n_tokens=n,
            is_prefill=True,
            start_pos=start,
            token_ids=seq.all_ids[start:start + n],
        )

    def _promote(self, seq: Sequence) -> None:
        """Move a fully prefilled sequence from the queue into the batch."""
        if seq in self.waiting:
            self.waiting.remove(seq)
        if seq not in self.running:
            self.running.append(seq)

    def _append_and_emit(
        self, batch: list[BatchEntry], toks: Tensor
    ) -> list[StepOutput]:
        out: list[StepOutput] = []
        now = time.perf_counter()
        for i, entry in enumerate(batch):
            seq = entry.seq
            if entry.is_prefill:
                seq.n_prefilled = entry.start_pos + entry.n_tokens
            if not entry.emits_token:
                continue                              # mid-prompt chunk
            if entry.is_prefill:
                self._promote(seq)
            token = int(toks[i, 0])
            seq.output_ids.append(token)
            seq.n_prefilled = seq.total_len
            if seq.first_token_at is None:
                seq.first_token_at = now
            reason = self._finish_reason(seq, token)
            if reason is not None:
                seq.state = SeqState.FINISHED
                seq.finish_reason = reason
            out.append(
                StepOutput(
                    seq_id=seq.seq_id,
                    request_id=seq.request.request_id,
                    token_id=token,
                    finished=reason is not None,
                    finish_reason=reason,
                )
            )
        return out

    def _finish_reason(self, seq: Sequence, token: int) -> str | None:
        params = seq.params
        if token in params.stop_token_ids:
            return "stop"
        if self.eos_id is not None and token == self.eos_id:
            return "stop"
        if len(seq.output_ids) >= params.max_tokens:
            return "length"
        if seq.total_len >= self.cfg.max_model_len:
            return "length"
        return None

    # -------------------------------------------------------------- reporting

    def kv_utilization(self) -> float:
        """The true saturation signal for a paged engine.

        Not GPU utilization: that is a time-occupancy measure and reads high
        across the entire useful operating range of a decode-bound server, so
        it cannot control what it is being asked to control. This one moves
        smoothly from near zero to one, and when it approaches one the
        scheduler starts preempting and throughput falls off a cliff.
        """
        return self.cache.stats().utilization

    def snapshot(self) -> dict[str, Any]:
        """The three questions a serving dashboard has to answer at a glance."""
        return {
            "queue_depth": len(self.waiting),
            "kv_utilization": self.kv_utilization(),
            "running_batch_size": len(self.running),
            "preemptions": self.total_preemptions,
            "steps": self._step_id,
        }


# ------------------------------------------------------------ capacity model


def itl_seconds(batch: int, a: float, c: float) -> float:
    """``ITL(B) = a + cB``: a fixed weight sweep plus a per-sequence cache read.

    ``a = 2N / bandwidth`` is what the step costs whatever you do;
    ``c = 2 L n_kv d_h T b / bandwidth`` is what each running sequence adds.
    Both come from Chapter 35's byte count, and both are measured on your own
    hardware by ``make bench-frontier`` rather than assumed.
    """
    return a + c * batch


def throughput_tokens_per_s(batch: int, a: float, c: float) -> float:
    """``B / ITL(B)``: rises steeply while ``a`` dominates, then flattens."""
    itl = itl_seconds(batch, a, c)
    return batch / itl if itl > 0 else 0.0


@dataclass
class CapacityPlan:
    """The output of the four-step plan, SLO first and hardware last."""

    batch: int
    itl_ms: float
    tokens_per_s: float
    requests_per_s_per_replica: float
    replicas_at_full: int
    replicas_with_headroom: int


def plan_capacity(
    *,
    itl_slo_s: float,
    demand_requests_per_s: float,
    mean_output_tokens: int,
    a: float,
    c: float,
    max_batch: int = 512,
    target_utilization: float = 0.7,
    spare_replicas: int = 1,
) -> CapacityPlan:
    """SLO to batch size to per-replica rate to replica count, with headroom.

    The gap between the full-utilization count and the returned one is not
    waste. Queueing behaviour near full utilization is not gentle: as arrival
    rate approaches service rate, waiting time grows without bound and TTFT is
    mostly queue time. Size for roughly 70% and add a spare so a single
    replica failure does not breach the SLO.
    """
    batch = 1
    for b in range(1, max_batch + 1):
        if itl_seconds(b, a, c) <= itl_slo_s:
            batch = b
        else:
            break
    tps = throughput_tokens_per_s(batch, a, c)
    rps = tps / max(mean_output_tokens, 1)
    at_full = max(1, -(-demand_requests_per_s // max(rps, 1e-9).__float__()))
    at_full = int(at_full)
    headroom = int(-(-demand_requests_per_s // max(rps * target_utilization, 1e-9)))
    return CapacityPlan(
        batch=batch,
        itl_ms=itl_seconds(batch, a, c) * 1e3,
        tokens_per_s=tps,
        requests_per_s_per_replica=rps,
        replicas_at_full=at_full,
        replicas_with_headroom=max(headroom, 1) + spare_replicas,
    )


def request_cost(
    n_prompt: int,
    n_completion: int,
    *,
    replica_cost_per_hour: float,
    prefill_fraction: float,
    prefill_tokens_per_hour: float,
    decode_tokens_per_hour: float,
    cached_prompt_tokens: int = 0,
    cached_discount: float = 1.0,
) -> float:
    """Per-request cost from the phase timings.

    Splitting the hourly cost between the two phases in proportion to the
    device time each consumes is why every commercial API prices input and
    output tokens separately and prices output several times higher. That is
    not a margin decision; it is the roofline. A prefill token is amortized
    across a compute-bound burst, and a decode token carries its share of a
    full weight sweep.

    Prefix-cache hits genuinely reduce cost, so cached prefill is charged at
    ``cached_discount`` — otherwise the numbers will not reconcile against the
    bill.
    """
    c_in = replica_cost_per_hour * prefill_fraction / max(prefill_tokens_per_hour, 1)
    c_out = (
        replica_cost_per_hour
        * (1.0 - prefill_fraction)
        / max(decode_tokens_per_hour, 1)
    )
    fresh = max(n_prompt - cached_prompt_tokens, 0)
    return c_in * (fresh + cached_prompt_tokens * cached_discount) + c_out * n_completion


# ------------------------------------------------------------- the CLI driver


def load_model(
    checkpoint: str | None = None, config: str | None = None
) -> tuple[GPT, Any]:
    """Resolve ``--checkpoint`` or ``--config`` into a model and a tokenizer.

    A checkpoint directory written by ``GPT.save_pretrained`` carries its own
    config, so the model's shape is never guessed. A bare ``--config`` builds
    an untrained model, which is what the CPU demo and the API contract tests
    serve: the routes, the scheduler, and the frames are all exercisable
    without a trained checkpoint, and pretending otherwise would make the
    whole HTTP surface untestable on a laptop.
    """
    from pathlib import Path

    from llmbook.model.config import GPTConfig, get_preset
    from llmbook.tokenizer.bpe import BPETokenizer, ByteTokenizer

    tokenizer: Any = ByteTokenizer()
    if checkpoint:
        directory = Path(checkpoint)
        if directory.is_file():
            directory = directory.parent
        model = GPT.from_pretrained(directory)
        tok_path = directory / "tokenizer.json"
        if tok_path.exists():
            tokenizer = BPETokenizer.load(tok_path)
        return model.eval(), tokenizer

    if config and Path(config).exists():
        cfg = GPTConfig.from_yaml(config)
    else:
        cfg = get_preset(config or "tiny")
    if cfg.vocab_size < 256:
        # The byte tokenizer emits ids up to 255, so a narrower head would
        # index out of bounds on the first non-ASCII character rather than at
        # startup, which is the worst possible place to find out.
        cfg = cfg.replace(vocab_size=256)
    return GPT(cfg).eval(), tokenizer


def build_engine(
    *,
    checkpoint: str | None = None,
    config: str | None = None,
    max_batch: int = 32,
    max_model_len: int | None = 1024,
    kv_blocks: int | None = 512,
    block_size: int = 16,
    chunked_prefill: int | None = None,
    speculative: bool = False,
    draft: str | None = None,
    spec_k: int = 4,
    spec_max_batch: int = 8,
) -> InferenceEngine:
    """What ``scripts/serve.py`` calls. Returns a ready engine.

    ``chunked_prefill`` is the per-step token budget. Passing ``max_batch``
    for it disables chunking, because a budget equal to the batch leaves no
    room for a prefill chunk beside the decodes -- which is a useful thing to
    be able to do in an experiment and a bad default.
    """
    model, tokenizer = load_model(checkpoint, config)

    # `None` means "no explicit limit", not "zero". scripts/serve.py passes
    # its argparse values through unconditionally, and an absent flag is
    # None, which overrode the defaults in this signature and reached the
    # min() below as a NoneType -- so `make serve` died with a TypeError
    # before the socket was ever bound. Coalesce here rather than at the one
    # call site, because this is the public entry point the book names and
    # any caller can reach it the same way.
    if max_model_len is None:
        max_model_len = model.config.block_size
    if kv_blocks is None:
        kv_blocks = 512

    limit = min(max_model_len, model.config.block_size)
    engine = InferenceEngine(
        model,
        EngineConfig(
            max_tokens_per_step=chunked_prefill or max(4 * max_batch, 64),
            max_running=max_batch,
            block_size=block_size,
            n_blocks=kv_blocks,
            max_model_len=limit,
        ),
    )
    engine.tokenizer = tokenizer
    engine.model_name = checkpoint or config or "tiny"
    if speculative:
        from llmbook.optimize.speculative import SpeculativeConfig

        # Recorded rather than wired in: the decoder needs both models
        # resident, and the policy that matters operationally is the cutoff.
        # Above it the roofline says verification stops being free (Ch41).
        engine.speculative = SpeculativeConfig(
            gamma=spec_k, max_batch_size=spec_max_batch
        )
        engine.draft_checkpoint = draft
    return engine


def self_check(engine: InferenceEngine) -> str:
    """Run one generation and report the step record. No HTTP involved.

    ``scripts/serve.py --check`` uses this so a reader can test generation on
    a machine where uvicorn is not installed, and so a container can prove the
    model path works before the load balancer is told about it.
    """
    tokenizer = getattr(engine, "tokenizer", None)
    prompt = (
        tokenizer.encode("Hello") if tokenizer is not None else [1, 2, 3, 4]
    )
    engine.add_request(
        Request(
            request_id="self-check",
            prompt_ids=list(prompt),
            params=SamplingParams(temperature=0.0, max_tokens=16),
        )
    )
    engine.run_until_complete()
    seq = next(iter(engine.finished.values()))
    text = (
        tokenizer.decode(seq.output_ids) if tokenizer is not None else seq.output_ids
    )
    peak = max((row.kv_utilization for row in engine.metrics), default=0.0)
    return "\n".join(
        [
            f"steps            {len(engine.metrics)}",
            f"tokens           {len(seq.output_ids)}",
            f"finish_reason    {seq.finish_reason}",
            f"peak kv util     {peak:.3f}",
            f"preemptions      {engine.total_preemptions}",
            f"output           {text!r}",
        ]
    )
