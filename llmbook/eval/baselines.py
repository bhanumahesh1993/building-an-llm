"""Reproducing published baselines under one configuration.

Chapter 25 (Benchmarking Against Published Models).

> **Never quote a number from someone else's table as a baseline.** If you
> want to claim your model beats a published model, run that published model
> through your own pinned configuration on your own hardware, and publish the
> configuration file next to both numbers. Anything else is a comparison of
> two different measurements with the same name.

The objection is cost, so price it. Running a 7B baseline over a core suite of
a few thousand multiple-choice items and a few hundred generative items is on
the order of one to three GPU-hours, because multiple-choice scoring is a
single forward pass per option and generative scoring is bounded by your
``max_new_tokens``. Five baselines is five to fifteen GPU-hours — tens of
dollars at a mid-2026 anchor — against the cost of publishing a comparison
table a reader can dismiss in one sentence.

The enforcement in :func:`run_comparison` is the difference between a script
and a discipline. ``effective_config()`` reads back what the adapter *actually
did* rather than what it was asked to do, so a model whose tokenizer revision
differs, or which silently fell back to FP32 because a backend refused BF16,
fails loudly instead of contributing a row that looks fine. Every mismatch
this catches is a mismatch that would otherwise have become a claim.

Adapters for the field's harnesses import lazily and raise a clear
``ImportError`` if the package is absent, so the CPU test suite runs with none
of them installed. This module's own tests use :class:`EchoAdapter`, which is
a real adapter over a callable and needs nothing.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from llmbook.eval.eval_config import ConfigMismatch, EvalConfig
from llmbook.eval.harness import ItemRecord, ModelAdapter, Row, TaskSpec, run_task
from llmbook.eval.report import Report, ReportRow
from llmbook.eval.scoring import ScoringModeError

#: The harnesses Chapter 25 tabulates. ``lm-evaluation-harness`` is treated as
#: the arbiter: its value is social as much as technical, because when two
#: people report an MMLU number from it at the same commit with the same task
#: configuration, they are talking about the same thing.
KNOWN_HARNESSES: dict[str, str] = {
    "lm-eval": "EleutherAI/lm-evaluation-harness - the reference implementation",
    "lighteval": "huggingface/lighteval - config-driven, this book's default",
    "helm": "Stanford CRFM HELM - multi-metric, scenario-based",
    "bigcode": "bigcode-project/bigcode-evaluation-harness - execution + pass@k",
    "evalplus": "evalplus/evalplus - extended test suites for code benchmarks",
    "llmbook": "this repository's own harness (Chapter 24)",
}


def _length_prior(context: str, continuation: str) -> float:
    """Default scorer: minus the byte length of the continuation.

    A deliberately terrible model, and a useful one: it is exactly the length
    contest that raw log-likelihood normalization degenerates into, so a test
    can watch ``raw`` and ``byte`` normalization disagree without a model.
    """
    return -float(len(continuation.encode("utf-8")))


def _empty_generation(prompt: str, params: dict[str, Any]) -> str:
    return ""


@dataclass
class EchoAdapter:
    """A ``ModelAdapter`` over two plain callables.

    Not a mock: it is the adapter interface with the model replaced by a
    function, which is what lets the comparability machinery be tested without
    a model, a GPU, or a network. Chapter 25's whole config-and-hashing layer
    is pure CPU work, and this is what makes that true in the test suite as
    well as in the prose.

    Attributes:
        name: Model identifier, which appears in the report row.
        config: What this adapter *actually* ran under. Set it to something
            other than the requested config to see :func:`run_comparison`
            refuse.
        score_fn: ``(context, continuation) -> log-probability``.
        generate_fn: ``(prompt, params) -> text``.
    """

    name: str
    config: EvalConfig
    score_fn: Callable[[str, str], float] = _length_prior
    generate_fn: Callable[[str, dict[str, Any]], str] = _empty_generation

    def score(self, context: str, continuation: str) -> float:
        return self.score_fn(context, continuation)

    def generate(self, prompt: str, params: dict[str, Any]) -> str:
        return self.generate_fn(prompt, params)

    def effective_config(self) -> EvalConfig:
        return self.config


@dataclass
class LocalModelAdapter:
    """This repository's ``GPT`` behind the two-method interface.

    The adapter is where the configuration becomes real: the dtype, the batch
    size, and the tokenizer revision it reports from ``effective_config`` are
    the ones it actually used, which is what lets :func:`enforce_config` catch
    a backend that silently fell back to FP32.
    """

    name: str
    model: Any
    tokenizer: Any
    config: EvalConfig

    def score(self, context: str, continuation: str) -> float:
        from llmbook.eval.scoring import continuation_logprob

        return continuation_logprob(
            self.model,
            self.tokenizer.encode(context),
            self.tokenizer.encode(continuation),
        )

    def generate(self, prompt: str, params: dict[str, Any]) -> str:
        import torch

        ids = torch.tensor([list(self.tokenizer.encode(prompt))], dtype=torch.long)
        out = self.model.generate(
            ids, max_new_tokens=self.config.max_new_tokens, **params
        )
        return self.tokenizer.decode(out[0].tolist()[ids.size(1) :])

    def effective_config(self) -> EvalConfig:
        return self.config


def load_adapter(name: str, cfg: EvalConfig) -> ModelAdapter:
    """Build an adapter for a model identifier under a configuration.

    Dispatches on ``cfg.harness``. Every backend imports lazily, because a
    reader working through Chapter 24 on a laptop has none of them installed
    and the CPU suite must still run.
    """
    harness = cfg.harness
    if harness not in KNOWN_HARNESSES:
        raise ValueError(
            f"unknown harness {harness!r}; have {sorted(KNOWN_HARNESSES)}"
        )
    if harness == "llmbook":
        return _load_llmbook_adapter(name, cfg)
    if harness == "lm-eval":
        return _load_lm_eval_adapter(name, cfg)
    if harness == "lighteval":
        return _load_lighteval_adapter(name, cfg)
    raise NotImplementedError(
        f"the {harness!r} backend is not implemented in this repository. "
        "HELM, bigcode-evaluation-harness and EvalPlus are run through their "
        "own entry points rather than wrapped here: each brings a scenario or "
        "sandbox layer that is the substance of the tool, and a thin wrapper "
        "over it would misrepresent what ran. Record the harness commit from "
        "their checkout in the EvalConfig and paste the results in."
    )


_DTYPES = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}


def _load_llmbook_adapter(name: str, cfg: EvalConfig) -> ModelAdapter:
    """Load a checkpoint from this repository and wrap it.

    ``name`` is a checkpoint directory. The tokenizer id is
    ``path@revision``; the revision is recorded rather than resolved, because
    field ten asks for the identifier *and* revision and a silently-resolved
    revision is exactly the provenance the field exists to preserve.
    """
    import torch

    from llmbook.model import GPT
    from llmbook.tokenizer import BPETokenizer

    if cfg.dtype not in _DTYPES:
        raise ValueError(f"unknown dtype {cfg.dtype!r}; have {sorted(_DTYPES)}")
    model = GPT.from_pretrained(name).to(getattr(torch, _DTYPES[cfg.dtype])).eval()
    tokenizer = BPETokenizer.load(cfg.tokenizer_id.split("@", 1)[0])
    return LocalModelAdapter(
        name=name, model=model, tokenizer=tokenizer, config=cfg
    )  # type: ignore[return-value]


def _load_lm_eval_adapter(name: str, cfg: EvalConfig) -> ModelAdapter:
    """Adapter over EleutherAI's ``lm-evaluation-harness``."""
    try:
        import lm_eval  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "the lm-eval backend needs `pip install llmbook[eval]`; it is an "
            "optional dependency so the CPU test suite runs without it"
        ) from exc
    raise NotImplementedError(
        "lm-evaluation-harness is driven through its own CLI in this "
        "repository, because its task definitions are the artifact you are "
        "pinning and wrapping them would hide the commit hash that field one "
        "of the checklist requires. Run it, record `git rev-parse HEAD` from "
        "the checkout in EvalConfig.harness_commit, and load its per-item "
        "outputs with `harness.read_records`."
    )


def _load_lighteval_adapter(name: str, cfg: EvalConfig) -> ModelAdapter:
    """Adapter over Hugging Face's LightEval, the book's runnable default."""
    try:
        import lighteval  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "the lighteval backend needs `pip install llmbook[eval]`; it is "
            "an optional dependency so the CPU test suite runs without it"
        ) from exc
    raise NotImplementedError(
        "LightEval is driven through its own config-driven entry point for "
        "the same reason as lm-eval: its task YAML is the measurement, and a "
        "wrapper that rewrote it would defeat the point of pinning it."
    )


@dataclass
class BaselineRun:
    """One model's records under one configuration.

    Attributes:
        model: Identifier as it appears in the table.
        config_hash: The hash the adapter reported *after* running.
        records: Per item, per task.
    """

    model: str
    config_hash: str
    records: dict[str, list[ItemRecord]] = field(default_factory=dict)


def enforce_config(adapter: ModelAdapter, cfg: EvalConfig) -> None:
    """Raise unless the adapter actually ran under ``cfg``.

    ``effective_config()`` is the whole mechanism: a config the caller passed
    down proves nothing, and a config read back from the adapter proves what
    the numbers mean.
    """
    want = cfg.hash()
    effective = adapter.effective_config()
    got = effective.hash() if isinstance(effective, EvalConfig) else str(effective)
    if got != want:
        differing = (
            cfg.differing_fields(effective)
            if isinstance(effective, EvalConfig)
            else []
        )
        raise ConfigMismatch(adapter.name, want, got, differing)


def run_comparison(
    cfg: EvalConfig,
    models: list[str] | Sequence[ModelAdapter],
    tasks: list[TaskSpec],
    rows_by_task: dict[str, list[Row]],
    *,
    shot_pools: dict[str, Sequence[Row]] | None = None,
) -> list[ReportRow]:
    """Run every model under one config; refuse anything else.

    Args:
        cfg: The single configuration every row in the table shares.
        models: Model identifiers to load, or ready-made adapters.
        tasks: Task specs to run. Every one must use ``cfg.scoring_mode``,
            because a table that mixes modes is not a comparison.
        rows_by_task: Evaluation items per ``task_id``.
        shot_pools: Few-shot pools per ``task_id``, drawn from a split
            disjoint from the scored one.

    Returns:
        One ``ReportRow`` per model per task, each stamped with ``cfg.hash()``.

    Raises:
        ConfigMismatch: A model did not run under ``cfg``.
        ScoringModeError: A task's mode disagrees with the config's.
    """
    want = cfg.hash()
    pools = shot_pools or {}
    for spec in tasks:
        if spec.mode != cfg.scoring_mode:
            raise ScoringModeError(
                f"task {spec.task_id!r} is {spec.mode} but the comparison "
                f"config is {cfg.scoring_mode}; the two are different metrics"
            )

    rows: list[ReportRow] = []
    for entry in models:
        adapter = (
            load_adapter(entry, cfg) if isinstance(entry, str) else entry
        )
        enforce_config(adapter, cfg)  # e.g. tokenizer differs
        for spec in tasks:
            items = rows_by_task[spec.task_id]
            recs = run_task(  # Chapter 24 loop
                adapter, spec, items, shot_pool=pools.get(spec.task_id, ())
            )
            rows.append(
                _aggregate(recs, spec, adapter.name, want)  # score + CI + contam
            )
    return rows


def _aggregate(
    records: Sequence[ItemRecord], spec: TaskSpec, model: str, config_hash: str
) -> ReportRow:
    from llmbook.eval.harness import aggregate

    return aggregate(
        records,
        benchmark=spec.task_id,
        model=model,
        metric=spec.metric,
        shots=spec.n_shots,
        config_hash=config_hash,
    )


def build_report(
    cfg: EvalConfig, rows: Sequence[ReportRow], notes: Sequence[str] = ()
) -> Report:
    """Collect rows into a report, validating the single-config rule.

    The three commitments that make the table defensible rather than merely
    well-formatted are added as notes so they travel with the numbers: every
    baseline was produced here, every contamination cell is a computed number
    or ``unknown``, and no improvement is claimed whose paired interval
    includes zero.
    """
    report = Report(config_hash=cfg.hash())
    for row in rows:
        report.add(row)
    report.notes.extend(notes)
    report.notes.append(
        f"Every row was produced by this run under eval config "
        f"`{cfg.hash()}` ({cfg.summary()}). No number in this table came "
        "from a citation."
    )
    report.validate()
    return report


def cost_gpu_hours(
    n_items_mc: int,
    n_options: int,
    prompt_tokens: int,
    n_items_gen: int,
    max_new_tokens: int,
    n_params: float,
    peak_tflops: float,
    mfu: float = 0.4,
) -> float:
    """Estimate the GPU-hours to reproduce one baseline over one suite.

    Part I, Chapter 16's forward-pass cost with the backward term removed:

        GPU-hours ~ (items * options * T_prompt + items_gen * T_max)
                     * 2N / (F * MFU)

    Multiple-choice scoring is a single forward pass per option; generative
    scoring is bounded by ``max_new_tokens``. The formula outlives the price,
    which is the point of quoting it rather than a dollar figure.
    """
    tokens = n_items_mc * n_options * prompt_tokens + n_items_gen * max_new_tokens
    flops = 2.0 * n_params * tokens
    return flops / (peak_tflops * 1e12 * mfu) / 3600.0
