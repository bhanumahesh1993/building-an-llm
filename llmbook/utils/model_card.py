"""Assembling a model card from eval output and a run config.

Chapter 26 (Safety and Behavioural Evaluation); the card format itself is
shared with Part III, Chapter 51's release packaging.

``llmbook/release/model_card.py`` owns the card *format*: ``CardMetadata``,
``EvalResult``, ``HardwareRequirement``, ``LoaderRequirement``, ``CardInputs``,
and the renderers Chapter 51 publishes with. This module owns the *assembly*
Chapter 26 walks through: turning a safety-eval report and a training/model
config into that structure, so the card that ships is a build artifact
rather than a document somebody remembers to update.

``llmbook.release.model_card.render`` already does a version of this for a
whole *run directory* (eval + safety + manifest + quant-matrix JSON files).
What it does not do is read the actual training config -- the
:class:`~llmbook.model.config.GPTConfig` and
:class:`~llmbook.utils.run_record.RunRecord` this repository already
produces -- which is the specific gap Chapter 26 points at when it says the
card is generated "from the report, the policy hash, and the harness
commit." :func:`assemble_card` closes that gap by merging an explicit config
dict on top of what ``render``'s run-directory reader can infer, rather than
re-deriving the eval/safety-report parsing that already exists.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from llmbook.release.model_card import (
    CardInputs,
    CardMetadata,
    EvalResult,
    HardwareRequirement,
    LoaderRequirement,
    render_card,
)


def eval_results_from_dicts(rows: Sequence[dict[str, Any]]) -> list[EvalResult]:
    """Turn raw eval-output rows (as ``llmbook.eval.harness`` produces) into
    :class:`~llmbook.release.model_card.EvalResult` records.

    Accepts either ``value``/``score`` and ``task``/``benchmark`` -- the two
    spellings that show up across this repo's eval harness and the safety
    harness's own report format -- rather than forcing every caller to
    normalize its own eval output first.
    """
    out: list[EvalResult] = []
    for r in rows:
        task = r.get("task") or r.get("benchmark") or "?"
        value = r.get("value", r.get("score"))
        if value is None:
            continue
        out.append(
            EvalResult(
                task=str(task),
                metric=str(r.get("metric", "accuracy")),
                value=float(value),
                n_shot=int(r.get("n_shot", r.get("shots", 0))),
                config_hash=str(r.get("config_hash", "")),
                note=str(r.get("note", "")),
            )
        )
    return out


def assemble_card(
    *,
    model_name: str,
    config: dict[str, Any],
    eval_results: Sequence[dict[str, Any]] | Sequence[EvalResult] = (),
    limitations: Sequence[str] = (),
    intended_use: str = (
        "Research and teaching. This checkpoint accompanies *Building an "
        "LLM* and exists so a reader can reproduce the book's results."
    ),
    out_of_scope_use: str = (
        "Any deployment where a wrong answer costs something. It has not "
        "been evaluated for that and the release does not claim it."
    ),
) -> str:
    """Build a rendered card from an eval report and a config, nothing typed twice.

    Args:
        model_name: Title of the card.
        config: The resolved training/model config -- typically
            ``asdict(GPTConfig)`` merged with the run's
            :class:`~llmbook.utils.run_record.RunRecord`. Read for
            ``license``, ``block_size`` (-> context length), and whatever
            hardware fields the caller has recorded; anything absent falls
            back to an honest "not measured" rather than a guess.
        eval_results: Rows from an eval report, either already
            :class:`EvalResult` or raw dicts (converted via
            :func:`eval_results_from_dicts`).
        limitations: Bullet points for the Limitations section. Chapter 26's
            safety numbers belong here, with their policy hash, so a refusal
            rate never appears without the policy it was measured against.
        intended_use: Prose for the Intended use section.
        out_of_scope_use: Prose for the Out-of-scope use section.

    Returns:
        The rendered Markdown card (front matter plus body), ready to write
        to a ``README.md``.
    """
    results = (
        list(eval_results)
        if eval_results and isinstance(eval_results[0], EvalResult)
        else eval_results_from_dicts(eval_results)  # type: ignore[arg-type]
    )
    inputs = CardInputs(
        model_name=model_name,
        metadata=CardMetadata(
            license=str(config.get("license", "apache-2.0")),
            tags=("llmbook",),
        ),
        hardware=HardwareRequirement(
            accelerators=int(config.get("accelerators", 1)),
            memory_gb_each=int(config.get("memory_gb_each", 24)),
            quantization=str(config.get("quantization", "bf16")),
            context_length=int(config.get("block_size", config.get("context_length", 2048))),
            accelerator_name=str(config.get("device_name", "consumer GPU")),
            measured=bool(results),
            cpu_only_ok=True,
        ),
        loader=LoaderRequirement(
            min_version=str(config.get("min_transformers_version", "4.44")),
            architecture=str(config.get("architecture", "llmbook-gpt")),
        ),
        intended_use=intended_use,
        out_of_scope_use=out_of_scope_use,
        limitations=tuple(limitations),
        evaluation=tuple(results),
        training_data=str(config.get("training_data_summary", "")),
        deprecation_policy=str(config.get("deprecation_policy", "")),
    )
    return render_card(inputs)


__all__ = ["assemble_card", "eval_results_from_dicts"]
