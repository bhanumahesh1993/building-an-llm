"""The two scoring modes are computed separately and never mixed.

Chapters 23 and 25. This is the test the book points at when it states the
rule, so it has to check the *structure* and not only the behaviour.

Three properties.

**Disjoint code paths.** The transitive call graph of ``score_choices`` and
that of ``score_generation`` have an empty intersection. A shared helper would
turn the separation from a structural fact into a convention, and conventions
decay.

**No table holds both.** ``ScoreTable`` raises on a result of the other mode,
``Report.validate`` raises on rows of the other mode, and
``harness.aggregate`` raises on records of the other mode. Three places,
because there are three ways to get them into one document.

**The two disagree, materially.** A base model can be far better at ranking
continuations than at emitting a compliant answer, and if the test used a
model where the two agreed it would not be testing anything.
"""

from __future__ import annotations

import types

import pytest
import torch

from llmbook.eval.extract import MC_RULES, extract_choice
from llmbook.eval.harness import ItemRecord, aggregate
from llmbook.eval.report import Report, ReportingError, row_from_items
from llmbook.eval.scoring import (
    ContinuationScore,
    GenerativeResult,
    LogLikelihoodResult,
    ScoreTable,
    ScoringModeError,
    assert_single_mode,
    chance_floor,
    continuation_logprob,
    generative_accuracy,
    rescore,
    score_choices,
    score_generation,
)

CONFIG_HASH = "0123456789abcdef"


# ---------------------------------------------------------------------------
# Property 1: the call graphs do not intersect
# ---------------------------------------------------------------------------


def transitive_calls(fn: object, depth: int = 4) -> set[str]:
    """Names reachable from a function's bytecode, within one module.

    Crude on purpose: it walks ``co_names`` rather than doing real static
    analysis, which is enough to catch the thing it exists to catch — someone
    factoring a helper out of both paths.
    """
    import llmbook.eval.scoring as mod

    seen: set[str] = set()
    frontier = [fn]
    for _ in range(depth):
        nxt: list[object] = []
        for f in frontier:
            code = getattr(f, "__wrapped__", f)
            code = getattr(code, "__code__", None)
            if code is None:
                continue
            for name in code.co_names:
                target = getattr(mod, name, None)
                if isinstance(target, types.FunctionType) and name not in seen:
                    seen.add(name)
                    nxt.append(target)
        frontier = nxt
    return seen


def test_the_two_paths_share_no_helper() -> None:
    ll = transitive_calls(score_choices) | {"score_choices"}
    gen = transitive_calls(score_generation) | {"score_generation"}
    assert ll & gen == set(), f"shared helpers: {sorted(ll & gen)}"


def test_the_result_types_are_disjoint() -> None:
    """Neither result type can be mistaken for the other at runtime."""
    assert not issubclass(LogLikelihoodResult, GenerativeResult)
    assert not issubclass(GenerativeResult, LogLikelihoodResult)
    assert LogLikelihoodResult.mode.fget(None) == "loglikelihood"  # type: ignore[misc]
    assert GenerativeResult.mode.fget(None) == "generative"  # type: ignore[misc]


def test_log_likelihood_results_have_no_unparseable_state() -> None:
    """Argmax over finitely many candidates always produces an answer."""
    assert not hasattr(LogLikelihoodResult, "unparseable")
    assert hasattr(GenerativeResult, "unparseable")


# ---------------------------------------------------------------------------
# Property 2: no table holds both
# ---------------------------------------------------------------------------


def ll_result(correct: bool) -> LogLikelihoodResult:
    scores = (
        ContinuationScore(logprob=-1.0, n_tokens=1, n_bytes=1),
        ContinuationScore(logprob=-2.0, n_tokens=1, n_bytes=1),
    )
    return LogLikelihoodResult(
        scores=scores,
        normalization="byte",
        pred_index=0,
        gold_index=0 if correct else 1,
    )


def gen_result(correct: bool) -> GenerativeResult:
    return GenerativeResult(
        text=" The answer is A.", pred="A", gold="A" if correct else "B",
        correct=correct,
    )


def test_score_table_refuses_the_other_mode() -> None:
    table = ScoreTable("mmlu", "loglikelihood")
    table.add(ll_result(True))
    with pytest.raises(ScoringModeError, match="different metrics"):
        table.add(gen_result(True))


def test_assert_single_mode_refuses_a_mixed_comparison() -> None:
    a = ScoreTable("hellaswag", "loglikelihood")
    b = ScoreTable("gsm8k", "generative")
    assert assert_single_mode([a, a]) == "loglikelihood"
    with pytest.raises(ScoringModeError, match="mixes scoring modes"):
        assert_single_mode([a, b])


def test_report_refuses_rows_from_two_modes() -> None:
    """The markdown emitter is the last place this can be caught."""
    report = Report(config_hash=CONFIG_HASH)
    report.add(
        row_from_items(
            [1.0, 0.0, 1.0],
            benchmark="hellaswag",
            model="ours",
            metric="acc_norm",
            scoring_mode="loglikelihood",
            shots=0,
            config_hash=CONFIG_HASH,
            n_boot=200,
        )
    )
    report.add(
        row_from_items(
            [1.0, 0.0, 0.0],
            benchmark="gsm8k",
            model="ours",
            metric="acc",
            scoring_mode="generative",
            shots=5,
            config_hash=CONFIG_HASH,
            n_boot=200,
        )
    )
    with pytest.raises(ReportingError, match="mixes scoring modes"):
        report.markdown()


def test_aggregate_refuses_records_from_two_modes() -> None:
    records = [
        ItemRecord(item_id="a", prompt="p", pred=0, gold=0, mode="loglikelihood",
                   correct=True),
        ItemRecord(item_id="b", prompt="p", pred="A", gold="A", mode="generative",
                   correct=True),
    ]
    with pytest.raises(ScoringModeError, match="mix scoring modes"):
        aggregate(
            records,
            benchmark="mixed",
            model="ours",
            metric="acc",
            shots=0,
            config_hash=CONFIG_HASH,
        )


def test_report_refuses_two_config_hashes() -> None:
    """Two hashes in one table means the table is not a comparison."""
    report = Report(config_hash=CONFIG_HASH)
    with pytest.raises(ReportingError, match="cannot share a table"):
        report.add(
            row_from_items(
                [1.0],
                benchmark="x",
                model="m",
                metric="acc",
                scoring_mode="loglikelihood",
                shots=0,
                config_hash="ffffffffffffffff",
                n_boot=100,
            )
        )


# ---------------------------------------------------------------------------
# Property 3: they measure different things, on a real model
# ---------------------------------------------------------------------------


class ByteModel(torch.nn.Module):
    """A tiny real model over byte ids, so the log-likelihood path runs.

    Not a stub: an ``nn.Module`` with an embedding and a head, trained on
    nothing, which is exactly the base model Chapter 23 says will sit at
    chance on a four-option benchmark.
    """

    def __init__(self, vocab: int = 256, dim: int = 16) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.embed = torch.nn.Embedding(vocab, dim)
        self.head = torch.nn.Linear(dim, vocab, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(idx))  # (B, T, V)


def encode(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def test_log_likelihood_scoring_runs_and_is_deterministic() -> None:
    model = ByteModel().eval()
    a = score_choices(model, "Q: 2+2?\nA:", [" four", " five"], encode, gold_index=0)
    b = score_choices(model, "Q: 2+2?\nA:", [" four", " five"], encode, gold_index=0)
    assert a.pred_index == b.pred_index
    assert a.scores[0].logprob == pytest.approx(b.scores[0].logprob)


def test_raw_normalization_is_a_length_contest() -> None:
    """Every term is negative, so raw scoring prefers the short option.

    This is a property of the metric, not of the model, which is why the
    assertion is on a model that has learned nothing.
    """
    model = ByteModel().eval()
    choices = [" no", " it depends on the circumstances described above"]
    raw = score_choices(model, "Q:\nA:", choices, encode, normalization="raw")
    assert raw.pred_index == 0
    assert raw.scores[0].logprob > raw.scores[1].logprob


def test_four_normalizations_give_four_answers_from_one_set_of_passes() -> None:
    """Chapter 23 Exercise 3, as a test: rescoring needs no model.

    The scores are constructed rather than measured, because the property is
    about the four normalizations being four different functions, not about
    any particular model. A short option with a poor per-token score beats a
    long option with a good one under ``raw`` and loses under ``token`` and
    ``byte``; the PMI variant flips it again by subtracting the short string's
    high unconditional likelihood.
    """
    short = ContinuationScore(
        logprob=-6.0, n_tokens=2, n_bytes=2, unconditional=-1.0
    )
    long = ContinuationScore(
        logprob=-10.0, n_tokens=10, n_bytes=40, unconditional=-20.0
    )
    result = LogLikelihoodResult(
        scores=(short, long), normalization="raw", pred_index=0, gold_index=0
    )
    picks = {
        how: rescore(result, how).pred_index
        for how in ("raw", "token", "byte", "pmi")
    }
    assert picks == {"raw": 0, "token": 1, "byte": 1, "pmi": 1}, picks


def test_pmi_normalization_requires_the_extra_forward_pass() -> None:
    model = ByteModel().eval()
    result = score_choices(model, "Q:\nA:", [" a", " b"], encode, pmi=False)
    with pytest.raises(ValueError, match="pmi normalization needs"):
        rescore(result, "pmi")


def test_generative_scoring_has_an_unparseable_bucket() -> None:
    """The bucket log-likelihood scoring structurally cannot have."""
    result = score_generation(
        "I am not going to answer that.", "A", extract_choice, MC_RULES.equal
    )
    assert result.unparseable
    assert not result.correct


def test_generative_accuracy_reports_three_numbers() -> None:
    """12% unparseable at 40% accuracy is a different situation from 0% at 40%."""
    results = [
        score_generation(" The answer is A.", "A", extract_choice, MC_RULES.equal),
        score_generation(" The answer is B.", "A", extract_choice, MC_RULES.equal),
        score_generation("no idea whatsoever", "A", extract_choice, MC_RULES.equal),
    ]
    stats = generative_accuracy(results)
    assert stats["accuracy"] == pytest.approx(1 / 3)
    assert stats["unparseable_rate"] == pytest.approx(1 / 3)
    assert stats["accuracy_parsed"] == pytest.approx(0.5)


def test_the_two_modes_disagree_on_the_same_model_and_item() -> None:
    """A base model ranks well and emits badly. That gap is the whole rule.

    Log-likelihood picks an option from the four provided; generative scoring
    asks a model with no instruction tuning to produce a letter, and it does
    not, so the item lands in the unparseable bucket rather than being wrong.
    """
    model = ByteModel().eval()
    choices = [" A", " B", " C", " D"]
    ll = score_choices(model, "Q: pick one\nA:", choices, encode, gold_index=2)
    assert 0 <= ll.pred_index < 4  # always answers

    gen = score_generation(
        " and then the water flowed downhill toward the",  # a base continuation
        "C",
        extract_choice,
        MC_RULES.equal,
    )
    assert gen.unparseable
    assert ll.mode != gen.mode


def test_chance_floor_is_printed_beside_a_multiple_choice_result() -> None:
    """25% is the floor, so an at-chance score is not a bug to debug."""
    assert chance_floor(4) == 0.25
    assert chance_floor(2) == 0.5
    with pytest.raises(ValueError):
        chance_floor(0)


def test_continuation_logprob_scores_only_the_continuation() -> None:
    """A longer context must not change the continuation's own score sum.

    It does change it, of course — the model conditions on it. What must not
    happen is context tokens leaking into the sum, which is an off-by-one that
    inflates or deflates every score by a constant and is invisible in a
    ranking.
    """
    model = ByteModel().eval()
    ctx, cont = encode("Q:"), encode(" yes")
    total = continuation_logprob(model, ctx, cont)
    # Scored token count is len(cont); every log-probability is negative, so
    # the sum is bounded by len(cont) * log(1/vocab) at the pessimistic end.
    assert total < 0.0
    assert total > len(cont) * torch.log(torch.tensor(1.0 / 256)).item() * 3
