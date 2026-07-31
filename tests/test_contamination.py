"""Contamination detection, against a synthetic corpus with known overlap.

Chapters 24 and 25, over Part I Chapter 6's dedup machinery.

The property: inject a known set of evaluation items into a synthetic corpus
and the scan must find those and only those, at the expected rate. A detector
that flags everything is as useless as one that flags nothing, so both
directions are asserted.

Then the reporting rules, which are what the chapters actually argue for.
Report the rate *and* the clean-subset score; if they agree you have positive
evidence memorization is not driving the number. Mark a baseline's cell
``unknown`` rather than omitting the column. And **remove training documents,
never evaluation items** — the clean subset is a second number, not a
redefinition of the benchmark.
"""

from __future__ import annotations

import pytest

from llmbook.eval.contamination import (
    ContaminationReport,
    build_minhash_index,
    eval_item_text,
    is_saturated,
    item_overlap,
    query_minhash,
    scan_eval_set,
    scan_sources,
)
from llmbook.eval.report import Report, row_from_items

CONFIG_HASH = "abcdef0123456789"

# Twenty-word items, comfortably above the 13-gram width, with no shared
# vocabulary between them so a hit can only come from the injected copy.
EVAL_ITEMS = [
    "the migrating albatross navigates by starlight across the southern ocean "
    "for eleven consecutive days without once alighting upon any solid ground",
    "photosynthesis converts carbon dioxide and water into glucose using "
    "chlorophyll pigments that absorb red and blue wavelengths while reflecting "
    "green light back toward the observer",
    "the treaty of westphalia established the principle of territorial "
    "sovereignty that would organize european diplomacy for the following three "
    "hundred and fifty years",
    "quicksort partitions an array around a pivot element then recursively "
    "sorts the two resulting subarrays achieving expected linearithmic time on "
    "randomly ordered input data",
    "the andromeda galaxy approaches the milky way at roughly one hundred and "
    "ten kilometres per second and will merge with it in about four billion "
    "years",
]

CLEAN_DOCS = [
    "the annual budget review concluded with a modest increase in the "
    "allocation for regional infrastructure maintenance and a freeze on new "
    "capital projects until the next fiscal cycle",
    "she walked the length of the pier twice before deciding the weather was "
    "too poor for the crossing and returned to the guesthouse to wait for the "
    "morning ferry",
    "compiler optimization passes typically run in a fixed order because some "
    "transformations expose opportunities that later passes exploit and "
    "reordering them changes the generated code",
]


def corpus_with(injected: list[int], filler: int = 6) -> list[str]:
    """A synthetic corpus containing exactly the named eval items."""
    docs = list(CLEAN_DOCS) * (filler // len(CLEAN_DOCS) + 1)
    docs = docs[:filler]
    for idx in injected:
        docs.append(
            "introduction paragraph of no consequence whatsoever. "
            + EVAL_ITEMS[idx]
            + " and then the article continued for several more paragraphs."
        )
    return docs


# ---------------------------------------------------------------------------
# The detection rate
# ---------------------------------------------------------------------------


def test_injected_items_are_detected_and_clean_ones_are_not() -> None:
    injected = [0, 3]
    report = scan_eval_set(corpus_with(injected), EVAL_ITEMS, threshold=0.5)
    flagged = {item.index for item in report.items if item.flagged}
    assert flagged == set(injected)
    assert report.n_flagged == 2
    assert report.rate == pytest.approx(2 / 5)


@pytest.mark.parametrize(
    "injected",
    [[], [0], [0, 1], [0, 1, 2], [0, 1, 2, 3], [0, 1, 2, 3, 4]],
)
def test_rate_tracks_the_injection_rate_exactly(injected: list[int]) -> None:
    """The expected rate is known by construction, so assert it exactly."""
    report = scan_eval_set(corpus_with(injected), EVAL_ITEMS, threshold=0.5)
    assert report.rate == pytest.approx(len(injected) / len(EVAL_ITEMS))


def test_a_clean_corpus_flags_nothing() -> None:
    """A detector that flags everything is as useless as one that flags none."""
    report = scan_eval_set(CLEAN_DOCS, EVAL_ITEMS, threshold=0.5)
    assert report.n_flagged == 0
    assert report.rate == 0.0


def test_the_witness_document_is_recorded() -> None:
    """A surprising flag must be readable, not merely trusted."""
    report = scan_eval_set(corpus_with([2]), EVAL_ITEMS, threshold=0.5)
    hit = next(item for item in report.items if item.flagged)
    assert hit.witness
    assert hit.max_overlap >= 0.5


def test_containment_is_asymmetric() -> None:
    """"How much of this item appears in this document", not "how similar"."""
    item = EVAL_ITEMS[0]
    doc = "padding " * 40 + item + " padding " * 40
    assert item_overlap(item, doc) == pytest.approx(1.0)
    assert item_overlap(doc, item) < 0.5


def test_short_items_cannot_be_evidence_of_contamination() -> None:
    """Below the n-gram width there is nothing to match, so the answer is 0."""
    assert item_overlap("four short words", CLEAN_DOCS[0], n=13) == 0.0


def test_threshold_is_declared_and_recorded() -> None:
    """The rate is meaningless without the threshold that produced it."""
    lenient = scan_eval_set(corpus_with([0]), EVAL_ITEMS, threshold=0.05)
    strict = scan_eval_set(corpus_with([0]), EVAL_ITEMS, threshold=0.99)
    assert lenient.threshold == 0.05
    assert strict.threshold == 0.99
    assert lenient.n_flagged >= strict.n_flagged


# ---------------------------------------------------------------------------
# The three outputs
# ---------------------------------------------------------------------------


def test_clean_subset_score_excludes_flagged_items() -> None:
    """Report both. A gap between them is the result."""
    report = scan_eval_set(corpus_with([0, 1]), EVAL_ITEMS, threshold=0.5)
    # The model gets the two memorized items right and the rest wrong, which
    # is exactly the pattern that makes a full score a memorization score.
    per_item = [1.0, 1.0, 0.0, 0.0, 0.0]
    assert sum(per_item) / len(per_item) == pytest.approx(0.4)
    assert report.clean_score(per_item) == pytest.approx(0.0)


def test_clean_subset_of_size_zero_is_none_not_zero() -> None:
    """Reporting 0.0 for an empty clean subset is a lie in one direction."""
    report = scan_eval_set(corpus_with([0, 1, 2, 3, 4]), EVAL_ITEMS, threshold=0.5)
    assert report.n_flagged == 5
    assert report.clean_score([1.0] * 5) is None


def test_clean_score_refuses_a_mismatched_item_count() -> None:
    report = scan_eval_set(CLEAN_DOCS, EVAL_ITEMS)
    with pytest.raises(ValueError, match="one value per item"):
        report.clean_score([1.0, 0.0])


def test_unknown_is_the_honest_entry_for_an_undisclosed_baseline() -> None:
    """The asymmetry is informative and belongs in the table."""
    ours = row_from_items(
        [1.0, 0.0, 1.0, 0.0, 1.0],
        benchmark="mmlu",
        model="ours",
        metric="acc",
        scoring_mode="loglikelihood",
        shots=5,
        config_hash=CONFIG_HASH,
        contaminated=[True, False, False, False, False],
        n_boot=200,
    )
    theirs = row_from_items(
        [1.0, 1.0, 1.0, 0.0, 1.0],
        benchmark="mmlu",
        model="published-7b",
        metric="acc",
        scoring_mode="loglikelihood",
        shots=5,
        config_hash=CONFIG_HASH,
        contaminated=None,  # training data not public
        n_boot=200,
    )
    assert ours.contamination == pytest.approx(0.2)
    assert theirs.contamination is None
    report = Report(config_hash=CONFIG_HASH)
    report.add(ours)
    report.add(theirs)
    markdown = report.markdown()
    assert "unknown" in markdown
    assert "20.0%" in markdown


def test_per_item_flags_survive_into_the_record() -> None:
    """Any future re-analysis inherits the flags for free."""
    report = scan_eval_set(corpus_with([1, 4]), EVAL_ITEMS, threshold=0.5)
    assert report.flags == [False, True, False, False, True]


# ---------------------------------------------------------------------------
# The mixtures disagree, which is the point of checking all of them
# ---------------------------------------------------------------------------


def test_instruction_mixture_can_be_contaminated_where_pretraining_is_not() -> None:
    """Instruction data is frequently derived from public benchmarks."""
    reports = scan_sources(
        {
            "pretrain": CLEAN_DOCS,
            "sft": corpus_with([2, 3]),
        },
        EVAL_ITEMS,
        threshold=0.5,
    )
    assert reports["pretrain"].rate == 0.0
    assert reports["sft"].rate == pytest.approx(0.4)
    assert reports["sft"].source == "sft"
    assert "sft" in reports["sft"].summary()


# ---------------------------------------------------------------------------
# MinHash catches the reformatted copies containment misses
# ---------------------------------------------------------------------------


def test_minhash_catches_a_reformatted_copy() -> None:
    """A wrapper sentence and different whitespace defeat verbatim n-grams.

    Containment falls because the n-gram sequence is broken; Jaccard over
    shingles does not, which is why both checks exist.
    """
    lsh, sigs = build_minhash_index(EVAL_ITEMS, threshold=0.5)
    reworded = EVAL_ITEMS[0].replace("navigates", "navigates carefully")
    hits = query_minhash(lsh, sigs, reworded, threshold=0.5)
    assert hits and hits[0][0] == 0


def test_minhash_does_not_match_unrelated_text() -> None:
    lsh, sigs = build_minhash_index(EVAL_ITEMS, threshold=0.5)
    assert query_minhash(lsh, sigs, CLEAN_DOCS[0], threshold=0.5) == []


# ---------------------------------------------------------------------------
# What to check, and when a benchmark has stopped measuring
# ---------------------------------------------------------------------------


def test_the_checked_string_is_question_plus_answer() -> None:
    """The question alone is quoted far more widely than the pair."""
    assert eval_item_text("What is 2+2? ", " 4") == "What is 2+2? 4"


def test_saturation_needs_all_three_symptoms() -> None:
    """Any one is ambiguous; all three together are conclusive."""
    assert is_saturated([0.94, 0.95, 0.96], 0.03, 0.18)
    assert not is_saturated([0.60, 0.72, 0.91], 0.03, 0.18)  # headroom left
    assert not is_saturated([0.91, 0.93, 0.99], 0.005, 0.18)  # still orders
    assert not is_saturated([0.94, 0.95, 0.96], 0.03, 0.01)  # not leaked


def test_empty_report_has_a_zero_rate_rather_than_dividing_by_zero() -> None:
    empty = ContaminationReport(n_items=0, n_flagged=0, threshold=0.5, ngram=13)
    assert empty.rate == 0.0
