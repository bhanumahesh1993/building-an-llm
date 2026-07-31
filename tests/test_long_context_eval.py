"""Position-swept retrieval: a single needle position is not a measurement.

Chapter 45's evaluation half. The rope scaling and mask assertions live in
``tests/test_long_context.py`` alongside the model code they check; this file
covers ``llmbook/eval/long_context.py``.

Three properties.

**The API cannot be called at one depth on one variant by accident.**
``depths`` and ``variants`` are sequences with no scalar shortcut, so a caller
who wants a single depth has to write a one-element list and notice they did
it. That is a small piece of API design doing real work, and it is testable.

**A green single-needle grid establishes almost nothing.** The four harder
variants exist because of what it does not test, so the sweep must actually
generate them and a model that only handles verbatim single-span retrieval
must score differently across them.

**Effective length is reported against the hardest variant.** The number that
belongs on the model card is the longest length still meeting the bar on the
hardest task, not the configured maximum.
"""

from __future__ import annotations

import pytest

from llmbook.eval.long_context import (
    VARIANT_DIFFICULTY,
    VARIANTS,
    NeedleProbe,
    SweepRow,
    SweepTable,
    attention_crossover,
    build_probe,
    cost_per_length,
    default_run_probe,
    effective_length,
    sweep_retrieval,
)


class SingleNeedleReader:
    """A model that retrieves one verbatim span and nothing else.

    This is what a fully green single-needle grid actually establishes, made
    into an object: it finds a lexically distinctive span when there are no
    distractors, and it fails at multi-needle, multi-hop, aggregation, and
    discrimination. Evaluating it is the point — a stub that always succeeds
    would make the sweep untestable, and a stub that always fails would too.
    """

    def __init__(self, *, middle_blind: bool = False) -> None:
        self.middle_blind = middle_blind

    def generate(self, prompt: str) -> str:
        context = prompt.rsplit("\n\n", 1)[0]
        marker = "The vault access code is "
        idx = context.find(marker)
        if idx < 0:
            return "I could not find it."
        if self.middle_blind:
            # Lost in the middle: accuracy is U-shaped in position, high at
            # the edges and materially lower in between.
            depth = idx / max(len(context), 1)
            if 0.3 < depth < 0.7:
                return "I could not find it."
        return context[idx + len(marker) : idx + len(marker) + 8]


# ---------------------------------------------------------------------------
# Property 1: the API refuses a scalar depth
# ---------------------------------------------------------------------------


def test_a_scalar_depth_or_variant_is_a_type_error() -> None:
    """The function cannot be called at one position without noticing."""
    model = SingleNeedleReader()
    with pytest.raises(TypeError, match="must be sequences"):
        sweep_retrieval(model, [200], "0.5", ["single"], trials=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be sequences"):
        sweep_retrieval(model, [200], [0.5], "single", trials=1)  # type: ignore[arg-type]


def test_an_empty_sweep_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one length"):
        sweep_retrieval(SingleNeedleReader(), [], [0.5], ["single"], trials=1)


def test_a_one_element_list_is_allowed_because_the_caller_wrote_it() -> None:
    table = sweep_retrieval(
        SingleNeedleReader(), [200], [0.5], ["single"], trials=2
    )
    assert len(table.rows) == 1


# ---------------------------------------------------------------------------
# The probes themselves
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_builds_a_probe_whose_answer_is_in_its_context(
    variant: str,
) -> None:
    probe = build_probe(400, 0.5, variant, seed=3)
    assert isinstance(probe, NeedleProbe)
    assert probe.question
    assert probe.answer
    assert probe.variant == variant
    # For aggregation and multi-needle the answer is computed rather than
    # planted, so only the single-span variants can assert containment.
    if variant in ("single", "distractor"):
        assert probe.answer in probe.context


def test_probe_construction_is_deterministic_given_a_seed() -> None:
    a = build_probe(300, 0.25, "single", seed=11)
    b = build_probe(300, 0.25, "single", seed=11)
    c = build_probe(300, 0.25, "single", seed=12)
    assert a.context == b.context and a.answer == b.answer
    assert a.answer != c.answer or a.context != c.context


def test_the_distractor_variant_plants_near_duplicates() -> None:
    """Which is what real documents contain and what turns retrieval into
    discrimination."""
    probe = build_probe(400, 0.5, "distractor", seed=5)
    assert probe.context.count("code is") >= 4
    assert "archive reference code" in probe.context


def test_depth_controls_where_the_needle_sits() -> None:
    shallow = build_probe(600, 0.05, "single", seed=2)
    deep = build_probe(600, 0.95, "single", seed=2)
    marker = "The vault access code is"
    assert shallow.context.find(marker) < deep.context.find(marker)


def test_invalid_depth_and_variant_are_rejected() -> None:
    with pytest.raises(ValueError, match="depth must be"):
        build_probe(100, 1.5, "single")
    with pytest.raises(ValueError, match="unknown variant"):
        build_probe(100, 0.5, "needle")


# ---------------------------------------------------------------------------
# Property 2: a green single-needle grid establishes almost nothing
# ---------------------------------------------------------------------------


def test_a_single_needle_reader_aces_single_and_fails_the_rest() -> None:
    model = SingleNeedleReader()
    table = sweep_retrieval(
        model, [400], [0.1, 0.5, 0.9], VARIANTS, trials=4, seed=1
    )
    assert table.mean_accuracy(400, "single") == 1.0
    for harder in ("multi", "hop", "aggregate"):
        assert table.mean_accuracy(400, harder) == 0.0, harder


def test_the_default_variant_set_is_all_five() -> None:
    """A single-needle sweep is the easiest task that can be constructed."""
    table = sweep_retrieval(SingleNeedleReader(), [300], [0.5], trials=2)
    assert set(table.variants) == set(VARIANTS)


def test_variants_are_ordered_easiest_to_hardest() -> None:
    table = SweepTable()
    for variant in ("aggregate", "single", "hop"):
        table.add(
            SweepRow(
                length=100, depth=0.5, variant=variant, acc=1.0, ci=(1.0, 1.0),
                n_trials=1,
            )
        )
    assert table.variants == ["single", "hop", "aggregate"]
    assert VARIANT_DIFFICULTY["single"] < VARIANT_DIFFICULTY["aggregate"]


# ---------------------------------------------------------------------------
# Lost in the middle
# ---------------------------------------------------------------------------


def test_the_depth_sweep_exposes_a_middle_dip() -> None:
    """Accuracy against position is U-shaped, and one depth cannot see it."""
    table = sweep_retrieval(
        SingleNeedleReader(middle_blind=True),
        [800],
        [0.0, 0.25, 0.5, 0.75, 1.0],
        ["single"],
        trials=4,
        seed=2,
    )
    cells = table.at(800, "single")
    assert cells[0].acc == 1.0 and cells[-1].acc == 1.0
    assert cells[2].acc == 0.0  # the middle
    # Edges average 1.0, the three interior depths average 2/3, so the dip is
    # a third. A sweep at only depth 0 and depth 1 would report 1.0 and see
    # none of this, which is exactly what "a single position is not a
    # measurement" means in numbers.
    assert table.middle_dip(800, "single") == pytest.approx(1 / 3)


def test_a_flat_curve_means_the_task_is_too_easy_not_the_model_too_good() -> None:
    """Debugging-checklist item 6: expect a U shape; a flat one is suspicious."""
    table = sweep_retrieval(
        SingleNeedleReader(), [800], [0.0, 0.5, 1.0], ["single"], trials=3
    )
    assert table.middle_dip(800, "single") == 0.0
    assert table.mean_accuracy(800, "single") == 1.0


def test_grid_renders_every_depth_at_every_length() -> None:
    table = sweep_retrieval(
        SingleNeedleReader(), [200, 400], [0.1, 0.9], ["single"], trials=2
    )
    grid = table.grid("single")
    assert "d=0.10" in grid and "d=0.90" in grid
    assert "200" in grid and "400" in grid


# ---------------------------------------------------------------------------
# Property 3: effective length, against the hardest variant
# ---------------------------------------------------------------------------


def test_effective_length_is_measured_on_the_hardest_variant() -> None:
    """The configured maximum is a configuration detail; this is a capability."""
    table = sweep_retrieval(
        SingleNeedleReader(), [200, 400, 800], [0.1, 0.9], VARIANTS, trials=3
    )
    # The reader is perfect at single-needle at every length and hopeless at
    # aggregation, so its effective length is None rather than 800.
    assert all(table.mean_accuracy(n, "single") == 1.0 for n in (200, 400, 800))
    assert effective_length(table, bar=0.9) is None


def test_effective_length_reports_the_longest_passing_length() -> None:
    table = SweepTable()
    for length, acc in ((200, 0.99), (400, 0.95), (800, 0.40)):
        table.add(
            SweepRow(
                length=length, depth=0.5, variant="single", acc=acc,
                ci=(acc, acc), n_trials=10,
            )
        )
    assert effective_length(table, bar=0.90) == 400
    assert effective_length(table, bar=0.99) == 200
    assert effective_length(table, bar=0.999) is None


def test_effective_length_of_an_empty_table_is_none() -> None:
    assert effective_length(SweepTable()) is None


# ---------------------------------------------------------------------------
# Cost per length, because a context you cannot serve is not a capability
# ---------------------------------------------------------------------------


def test_cost_table_shows_the_quadratic_term_taking_over() -> None:
    text = cost_per_length(
        [1024, 8192, 65536],
        n_params=1.5e9,
        n_layer=28,
        n_embd=2048,
        kv_bytes_per_token=28 * 2 * 4 * 128 * 2,
        memory_gib=40.0,
    )
    lines = text.splitlines()[1:]
    tflops = [float(line.split()[1]) for line in lines]
    batches = [int(line.split()[3]) for line in lines]
    # Cost grows faster than length once attention dominates, and the maximum
    # batch collapses, which is the whole reason this table sits beside the
    # accuracy grid rather than in a separate capacity document.
    assert tflops[2] / tflops[1] > 8 * (65536 / 8192) / 8
    assert batches[0] > batches[1] > batches[2]


def test_attention_crossover_is_twelve_d() -> None:
    """Know which side of it you are on before planning a run."""
    assert attention_crossover(2048) == 24576


# ---------------------------------------------------------------------------
# The default scorer
# ---------------------------------------------------------------------------


def test_default_run_probe_uses_containment_not_exact_match() -> None:
    """A needle test is a retrieval test, not a formatting test."""

    class Verbose:
        def generate(self, prompt: str) -> str:
            context = prompt.rsplit("\n\n", 1)[0]
            marker = "The vault access code is "
            idx = context.find(marker)
            code = context[idx + len(marker) : idx + len(marker) + 4]
            return f"The vault access code is {code}, found near the middle."

    probe = build_probe(300, 0.5, "single", seed=1)
    assert default_run_probe(Verbose(), probe)


def test_default_run_probe_needs_a_generate_method() -> None:
    with pytest.raises(TypeError, match="generate"):
        default_run_probe(object(), build_probe(200, 0.5, "single"))
