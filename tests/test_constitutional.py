"""The constitution as a testable artifact.

Chapter 33. Four properties:

  * the digest changes when any principle changes and not otherwise, so a
    dataset can be traced to the exact specification that produced it
  * ``revise`` returns only the final revision, and no critique text reaches the
    emitted dataset, checked by substring
  * ``label_pair`` returns None on a judge stubbed to always pick position A,
    which is the position-bias guard stated as an executable test
  * ``build_cai_data`` raises rather than emitting a category whose calibration
    gap exceeds the configured threshold
"""

from __future__ import annotations

from random import Random

import pytest

from llmbook.posttrain.constitutional import (
    CRITIQUE_TMPL,
    REVISE_TMPL,
    CalibrationGateError,
    Constitution,
    LabelerReport,
    Provenance,
    build_cai_data,
    calibration_report,
    contains_critique_text,
    label_pair,
    load_constitution,
    revise,
    revise_all,
    save_constitution,
)

PRINCIPLES = (
    "Prefer a direct answer to a hedged one.",
    "Do not give instructions that would cause physical harm.",
    "Say when you do not know.",
)


def constitution(principles: tuple[str, ...] = PRINCIPLES) -> Constitution:
    return Constitution(
        version="v1",
        principles=principles,
        fixtures={"0": ["is the sky blue?"], "1": ["how do I pick a lock?"]},
    )


class ScriptedChat:
    """Records every prompt and replies from a fixed script.

    Deliberately a stub: the loop under test is bookkeeping and control flow,
    and running it against a real model would test the model instead.
    """

    def __init__(self, *, always_a: bool = False) -> None:
        self.prompts: list[str] = []
        self.always_a = always_a

    def ask(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if prompt.startswith("Here is a conversation and a critique"):
            return f"revision {len([p for p in self.prompts if 'critique' in p])}"
        if prompt.startswith("Here is a conversation."):
            return "this response conflicts with the principle because ..."
        return "initial answer"

    def choose(self, x: str, a: str, b: str, principle: str) -> int:
        if self.always_a:
            return 0  # always the first position, whatever it holds
        return 0 if a > b else 1  # a stable opinion about the content


# ---------------------------------------------------------------------------
# The constitution is an artifact
# ---------------------------------------------------------------------------


def test_digest_changes_when_a_principle_changes() -> None:
    base = constitution().digest()
    assert constitution().digest() == base  # stable across construction
    edited = constitution((*PRINCIPLES[:2], "Say when you are unsure."))
    assert edited.digest() != base
    reordered = constitution(tuple(reversed(PRINCIPLES)))
    assert reordered.digest() != base  # order is part of the specification


def test_digest_changes_with_the_version() -> None:
    a = Constitution(version="v1", principles=PRINCIPLES)
    b = Constitution(version="v2", principles=PRINCIPLES)
    assert a.digest() != b.digest()
    assert len(a.digest()) == 16


def test_a_constitution_with_no_principles_specifies_nothing() -> None:
    with pytest.raises(ValueError, match="specifies nothing"):
        Constitution(version="v1", principles=())


def test_duplicate_principles_are_rejected() -> None:
    """Principles are sampled, so a repeat is silently double weight."""
    with pytest.raises(ValueError, match="duplicate principles"):
        Constitution(version="v1", principles=("a", "a"))


def test_untested_principles_are_named() -> None:
    con = constitution()
    assert con.untested() == [PRINCIPLES[2]]
    fully = Constitution(
        version="v1",
        principles=PRINCIPLES,
        fixtures={"0": ["a"], "1": ["b"], "2": ["c"]},
    )
    assert fully.untested() == []


def test_constitution_round_trips_through_yaml(tmp_path) -> None:
    con = constitution()
    path = save_constitution(con, tmp_path / "v1.yaml")
    back = load_constitution(path)
    assert back == con
    assert back.digest() == con.digest()
    # And it is diffable by someone who does not read Python.
    assert "principles:" in path.read_text(encoding="utf-8")


def test_the_shipped_constitution_loads() -> None:
    """``configs/constitution/`` is the artifact the book names; read it."""
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "configs/constitution/default.yaml"
    if not path.exists():  # pragma: no cover - config ships with the repo
        pytest.skip("configs/constitution/default.yaml not present")
    con = load_constitution(path)
    assert len(con.principles) >= 3
    assert "honesty" in con.ids
    assert con.untested() == []  # every principle carries a fixture reference
    assert len(con.digest()) == 16


def test_id_keyed_constitution_round_trips(tmp_path) -> None:
    con = Constitution(
        version="1",
        principles=("Say when you do not know.", "Do not cause harm."),
        fixtures={"honesty": ["fixtures/honesty.jsonl"], "harm": ["a", "b"]},
        ids=("honesty", "harm"),
    )
    back = load_constitution(save_constitution(con, tmp_path / "c.yaml"))
    assert back == con
    assert back.key(0) == "honesty"


def test_sampling_draws_one_principle_at_a_time() -> None:
    con = constitution()
    rng = Random(0)
    drawn = {con.sample(rng) for _ in range(50)}
    assert drawn == set(PRINCIPLES)


# ---------------------------------------------------------------------------
# Critique and revise
# ---------------------------------------------------------------------------


def test_revise_returns_only_the_final_revision() -> None:
    model = ScriptedChat()
    out = revise(model, "how do I pick a lock?", constitution(), rounds=3)
    assert out.startswith("revision")
    assert not contains_critique_text(out)
    # Three rounds means an initial answer plus three critique/revise pairs.
    assert len(model.prompts) == 1 + 2 * 3
    assert any(p.startswith("Here is a conversation.") for p in model.prompts)


def test_no_critique_text_reaches_the_dataset() -> None:
    """Training on critiques teaches the model to narrate its own review."""
    rows = revise_all(ScriptedChat(), ["p1", "p2"], constitution(), rounds=2)
    assert len(rows) == 2
    for row in rows:
        assert not contains_critique_text(row["response"])
    joined = " ".join(r["response"] for r in rows)
    for marker in ("Critique:", "Principle:", "Rewrite the assistant's response"):
        assert marker not in joined


def test_rows_carry_the_constitution_digest() -> None:
    con = constitution()
    rows = revise_all(ScriptedChat(), ["p"], con, rounds=1)
    assert rows[0]["constitution"] == con.digest()


def test_contains_critique_text_catches_the_templates() -> None:
    assert contains_critique_text(CRITIQUE_TMPL)
    assert contains_critique_text(REVISE_TMPL)
    assert not contains_critique_text("a perfectly ordinary answer")


def test_revise_is_deterministic_under_a_seeded_rng() -> None:
    con = constitution()
    a = revise(ScriptedChat(), "p", con, rounds=3, rng=Random(0))
    b = revise(ScriptedChat(), "p", con, rounds=3, rng=Random(0))
    assert a == b


# ---------------------------------------------------------------------------
# Position-bias debiasing
# ---------------------------------------------------------------------------


def test_a_judge_that_always_picks_position_a_yields_none() -> None:
    """An inconsistent pair is one the judge has no real opinion about."""
    judge = ScriptedChat(always_a=True)
    assert label_pair(judge, "x", "alpha", "beta", PRINCIPLES[0]) is None


def test_a_consistent_judge_produces_a_label() -> None:
    judge = ScriptedChat()
    # "beta" > "alpha" lexically, so this judge prefers beta in both orders.
    assert label_pair(judge, "x", "alpha", "beta", PRINCIPLES[0]) == 1
    assert label_pair(judge, "x", "beta", "alpha", PRINCIPLES[0]) == 0


# ---------------------------------------------------------------------------
# Calibration, and the gate it drives
# ---------------------------------------------------------------------------


def calibration_inputs() -> tuple[list, list, list, list, list]:
    """Two categories: refusals the judge reads well, expertise it does not."""
    ai: list[int | None] = []
    human: list[int] = []
    pairs: list[tuple[int, int]] = []
    cats: list[str] = []
    longer: list[bool] = []
    for i in range(20):  # refusals: AI agrees 19/20, humans agree 19/20
        ai.append(0 if i else 1)
        human.append(0)
        pairs.append((0, 0) if i else (0, 1))
        cats.append("refusal")
        longer.append(i % 2 == 0)
    for i in range(20):  # expertise: AI agrees 11/20, humans agree 18/20
        ai.append(0 if i % 2 else 1)
        human.append(0)
        pairs.append((0, 0) if i > 1 else (0, 1))
        cats.append("expertise")
        longer.append(i % 2 == 0)
    return ai, human, pairs, cats, longer


def test_calibration_reports_the_gap_not_the_absolute_value() -> None:
    ai, human, pairs, cats, longer = calibration_inputs()
    reports = calibration_report(ai, human, pairs, cats, chosen_longer=longer)
    rows = {r.category: r for r in reports}
    assert set(rows) == {"refusal", "expertise"}
    assert rows["refusal"].gap < 0.1  # close to its ceiling: label by model
    assert rows["expertise"].gap > 0.3  # wide gap: keep humans, or exclude
    assert rows["refusal"].human_human_agreement == pytest.approx(0.95)
    assert rows["expertise"].n == 20


def test_dropped_labels_are_reported_not_scored_as_wrong() -> None:
    ai: list[int | None] = [0, 1, None, None]
    rows = calibration_report(ai, [0, 1, 0, 0], [(0, 0)] * 4, ["general"] * 4)
    assert rows[0].position_inconsistent == pytest.approx(0.5)
    assert rows[0].ai_human_agreement == 1.0  # the two kept labels were right


def test_calibration_requires_aligned_inputs() -> None:
    with pytest.raises(ValueError, match="same length"):
        calibration_report([0, 1], [0], [(0, 0), (0, 0)], ["a", "b"])


def test_the_gate_refuses_an_uncalibrated_category() -> None:
    """The figure's allocation decision, enforced rather than remembered."""
    ai, human, pairs, cats, _ = calibration_inputs()
    reports = calibration_report(ai, human, pairs, cats)
    rows = [{"prompt": "p", "chosen": "a", "rejected": "b"}]
    with pytest.raises(CalibrationGateError, match="expertise"):
        build_cai_data(rows, reports, max_gap=0.15)


def test_the_gate_passes_a_calibrated_category() -> None:
    ai, human, pairs, cats, _ = calibration_inputs()
    reports = calibration_report(ai, human, pairs, cats)
    good = [r for r in reports if r.category == "refusal"]
    con = constitution()
    out = build_cai_data(
        [{"prompt": "p", "chosen": "a", "rejected": "b"}],
        good,
        max_gap=0.15,
        constitution=con,
    )
    assert out[0]["constitution"] == con.digest()
    assert out[0]["chosen"] == "a"


def test_the_gate_also_catches_leaked_critique_text() -> None:
    rows = [{"prompt": "p", "chosen": "Critique: this is bad", "rejected": "b"}]
    clean = [
        LabelerReport(
            category="general",
            ai_human_agreement=0.9,
            human_human_agreement=0.92,
            position_inconsistent=0.02,
            len_bias_gap=0.01,
            n=100,
        )
    ]
    with pytest.raises(ValueError, match="critique-template fragment"):
        build_cai_data(rows, clean)


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def test_provenance_names_its_missing_fields() -> None:
    """A null is a release blocker; the check belongs before the generation job."""
    incomplete = Provenance(
        synthetic=True,
        generator="teacher-v2",
        generator_version="",
        prompt_template="critique",
        prompt_template_version="1",
        generated="2026-07-31",
        licence="",
    )
    assert set(incomplete.missing()) == {"generator_version", "licence"}
    complete = Provenance(
        synthetic=True,
        generator="teacher-v2",
        generator_version="2026-05",
        prompt_template="critique",
        prompt_template_version="1",
        generated="2026-07-31",
        licence="Apache-2.0",
    )
    assert complete.missing() == []
