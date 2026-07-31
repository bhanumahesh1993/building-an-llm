"""The comparability checklist, as a gate.

Chapter 25. Two properties, and they are the whole chapter reduced to
assertions.

**Any change to any of the ten fields changes the hash.** A field that can move
a score and cannot move the hash is a field that silently invalidates every
comparison it appears in.

**Two configs claiming comparability serialize byte-identically.** Equal hashes
must mean equal configurations, not merely equal digests — so the test checks
the serialization, not just the hash, which is what would catch a hash taken
over too few fields.

Plus the enforcement in ``baselines.run_comparison``: a model whose adapter
reports a different effective configuration does not contribute a row. Every
mismatch that catches is a mismatch that would otherwise have become a claim.
"""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, fields, replace

import pytest

from llmbook.eval.baselines import (
    EchoAdapter,
    build_report,
    cost_gpu_hours,
    enforce_config,
    run_comparison,
)
from llmbook.eval.eval_config import (
    COMPARABILITY_FIELDS,
    ConfigMismatch,
    EvalConfig,
    default_config,
    template_hash,
)
from llmbook.eval.harness import MC_TEMPLATE, TaskSpec
from llmbook.eval.scoring import ScoringModeError


def base_config() -> EvalConfig:
    return default_config("mmlu:abstract_algebra")


# ---------------------------------------------------------------------------
# Property 1: every field moves the hash
# ---------------------------------------------------------------------------


MUTATIONS: dict[str, object] = {
    "harness": "lighteval",
    "harness_commit": "b" * 40,
    "task_id": "mmlu:anatomy",
    "prompt_template_hash": template_hash("Answer: "),
    "n_shots": 0,
    "shot_seed": 999,
    "chat_template_applied": True,
    "chat_template_hash": "0123456789abcdef",
    "scoring_mode": "generative",
    "normalization": "token",
    "extraction_id": "qa.cue.v1",
    "sampling": "T=0.8,top_p=0.95",
    "max_new_tokens": 512,
    "stop": ("\n",),
    "dtype": "bf16",
    "quantization": "int8",
    "batch_size": 32,
    "tokenizer_id": "gpt2@main",
    "policy_hash": "feedfacefeedface",
}


def test_every_declared_field_is_covered_by_the_test() -> None:
    """A new field must be classified, or this test tells you to classify it.

    The failure mode this prevents: someone adds a knob that moves scores,
    forgets to add it to the checklist, and every comparison afterwards is
    quietly invalid with a hash that says otherwise.
    """
    declared = {f.name for f in fields(EvalConfig)}
    assert declared == set(COMPARABILITY_FIELDS)
    assert declared == set(MUTATIONS)


@pytest.mark.parametrize("field_name", sorted(MUTATIONS))
def test_mutating_any_field_changes_the_hash(field_name: str) -> None:
    cfg = base_config()
    changed = cfg.replace(**{field_name: MUTATIONS[field_name]})
    assert changed.to_dict()[field_name] != cfg.to_dict()[field_name], (
        f"{field_name}: the mutation did not actually change the value"
    )
    assert changed.hash() != cfg.hash(), field_name


def test_the_hash_is_stable_across_processes() -> None:
    """A hash that moves between runs cannot key a comparison table.

    It is taken over sorted JSON, so field *order* cannot change it — which is
    what makes it a content hash rather than a layout hash.
    """
    cfg = base_config()
    assert cfg.hash() == EvalConfig.from_json(cfg.to_json()).hash()
    assert cfg.hash() == "5d8f97d1d063d0c6"


def test_renaming_a_field_would_change_the_hash() -> None:
    """Sorted-JSON hashing means a rename is a new measurement, correctly."""
    cfg = base_config()
    payload = json.loads(cfg.to_json())
    payload["shots"] = payload.pop("n_shots")
    assert json.dumps(payload, sort_keys=True) != cfg.to_json()


# ---------------------------------------------------------------------------
# Property 2: comparable means byte-identical
# ---------------------------------------------------------------------------


def test_two_comparable_configs_serialize_identically() -> None:
    a = base_config()
    b = EvalConfig.from_json(a.to_json())
    assert a.is_comparable_to(b)
    assert a.to_json() == b.to_json()
    assert a.differing_fields(b) == []


def test_incomparable_configs_name_the_fields_that_differ() -> None:
    """"The numbers differ" is not a finding. "chat_template differs" is."""
    a = base_config()
    b = a.replace(chat_template_applied=True, n_shots=0)
    assert not a.is_comparable_to(b)
    assert set(a.differing_fields(b)) == {"chat_template_applied", "n_shots"}


def test_trailing_whitespace_makes_a_different_template() -> None:
    """`"Answer:"` and `"Answer: "` are different benchmarks."""
    assert template_hash("Answer:") != template_hash("Answer: ")


def test_template_hash_does_not_collide_across_part_boundaries() -> None:
    """`("Answer:", " ")` and `("Answer: ", "")` must not hash the same."""
    assert template_hash("Answer:", " ") != template_hash("Answer: ", "")


def test_prompt_template_hash_covers_every_field() -> None:
    base = MC_TEMPLATE
    assert base.hash() != base.__class__(**{**base.__dict__, "shot_separator": "\n"}).hash()
    assert base.hash() != base.__class__(**{**base.__dict__, "choice_prefix": " ({letter}) "}).hash()
    assert base.hash() != base.__class__(**{**base.__dict__, "strip_trailing": True}).hash()


# ---------------------------------------------------------------------------
# Validation at construction
# ---------------------------------------------------------------------------


def test_a_version_string_is_not_a_commit_hash() -> None:
    """Field one asks for the commit, because task definitions move in it."""
    with pytest.raises(ValueError, match="commit hash"):
        base_config().replace(harness_commit="0.4.2")


def test_unknown_scoring_mode_and_normalization_are_rejected() -> None:
    with pytest.raises(ValueError, match="scoring_mode"):
        base_config().replace(scoring_mode="vibes")
    with pytest.raises(ValueError, match="normalization"):
        base_config().replace(normalization="length")


def test_generative_scoring_needs_a_token_budget() -> None:
    with pytest.raises(ValueError, match="max_new_tokens"):
        base_config().replace(scoring_mode="generative", max_new_tokens=0)


def test_config_is_frozen() -> None:
    """It cannot drift after a run starts. That is the point of freezing it."""
    cfg = base_config()
    with pytest.raises(FrozenInstanceError):
        cfg.n_shots = 0  # type: ignore[misc]


def test_default_normalization_is_byte() -> None:
    """The only one of the three comparable across different tokenizers."""
    assert base_config().normalization == "byte"


# ---------------------------------------------------------------------------
# The enforcement
# ---------------------------------------------------------------------------


ROWS = [
    {"question": "2 + 2 = ?", "choices": ["3", "4", "5", "6"], "answer": 1},
    {"question": "Capital of France?", "choices": ["Rome", "Paris", "Oslo", "Bonn"],
     "answer": 1},
    {"question": "H2O is?", "choices": ["salt", "water", "acid", "base"], "answer": 1},
]


def mc_task(cfg: EvalConfig) -> TaskSpec:
    return TaskSpec(
        task_id=cfg.task_id,
        dataset="synthetic",
        revision="v1",
        split="test",
        shot_split="train",
        n_shots=0,
        shot_seed=cfg.shot_seed,
        template=MC_TEMPLATE,
        mode=cfg.scoring_mode,
        normalization=cfg.normalization,
    )


def scorer(context: str, continuation: str) -> float:
    """A model that always prefers the second option. Deterministic on purpose."""
    return -1.0 if continuation in ("4", "Paris", "water") else -9.0


def test_run_comparison_refuses_a_model_run_under_a_different_config() -> None:
    cfg = base_config()
    good = EchoAdapter(name="ours", config=cfg, score_fn=scorer)
    # A tokenizer revision the caller did not ask for. Exactly the case
    # `effective_config()` exists to catch.
    drifted = EchoAdapter(
        name="theirs", config=cfg.replace(tokenizer_id="gpt2@v2"), score_fn=scorer
    )
    with pytest.raises(ConfigMismatch) as exc:
        run_comparison(cfg, [good, drifted], [mc_task(cfg)], {cfg.task_id: ROWS})
    assert "tokenizer_id" in str(exc.value)
    assert exc.value.model == "theirs"


def test_run_comparison_emits_one_row_per_model_under_one_hash() -> None:
    cfg = base_config()
    adapters = [
        EchoAdapter(name=name, config=cfg, score_fn=scorer)
        for name in ("ours", "baseline-a")
    ]
    rows = run_comparison(cfg, adapters, [mc_task(cfg)], {cfg.task_id: ROWS})
    assert len(rows) == 2
    assert {r.config_hash for r in rows} == {cfg.hash()}
    assert all(r.score == 1.0 for r in rows)


def test_run_comparison_refuses_a_task_whose_mode_differs_from_the_config() -> None:
    cfg = base_config()
    generative = replace(
        mc_task(cfg),
        mode="generative",
        sampling={"temperature": 0.0},
        extraction_id="mc.letter.v1",
    )
    with pytest.raises(ScoringModeError, match="different metrics"):
        run_comparison(
            cfg,
            [EchoAdapter(name="ours", config=cfg)],
            [generative],
            {cfg.task_id: ROWS},
        )


def test_enforce_config_reports_both_hashes() -> None:
    cfg = base_config()
    adapter = EchoAdapter(name="x", config=cfg.replace(dtype="bf16"))
    with pytest.raises(ConfigMismatch) as exc:
        enforce_config(adapter, cfg)
    assert exc.value.want == cfg.hash()
    assert exc.value.got != cfg.hash()
    assert "dtype" in exc.value.differing


def test_report_records_that_no_number_came_from_a_citation() -> None:
    cfg = base_config()
    rows = run_comparison(
        cfg,
        [EchoAdapter(name="ours", config=cfg, score_fn=scorer)],
        [mc_task(cfg)],
        {cfg.task_id: ROWS},
    )
    report = build_report(cfg, rows)
    assert report.config_hash == cfg.hash()
    assert any("citation" in note for note in report.notes)
    assert cfg.hash() in report.markdown()


def test_cost_estimate_is_the_forward_pass_formula() -> None:
    """Part I Ch16's cost with the backward term removed. Sanity, not precision."""
    hours = cost_gpu_hours(
        n_items_mc=4000,
        n_options=4,
        prompt_tokens=400,
        n_items_gen=300,
        max_new_tokens=256,
        n_params=7e9,
        peak_tflops=312.0,
    )
    assert 0.1 < hours < 10.0
