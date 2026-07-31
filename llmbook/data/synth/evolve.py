"""Evol-instruct: rewrite instructions to be harder, along explicit axes.

Chapter 48 (Synthetic Data).

Take existing instructions and rewrite them to be harder along explicit axes:
add a constraint, deepen the reasoning required, increase concreteness,
broaden the scope. Each round is applied to the previous round's output, so
difficulty compounds.

**Where the new signal comes from: the transformation operators**, which are
hand-designed and therefore auditable. That is the method's real advantage
over self-instruct — you can read the list of things it is allowed to do to an
instruction, and argue about it.

**The characteristic failure is that difficulty and artificiality rise
together.** By round four you have instructions no user would write, and a
model tuned on them answers real questions in an oddly baroque register.
``Evolve`` therefore tracks the round index in the provenance record and
``artificiality_signals`` reports the two things that move first: instruction
length and the density of constraint words. Watch them against round zero, not
against the previous round, or you will not see a drift that compounds.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from llmbook.data.synth.provenance import (
    Example,
    Generator,
    Seed,
    Verifier,
    generate,
)

# The operators, written out because they are the auditable part. Adding one
# is a decision somebody can review; a model deciding for itself what "harder"
# means is not.
OPERATORS: dict[str, str] = {
    "add_constraint": (
        "Rewrite the instruction so it carries one additional, concrete "
        "constraint that a correct answer must satisfy."
    ),
    "deepen_reasoning": (
        "Rewrite the instruction so answering it requires at least one more "
        "reasoning step, without making it longer than two sentences."
    ),
    "increase_concreteness": (
        "Rewrite the instruction to name specific values, formats, or systems "
        "in place of general ones."
    ),
    "broaden_scope": (
        "Rewrite the instruction so it covers a related case as well, while "
        "staying a single task."
    ),
}

PROMPT = """{operator}

Keep it something a real user would plausibly write. Do not add preamble.

Original instruction:
{instruction}

Rewritten instruction:"""

_CONSTRAINT_WORDS = re.compile(
    r"\b(?:must|should|exactly|at least|at most|without|only|ensure|"
    r"in addition|furthermore|moreover|also|while|but not)\b",
    re.IGNORECASE,
)


@dataclass
class Evolve:
    """One evolution round. ``round_index`` is carried into the record."""

    operator: str = "add_constraint"
    name: str = "evolve"
    k: int = 1
    round_index: int = 1
    history: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.operator not in OPERATORS:
            raise ValueError(
                f"unknown operator {self.operator!r}; the operator list is "
                f"the auditable part of this method: {sorted(OPERATORS)}"
            )

    def render(self, seed: Seed) -> str:
        return PROMPT.format(
            operator=OPERATORS[self.operator], instruction=seed.text
        )

    def run(
        self, seeds: Sequence[Seed], gen: Generator, verify: Verifier | None = None
    ) -> list[Example]:
        out: list[Example] = []
        for seed in seeds:
            out.extend(generate(seed, self, gen, verify))
        self.history.append(self.operator)
        return out


def evolve_rounds(
    seeds: Sequence[Seed],
    gen: Generator,
    rounds: int = 3,
    operators: Sequence[str] = tuple(OPERATORS),
    verify: Verifier | None = None,
) -> tuple[list[Example], list[dict[str, float]]]:
    """Apply operators round after round, tracking artificiality as you go.

    Returns ``(examples, per_round_signals)``. Read the signals against round
    zero: the drift is what tells you which round you should have stopped at,
    and it compounds, so a per-round comparison hides it.
    """
    baseline = artificiality_signals([s.text for s in seeds])
    current = list(seeds)
    produced: list[Example] = []
    signals: list[dict[str, float]] = [{**baseline, "round": 0.0}]
    for r in range(1, rounds + 1):
        method = Evolve(operator=operators[(r - 1) % len(operators)], round_index=r)
        examples = method.run(current, gen, verify)
        produced.extend(examples)
        texts = [e.text for e in examples]
        row = artificiality_signals(texts)
        row["round"] = float(r)
        row["length_drift"] = row["mean_words"] - baseline["mean_words"]
        row["constraint_drift"] = (
            row["constraint_density"] - baseline["constraint_density"]
        )
        signals.append(row)
        current = [Seed(text=t, uri=s.uri) for t, s in zip(texts, current)]
    return produced, signals


def artificiality_signals(texts: Sequence[str]) -> dict[str, float]:
    """Mean length and constraint-word density. The two that move first."""
    if not texts:
        return {"mean_words": 0.0, "constraint_density": 0.0}
    words = [len(t.split()) for t in texts]
    density = [
        len(_CONSTRAINT_WORDS.findall(t)) / max(len(t.split()), 1) for t in texts
    ]
    return {
        "mean_words": sum(words) / len(words),
        "constraint_density": sum(density) / len(density),
    }
