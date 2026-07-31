"""Self-instruct: expand a hand-written seed set with the generator's priors.

Chapter 48 (Synthetic Data).

Start from a small hand-written seed set of instructions, sample a few as
in-context examples, and ask a model to write new instructions in the same
spirit. Those are then answered by the same or another model, and the pairs
become training data.

**Where the new signal comes from: the generator's own priors about what an
instruction looks like.** That is the whole character of the method, and it
sets both its strength and its failure. The corpus expands quickly, and it
drifts toward whatever the generator finds natural — which is why **the seed
set's diversity bounds the result's diversity far more tightly than people
expect**. Ten seeds that are all "write a function that..." produce ten
thousand examples that are all "write a function that...", and every
surface-quality heuristic will rate them highly.

So ``SelfInstruct`` exposes the two knobs that matter, ``n_shot`` and the seed
pool, and ``seed_diversity`` measures the ceiling before you spend anything:
the distinct-n-gram ratio of the seed set is the number the corpus will regress
toward, not improve on.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field

from llmbook.data.synth.provenance import (
    Example,
    Generator,
    Seed,
    Verifier,
    generate,
)

DEFAULT_N_SHOT = 3

PROMPT = """You are extending a set of task instructions.

Here are {n} examples of the kinds of instruction in the set:

{shots}

Write one new instruction in the same spirit. It must be a different task
from every example above, it must be answerable without additional context,
and it must be one sentence.

New instruction:"""


@dataclass
class SelfInstruct:
    """The method object. ``render`` produces the exact prompt that is hashed.

    ``seed`` is one instruction and ``pool`` is everything else, because the
    in-context examples are part of the prompt and therefore part of the
    provenance: two calls with different shots are different generations and
    must hash differently.
    """

    pool: Sequence[Seed]
    name: str = "self_instruct"
    k: int = 4
    n_shot: int = DEFAULT_N_SHOT
    rng: random.Random = field(default_factory=lambda: random.Random(0))

    def render(self, seed: Seed) -> str:
        others = [s for s in self.pool if s.text != seed.text]
        shots = [seed.text, *[s.text for s in self._sample(others)]]
        body = "\n".join(f"- {text}" for text in shots)
        return PROMPT.format(n=len(shots), shots=body)

    def _sample(self, pool: Sequence[Seed]) -> list[Seed]:
        take = min(max(self.n_shot - 1, 0), len(pool))
        # A seeded RNG rather than random.sample on the global one: the prompt
        # is hashed into the provenance record, so a prompt that changes
        # between runs makes two identical corpora look like different ones.
        return self.rng.sample(list(pool), take) if take else []

    def run(
        self, seeds: Sequence[Seed], gen: Generator, verify: Verifier | None = None
    ) -> list[Example]:
        out: list[Example] = []
        for seed in seeds:
            out.extend(generate(seed, self, gen, verify))
        return out


def seed_diversity(pool: Sequence[Seed], n: int = 4) -> float:
    """Distinct n-gram ratio of the seed set. The ceiling, measured up front.

    Run this before generating rather than after. The seed set's diversity
    bounds the output's, so a low number here is a corpus you have already
    decided will be homogeneous, and the fix is more seeds rather than more
    samples.
    """
    grams: list[tuple[str, ...]] = []
    for seed in pool:
        tokens = seed.text.lower().split()
        grams.extend(
            tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1))
        )
    return len(set(grams)) / len(grams) if grams else 0.0


SEED_INSTRUCTIONS: tuple[str, ...] = (
    "Summarize the following paragraph in one sentence.",
    "Convert this list of dates into ISO-8601 format.",
    "Explain why this SQL query returns duplicate rows.",
    "Rewrite this error message so a non-engineer can act on it.",
    "Given a function signature, write three edge-case tests.",
    "Translate this shell pipeline into an equivalent Python script.",
)


def default_seeds() -> list[Seed]:
    """A small hand-written pool, deliberately spread across task shapes."""
    return [Seed(text=text, uri="seeds/self_instruct.txt") for text in SEED_INSTRUCTIONS]
