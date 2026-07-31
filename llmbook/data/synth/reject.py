"""Rejection sampling, and the bound it cannot cross.

Chapter 48 (Synthetic Data).

Take a prompt x and a model pi. Sample k completions independently, and let
``V(y)`` in {0, 1} be a verifier: a math checker, a test suite, a compiler, a
schema validator. Keep the completions with ``V(y) = 1`` and fine-tune on
them. The kept set is drawn from the model's own distribution conditioned on
passing:

    pi+(y | x) = pi(y | x) V(y) / sum_y' pi(y' | x) V(y')

Fine-tuning on samples from pi+ moves pi toward pi+. This is expert iteration,
and it works for the same reason best-of-n sampling works at inference: it
converts extra compute into a better-conditioned distribution, and then,
unlike best-of-n, it bakes the improvement into the weights so you stop paying
for it at serving time.

**Two facts fall directly out of the denominator.**

*You cannot sample what you cannot generate.* If pi assigns essentially zero
probability to any correct completion of x, then no value of k produces one.
Rejection sampling amplifies capability that already exists in the tail of the
distribution; it does not create capability. A model at 3% pass rate on a
problem class will improve; a model at 0% will not, and increasing k will only
spend money confirming it.

*The yield tells you when to stop.* As training proceeds, p rises toward 1 on
the prompts you are training on, which means the marginal information per
sample falls toward zero. Track the mean p per round. When it is high, your
prompt set has been exhausted and you need harder prompts, not more samples.

**And a subtler failure the formula makes visible.** Fine-tuning on pi+
concentrates probability on the completions that passed, which are
disproportionately the short, formulaic, low-variance ones, because those are
the ones a model produces reliably. Over several rounds the outputs get
shorter and more uniform, pass rates stay high, and diversity collapses. This
is the same mechanism as entropy collapse in Chapter 31, arriving through a
different door. Measure completion length and n-gram diversity every round,
not just accuracy — which is why ``reject_sample`` returns statistics
alongside the data rather than logging them separately. A pipeline that only
returns kept completions will happily run six rounds past the point of
usefulness.

Sources:
    Shao et al., "DeepSeekMath" — arXiv:2402.03300. The verifiable-reward
    framing this verifier reuses.
    DeepSeek-AI, "DeepSeek-R1" — arXiv:2501.12948. The pure-RL result that
    makes verifier quality, rather than generator quality, the binding
    constraint on reasoning data.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from statistics import mean

from llmbook.data.synth.provenance import (
    Example,
    Generator,
    Seed,
    Verifier,
    generate,
)

DEFAULT_K = 8
DEFAULT_STOP_PASS_RATE = 0.85


@dataclass(frozen=True)
class RoundStats:
    """The data *and* the statistics, returned together on purpose."""

    prompt: str
    kept: list[str]
    pass_rate: float
    mean_len: float
    distinct_4gram: float

    @property
    def exhausted(self) -> bool:
        """True when this prompt has stopped teaching the model anything."""
        return self.pass_rate >= DEFAULT_STOP_PASS_RATE


def distinct_ngrams(items: Sequence[str], n: int = 4) -> float:
    """Distinct n-gram ratio over a set of completions.

    Surface repetition and stock phrases. Enforce a floor **per round**, not
    per corpus: a corpus-level average hides a collapse that started three
    rounds ago and is now most of what you are generating.
    """
    grams: list[tuple[str, ...]] = []
    for item in items:
        tokens = str(item).lower().split()
        grams.extend(
            tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1))
        )
    return len(set(grams)) / len(grams) if grams else 0.0


class Policy:
    """The sampling interface ``reject_sample`` needs. Anything with ``sample``."""

    def sample(self, prompt: str, n: int, temperature: float) -> list[str]:
        raise NotImplementedError


def reject_sample(
    model: Policy, prompt: str, verify: Verifier, k: int = 8
) -> RoundStats:
    """Sample k, keep verified. Yield is the signal worth logging."""
    outs = model.sample(prompt, n=k, temperature=0.9)
    kept = [y for y in outs if verify(y) == 1]
    return RoundStats(
        prompt=prompt,
        kept=kept,
        pass_rate=len(kept) / k,  # p(x): drives stopping
        mean_len=mean(len(y) for y in kept) if kept else 0.0,
        distinct_4gram=distinct_ngrams(kept, n=4),
    )


@dataclass
class Reject:
    """The method object, so rejection sampling shares the ``Method`` shape."""

    verify: Verifier
    name: str = "reject"
    k: int = DEFAULT_K
    round_index: int = 0
    template: str = "{instruction}"

    def render(self, seed: Seed) -> str:
        return self.template.format(instruction=seed.text)

    def run(
        self, seeds: Sequence[Seed], gen: Generator, verify: Verifier | None = None
    ) -> list[Example]:
        checker = verify if verify is not None else self.verify
        out: list[Example] = []
        for seed in seeds:
            kept = generate(seed, self, gen, checker)
            out.extend(e.with_verification(True) for e in kept)
        return out


@dataclass
class YieldTracker:
    """Stop on yield, not on accuracy. The rule Chapter 48 argues for.

    ``should_stop`` fires when the mean pass rate crosses the ceiling, which
    means the model is increasingly producing completions it would have
    produced anyway. It also fires on a diversity floor, because high pass
    rates plus shrinking completions is the concentration failure, and the
    accuracy curve looks fine right up until the model is worse at everything
    outside the prompt set.
    """

    stop_pass_rate: float = DEFAULT_STOP_PASS_RATE
    min_distinct_4gram: float = 0.35
    max_length_drop: float = 0.25
    rounds: list[dict[str, float]] = field(default_factory=list)

    def observe(self, stats: Sequence[RoundStats]) -> dict[str, float]:
        if not stats:
            raise ValueError("a round with no prompts measures nothing")
        kept = [y for s in stats for y in s.kept]
        row = {
            "round": float(len(self.rounds)),
            "mean_pass_rate": mean(s.pass_rate for s in stats),
            "mean_len": mean(len(y) for y in kept) if kept else 0.0,
            "distinct_4gram": distinct_ngrams(kept, n=4),
            "n_kept": float(len(kept)),
            "n_zero_pass": float(sum(1 for s in stats if s.pass_rate == 0.0)),
        }
        self.rounds.append(row)
        return row

    def should_stop(self) -> tuple[bool, str]:
        """``(stop, reason)``. Read the reason; the three differ in the fix."""
        if not self.rounds:
            return False, ""
        last = self.rounds[-1]
        if last["mean_pass_rate"] >= self.stop_pass_rate:
            return True, (
                f"mean pass rate {last['mean_pass_rate']:.2f} >= "
                f"{self.stop_pass_rate:.2f}: the prompt set is exhausted. You "
                "need harder prompts, not more samples."
            )
        if last["distinct_4gram"] < self.min_distinct_4gram:
            return True, (
                f"distinct 4-gram ratio {last['distinct_4gram']:.2f} < "
                f"{self.min_distinct_4gram:.2f}: the outputs are converging on "
                "a small set of phrasings. This is entropy collapse arriving "
                "through the rejection-sampling door."
            )
        first = self.rounds[0]
        if first["mean_len"] and last["mean_len"] < first["mean_len"] * (
            1 - self.max_length_drop
        ):
            return True, (
                f"mean completion length fell from {first['mean_len']:.0f} to "
                f"{last['mean_len']:.0f}: short and formulaic completions are "
                "crowding out the rest, which is the earliest visible sign of "
                "concentration."
            )
        return False, ""

    def zero_pass_prompts(self, stats: Sequence[RoundStats]) -> list[str]:
        """Prompts where k more samples will only spend money.

        Check the pass-rate distribution before scaling k. Prompts at zero
        need a stronger model or easier prompts; increasing k on them raises
        sampling cost linearly and leaves the kept set empty.
        """
        return [s.prompt for s in stats if s.pass_rate == 0.0]

    def render(self) -> str:
        head = f"{'round':>5} {'pass':>6} {'len':>7} {'4gram':>6} {'kept':>6}"
        lines = [head, "-" * len(head)]
        for row in self.rounds:
            lines.append(
                f"{row['round']:>5.0f} {row['mean_pass_rate']:>6.2f} "
                f"{row['mean_len']:>7.1f} {row['distinct_4gram']:>6.2f} "
                f"{row['n_kept']:>6.0f}"
            )
        stop, reason = self.should_stop()
        lines.append("")
        lines.append(f"stop: {stop}" + (f" -- {reason}" if reason else ""))
        return "\n".join(lines)


def run_rounds(
    model: Policy,
    prompts: Sequence[str],
    verify: Verifier,
    *,
    k: int = DEFAULT_K,
    max_rounds: int = 5,
    tracker: YieldTracker | None = None,
) -> tuple[list[RoundStats], YieldTracker]:
    """Sample round after round, halting on the yield rule rather than accuracy."""
    watch = tracker or YieldTracker()
    produced: list[RoundStats] = []
    for _ in range(max_rounds):
        stats = [reject_sample(model, prompt, verify, k=k) for prompt in prompts]
        produced.extend(stats)
        watch.observe(stats)
        stop, _reason = watch.should_stop()
        if stop:
            break
    return produced, watch


def exact_match_verifier(reference: Callable[[str], str]) -> Verifier:
    """Build a verifier from a reference function. The cheap, exact instrument.

    Use verification wherever it exists. Judging imports every bias from
    Chapter 24, and self-preference is especially damaging here because the
    judge is frequently the same family as the generator and will
    systematically prefer its own output.
    """

    def verify(output: str) -> bool:
        return reference(output) == output.strip()

    return verify
