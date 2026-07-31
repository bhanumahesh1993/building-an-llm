"""Long-context retrieval, swept rather than sampled at one position.

Chapter 45 (Long-Context Models), Part III.

Needle in a haystack is the standard replacement for perplexity as a
long-context measure: plant a distinctive sentence at a controlled depth in a
long filler document, ask a question whose answer is that sentence, and sweep
both document length and needle depth.

Here is what a fully green grid actually establishes. The model can retrieve a
*single*, *lexically distinctive*, *verbatim* span from a document containing
*no similar distractors*, when the query names it almost directly. That is the
easiest retrieval task that can be constructed. Passing it is necessary and
nowhere near sufficient, and there are four specific things it does not test —
which are the four extra variants this module generates:

* **Multiple needles.** Two or three facts that must all be found and combined.
* **Multi-hop.** A fact whose retrieval depends on another fact retrieved
  elsewhere in the document.
* **Aggregation.** Questions over the whole context rather than one span: how
  many times, which is earliest, what is the total.
* **Distractors.** Near-duplicates of the needle planted elsewhere, which is
  what real documents contain and what turns retrieval into discrimination.

The RULER suite is built around exactly this critique, and its central finding
matters more than any individual score: **a model's effective context length
is typically well short of its claimed one.** So :func:`effective_length`
reports the longest length still meeting your accuracy bar on your *hardest*
variant, and that is the number that belongs on the model card instead of the
configured maximum.

Then position. Liu and colleagues documented **lost in the middle**: accuracy
as a function of where the relevant information sits is U-shaped, high at the
beginning and end and materially lower in the middle. The implication is
procedural and non-negotiable — **a single needle position is not a
measurement**. That is why ``depths`` and ``variants`` below are sequences
with no scalar shortcut: the function cannot be called at one depth on one
variant without the caller writing a one-element list and noticing they did
it. That is a small piece of API design doing real work.

Two more items belong in the report and are usually missing. **Cost per
length**, because a context length you cannot afford to serve is not a
capability. And **contamination**, from Chapter 25, which bites unusually hard
here: needle-style tasks are simple enough to be synthesized into training
data, deliberately or otherwise, and a model trained on them is trained on the
benchmark.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import product

import numpy as np

from llmbook.eval.report import bootstrap_ci

VARIANTS: tuple[str, ...] = (
    "single",
    "multi",
    "hop",
    "aggregate",
    "distractor",
)

#: Ordered easiest to hardest. ``effective_length`` reports against the
#: hardest variant present, because a length at which only single-needle
#: retrieval works is not a context length anyone can use.
VARIANT_DIFFICULTY: dict[str, int] = {
    "single": 0,
    "distractor": 1,
    "multi": 2,
    "hop": 3,
    "aggregate": 4,
}

_FILLER = (
    "The committee reviewed the quarterly figures and adjourned. "
    "Rainfall in the northern districts remained below the seasonal average. "
    "The library extended its opening hours through the end of the term. "
    "Several proposals were tabled for discussion at the next session. "
)


@dataclass(frozen=True)
class NeedleProbe:
    """One assembled long-context retrieval item.

    Attributes:
        context: The haystack with the needle or needles planted.
        question: The query.
        answer: The gold answer.
        length: Approximate context length in words.
        depth: Fraction of the way through the document the needle sits.
        variant: Which of the five task shapes this is.
    """

    context: str
    question: str
    answer: str
    length: int
    depth: float
    variant: str


def _filler_words(n: int, rng: random.Random) -> list[str]:
    words = _FILLER.split()
    out: list[str] = []
    while len(out) < n:
        out.extend(words)
    rng.shuffle(out)
    return out[:n]


def build_probe(
    length: int, depth: float, variant: str, *, seed: int = 0
) -> NeedleProbe:
    """Assemble one probe. Synthetic on purpose.

    Synthetic filler is what makes the sweep reproducible without a corpus,
    and it is also the reason a green grid means less than it looks like:
    filler this bland contains no distractors, so ``single`` is the easiest
    retrieval task that can be constructed. The other four variants exist
    because of that.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; have {VARIANTS}")
    if not 0.0 <= depth <= 1.0:
        raise ValueError(f"depth must be in [0, 1], got {depth}")
    rng = random.Random((seed, length, round(depth, 4), variant).__hash__())
    words = _filler_words(max(length, 32), rng)
    at = min(int(len(words) * depth), len(words) - 1)

    if variant == "single":
        code = f"{rng.randint(1000, 9999)}"
        needle = f"The vault access code is {code}."
        words.insert(at, needle)
        return NeedleProbe(
            " ".join(words), "What is the vault access code?", code,
            length, depth, variant,
        )

    if variant == "distractor":
        code = f"{rng.randint(1000, 9999)}"
        decoys = [f"{rng.randint(1000, 9999)}" for _ in range(3)]
        words.insert(at, f"The vault access code is {code}.")
        for i, decoy in enumerate(decoys):
            pos = min((at + (i + 1) * len(words) // 5) % len(words), len(words) - 1)
            words.insert(pos, f"The archive reference code is {decoy}.")
        return NeedleProbe(
            " ".join(words),
            "What is the vault access code, not the archive reference?",
            code,
            length,
            depth,
            variant,
        )

    if variant == "multi":
        a, b = rng.randint(10, 99), rng.randint(10, 99)
        words.insert(at, f"The first shipment carried {a} crates.")
        second = min(at + len(words) // 3, len(words) - 1)
        words.insert(second, f"The second shipment carried {b} crates.")
        return NeedleProbe(
            " ".join(words),
            "How many crates did the two shipments carry in total?",
            str(a + b),
            length,
            depth,
            variant,
        )

    if variant == "hop":
        key = rng.choice(["blue", "green", "amber"])
        value = f"{rng.randint(1000, 9999)}"
        words.insert(at, f"The active channel is {key}.")
        second = min(at + len(words) // 4, len(words) - 1)
        words.insert(second, f"The {key} channel identifier is {value}.")
        return NeedleProbe(
            " ".join(words),
            "What is the identifier of the active channel?",
            value,
            length,
            depth,
            variant,
        )

    # aggregate
    n_marks = rng.randint(3, 6)
    for i in range(n_marks):
        pos = min(at + i * max(len(words) // (n_marks + 1), 1), len(words) - 1)
        words.insert(pos, "An inspection was recorded.")
    return NeedleProbe(
        " ".join(words),
        "How many inspections were recorded?",
        str(n_marks),
        length,
        depth,
        variant,
    )


@dataclass(frozen=True)
class SweepRow:
    """One cell of the grid, with its interval over trials.

    Attributes:
        length: Context length in words.
        depth: Needle depth as a fraction.
        variant: Task shape.
        acc: Accuracy over trials.
        ci: 95% bootstrap interval.
        n_trials: Trials at this cell.
    """

    length: int
    depth: float
    variant: str
    acc: float
    ci: tuple[float, float]
    n_trials: int


@dataclass
class SweepTable:
    """The grid, with the reading rules attached.

    A flat accuracy-against-depth curve is a sign the task is too easy rather
    than that the model is too good, which is the single most useful thing to
    know when a needle grid comes back entirely green.
    """

    rows: list[SweepRow] = field(default_factory=list)

    def add(self, row: SweepRow) -> None:
        self.rows.append(row)

    @property
    def lengths(self) -> list[int]:
        return sorted({r.length for r in self.rows})

    @property
    def depths(self) -> list[float]:
        return sorted({r.depth for r in self.rows})

    @property
    def variants(self) -> list[str]:
        return sorted(
            {r.variant for r in self.rows},
            key=lambda v: VARIANT_DIFFICULTY.get(v, 99),
        )

    def at(self, length: int, variant: str) -> list[SweepRow]:
        """Every depth at one length and variant, in depth order."""
        return sorted(
            (r for r in self.rows if r.length == length and r.variant == variant),
            key=lambda r: r.depth,
        )

    def mean_accuracy(self, length: int, variant: str) -> float:
        """Accuracy at one length and variant, averaged over depths.

        Averaged over depths rather than measured at one, because a single
        depth is not a measurement.
        """
        cells = self.at(length, variant)
        return sum(c.acc for c in cells) / len(cells) if cells else 0.0

    def middle_dip(self, length: int, variant: str) -> float:
        """Edge accuracy minus middle accuracy: lost-in-the-middle, quantified.

        Positive means the U shape is present. Near zero at a length where
        accuracy is also high means the task is not discriminating.
        """
        cells = self.at(length, variant)
        if len(cells) < 3:
            return 0.0
        edges = [cells[0].acc, cells[-1].acc]
        middle = [c.acc for c in cells[1:-1]]
        return sum(edges) / 2.0 - sum(middle) / len(middle)

    def grid(self, variant: str = "single") -> str:
        """The familiar depth-by-length grid, as text."""
        depths = self.depths
        header = "  length  " + "  ".join(f"d={d:.2f}" for d in depths)
        lines = [f"variant: {variant}", header]
        for length in self.lengths:
            cells = {r.depth: r.acc for r in self.at(length, variant)}
            row = "  ".join(f"{cells.get(d, float('nan')):>6.2f}" for d in depths)
            lines.append(f"{length:>8}  {row}")
        return "\n".join(lines)


def sweep_retrieval(
    model: object,
    lengths: Sequence[int],
    depths: Sequence[float],
    variants: Sequence[str] = VARIANTS,
    trials: int = 20,
    *,
    run_probe: Callable[[object, NeedleProbe], bool] | None = None,
    seed: int = 0,
) -> SweepTable:
    """Accuracy over (length, depth, variant); CIs over trials.

    Args:
        model: Anything ``run_probe`` knows how to query.
        lengths: Context lengths in words. A sequence, with no scalar
            shortcut.
        depths: Needle depths as fractions. Also a sequence, and for the same
            reason: a single needle position is not a measurement.
        variants: Task shapes. Defaults to all five, because a single-needle
            grid measures the easiest retrieval task that can be constructed.
        trials: Trials per cell. The interval is over these.
        run_probe: ``(model, probe) -> bool``. Injected so the sweep is
            testable without a model and so the same grid can be run against a
            checkpoint, an API, or a deliberately imperfect stub.
        seed: Base seed for probe construction.
    """
    # A bare number is not caught by "not a string": `depths=0.5` used to
    # fail three frames down inside `itertools.product` with "'float' object
    # is not iterable", which is exactly the mistake this check exists to
    # name at the call site instead.
    for name, value in (("lengths", lengths), ("depths", depths), ("variants", variants)):
        if isinstance(value, (str, bytes, int, float)):
            raise TypeError(
                f"{name} must be sequences, not scalars (got {value!r} for "
                f"{name}); wrap it in a one-element list if that is really "
                f"what you want"
            )
    if not lengths or not depths or not variants:
        raise ValueError("sweep needs at least one length, depth, and variant")
    scorer = run_probe or default_run_probe
    table = SweepTable()
    for n, d, v in product(lengths, depths, variants):
        hits = [
            scorer(model, build_probe(n, d, v, seed=seed + s))
            for s in range(trials)
        ]
        arr = np.array(hits, dtype=float)
        acc, lo, hi = bootstrap_ci(arr, n_boot=1000, seed=seed)
        table.add(
            SweepRow(
                length=n, depth=d, variant=v, acc=acc, ci=(lo, hi), n_trials=trials
            )
        )
    return table


def default_run_probe(model: object, probe: NeedleProbe) -> bool:
    """Ask the model and check whether the gold answer appears in the output.

    Substring containment rather than exact match, because a needle test is a
    *retrieval* test: a model that says "the vault access code is 4821" has
    retrieved it, and an exact-match rule would score that zero and turn a
    retrieval measurement into a formatting one.
    """
    generate = getattr(model, "generate_text", None) or getattr(
        model, "generate", None
    )
    if generate is None:
        raise TypeError(
            "default_run_probe needs a model with a `generate` method; pass "
            "run_probe= to plug in your own adapter"
        )
    text = generate(f"{probe.context}\n\n{probe.question}\nAnswer:")
    return probe.answer in str(text)


def effective_length(table: SweepTable, bar: float = 0.90) -> int | None:
    """Longest length still meeting the accuracy bar on the hardest variant.

    This is the number that belongs on the model card. The configured maximum
    is a configuration detail; the effective length is a capability, and the
    gap between them is typically large.

    Returns ``None`` when no length clears the bar, which is a real answer and
    should be printed as one rather than rounded up to the shortest length
    tested.
    """
    variants = table.variants
    if not variants:
        return None
    hardest = variants[-1]
    passing = [
        length
        for length in table.lengths
        if table.mean_accuracy(length, hardest) >= bar
    ]
    return max(passing) if passing else None


def cost_per_length(
    lengths: Sequence[int],
    n_params: float,
    n_layer: int,
    n_embd: int,
    kv_bytes_per_token: int,
    memory_gib: float,
) -> str:
    """Prefill FLOPs, cache bytes, and maximum batch at each length.

    A context length you cannot afford to serve is not a capability, so this
    table belongs beside the accuracy grid rather than in a separate capacity
    document. The attention term is quadratic and crosses over the linear term
    at roughly ``n = 12d``, which is sooner than people expect.
    """
    lines = [
        f"{'length':>8}  {'prefill TFLOPs':>15}  {'KV GiB':>9}  {'max batch':>10}"
    ]
    for n in lengths:
        dense = 2.0 * n_params * n
        attn = 2.0 * n * n * n_embd * n_layer
        kv_gib = kv_bytes_per_token * n / 2**30
        max_batch = int(memory_gib / kv_gib) if kv_gib > 0 else 0
        lines.append(
            f"{n:>8}  {(dense + attn) / 1e12:>15.2f}  {kv_gib:>9.3f}  "
            f"{max_batch:>10}"
        )
    return "\n".join(lines)


def attention_crossover(n_embd: int) -> int:
    """Sequence length at which attention costs as much as everything else.

    Per layer, attention is about ``2 n^2 d`` FLOPs and the rest is about
    ``24 d^2 n``; setting them equal gives ``n* = 12d``. Know which side of it
    you are on before planning a run.
    """
    return 12 * n_embd
