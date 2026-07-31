"""The quantized variant lattice: build the variants, then measure them.

Chapter 51 (Distributing a Model at Scale).

A release is not a file. At the point where anybody actually uses it, a
release is a lattice: the source weights in full precision, and a set of
quantized variants at different points on the size-and-quality curve, each
usable by a different class of machine.

**The design rule of this module is that a variant does not exist until it has
been measured.** ``build_matrix`` takes an exported checkpoint and a list of
target types, calls ``to_gguf`` for each, and then runs three measurements per
variant on a fixed seed: file size on disk, held-out bits per byte, and decode
throughput at a fixed batch size and context length. The three go into one
record, and ``model_card.render_variant_table`` renders the card's table
straight from those records. Nothing is transcribed by hand, which means the
table in the card cannot disagree with the files in the repository.

The measurement configuration is pinned in the same way Chapter 25 pins an
evaluation configuration, and for the same reason: a quantization table whose
rows were measured at different context lengths or batch sizes is comparing
variants against each other on an axis that has nothing to do with
quantization, and the throughput column will quietly encode whatever changed
between runs. ``MeasurementConfig.fingerprint`` is what you print beside the
table so a reader can tell.

The shape of the result generalizes even though the numbers do not: a long
flat region where you buy size reductions almost for free, and a knee where
you stop. That knee is the single most useful thing a variant table
communicates, and it is invisible unless you measure. ``find_knee`` locates it
the same way every time so two releases are comparable.

Sources:
    ``ggml-org/llama.cpp`` — github.com/ggml-org/llama.cpp.
    Frantar et al., "GPTQ" — arXiv:2210.17323.
    Lin et al., "AWQ" — arXiv:2306.00978.
    Dettmers et al., "QLoRA" — arXiv:2305.14314 (the NF4 family referenced in
    Chapter 38's matrix).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from llmbook.release.to_gguf import (
    DEFAULT_TARGETS,
    QUANT_FAMILIES,
    ConverterUnavailable,
    convert_to_gguf,
)


@dataclass(frozen=True)
class MeasurementConfig:
    """Pinned, and printed beside the table. Chapter 25's discipline, reused.

    Every row in a variant table must be measured under these exact values or
    the table is not a comparison. ``fingerprint`` goes in the card.
    """

    batch_size: int = 1
    context_length: int = 512
    decode_tokens: int = 128
    seed: int = 0
    eval_tokens: int = 65_536
    prompt: str = "The quick brown fox"

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


@dataclass
class QuantVariant:
    """One measured variant. Every field is measured or read off the disk.

    ``bits_per_weight`` is the format's nominal figure and is the one number
    here that is *not* measured, which is exactly why ``file_bytes`` is: at
    frontier scale the naive calculation and the reported file size disagree
    by a wide margin, because what a converter did with your experts and which
    tensors it kept at higher precision are empirical facts. Publish measured
    file sizes, not computed ones.
    """

    name: str
    path: Path | None
    bits_per_weight: float
    file_bytes: int
    val_bits_per_byte: float
    delta_bits_per_byte: float
    decode_tok_s: float
    config_fingerprint: str = ""
    measured: bool = True

    @property
    def size_mb(self) -> float:
        return self.file_bytes / 1e6

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "path": str(self.path) if self.path else None,
            "bits_per_weight": self.bits_per_weight,
            "file_bytes": self.file_bytes,
            "size_mb": round(self.size_mb, 1),
            "val_bits_per_byte": self.val_bits_per_byte,
            "delta_bits_per_byte": self.delta_bits_per_byte,
            "decode_tok_s": self.decode_tok_s,
            "config_fingerprint": self.config_fingerprint,
            "measured": self.measured,
        }


@dataclass
class QuantMatrix:
    """The lattice, plus where its knee is and which variant to recommend."""

    variants: list[QuantVariant] = field(default_factory=list)
    config: MeasurementConfig = field(default_factory=MeasurementConfig)
    reference: str = "F16"

    def __len__(self) -> int:
        return len(self.variants)

    def by_name(self, name: str) -> QuantVariant | None:
        return next((v for v in self.variants if v.name == name), None)

    def knee(self) -> QuantVariant | None:
        """The variant past which quality falls off a cliff."""
        return find_knee(self.variants)

    def recommended(self) -> QuantVariant | None:
        """The smallest variant on the flat part of the curve.

        Consumers who are handed six quantizations and no measurements take
        the smallest file that fits and are quietly disappointed by the model.
        Naming a recommendation is the cheapest fix for that, and it has to
        come out of the same records as the table or it is a guess.
        """
        knee = self.knee()
        if knee is None:
            return self.variants[-1] if self.variants else None
        ordered = sorted(self.variants, key=lambda v: -v.bits_per_weight)
        before = [v for v in ordered if v.bits_per_weight > knee.bits_per_weight]
        return before[-1] if before else knee

    def write(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "measurement_config": asdict(self.config),
                    "config_fingerprint": self.config.fingerprint,
                    "reference": self.reference,
                    "variants": [v.as_dict() for v in self.variants],
                    "knee": (self.knee().name if self.knee() else None),
                    "recommended": (
                        self.recommended().name if self.recommended() else None
                    ),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return out

    def render(self) -> str:
        """The table as the card prints it, with the pinned config beneath."""
        head = "| Variant | Bits/weight | File size | Δ val bits/byte | Decode tok/s |"
        rule = "| --- | ---: | ---: | ---: | ---: |"
        rows = [
            f"| {v.name} | {v.bits_per_weight:.1f} | {v.size_mb:,.0f} MB | "
            f"{v.delta_bits_per_byte:+.3f} | {v.decode_tok_s:.0f} |"
            for v in self.variants
        ]
        knee = self.knee()
        tail = [
            "",
            f"Measured at batch {self.config.batch_size}, context "
            f"{self.config.context_length}, seed {self.config.seed} "
            f"(config `{self.config.fingerprint}`). One run, one machine: the "
            "shape generalizes, the numbers do not.",
        ]
        if knee is not None:
            tail.append(f"Knee at `{knee.name}`.")
        return "\n".join([head, rule, *rows, *tail])


def find_knee(variants: Sequence[QuantVariant]) -> QuantVariant | None:
    """The variant with the worst quality lost per bit removed.

    Walking from the reference downwards, each step costs some bits per weight
    and buys some quality degradation. The knee is the step where that
    exchange rate is worst — in the book's run, between Q4_K_M and IQ2_XXS,
    where a further 38% size reduction costs an order of magnitude more
    quality than every preceding step combined.

    Returns the variant *below* the knee, which is the first one you should
    not ship by default.
    """
    ordered = sorted(variants, key=lambda v: -v.bits_per_weight)
    if len(ordered) < 2:
        return None
    worst: QuantVariant | None = None
    worst_rate = float("-inf")
    for prev, cur in zip(ordered, ordered[1:]):
        bits_saved = prev.bits_per_weight - cur.bits_per_weight
        if bits_saved <= 0:
            continue
        rate = (cur.delta_bits_per_byte - prev.delta_bits_per_byte) / bits_saved
        if rate > worst_rate:
            worst_rate, worst = rate, cur
    return worst


def measure_variant(
    name: str,
    path: str | Path | None,
    *,
    bits_per_weight: float,
    evaluate: Callable[[str], float],
    throughput: Callable[[str], float],
    reference_bpb: float,
    config: MeasurementConfig,
) -> QuantVariant:
    """Three measurements on one variant, under one pinned configuration.

    Args:
        name: The quantization family, e.g. ``"Q4_K_M"``.
        path: The file on disk, or ``None`` when it was not built.
        bits_per_weight: The format's nominal figure.
        evaluate: Held-out bits per byte, reusing Chapter 23's evaluator.
        throughput: Decode tokens per second at the pinned batch and context.
        reference_bpb: The F16 number the delta is against.
        config: The pinned measurement configuration.

    Returns:
        One ``QuantVariant``. ``file_bytes`` comes from ``stat``, never from
        arithmetic.
    """
    key = str(path) if path is not None else name
    bpb = float(evaluate(key))
    return QuantVariant(
        name=name,
        path=Path(path) if path is not None else None,
        bits_per_weight=bits_per_weight,
        file_bytes=Path(path).stat().st_size if path and Path(path).exists() else 0,
        val_bits_per_byte=bpb,
        delta_bits_per_byte=bpb - reference_bpb,
        decode_tok_s=float(throughput(key)),
        config_fingerprint=config.fingerprint,
    )


def build_matrix(
    src: str | Path,
    out_dir: str | Path,
    *,
    evaluate: Callable[[str], float],
    throughput: Callable[[str], float],
    targets: Sequence[str] = DEFAULT_TARGETS,
    config: MeasurementConfig | None = None,
    model_name: str = "model",
    convert: bool = True,
) -> QuantMatrix:
    """Build the variants, then measure every one of them.

    ``convert=False`` measures files that already exist, which is what you
    want on a second run and what the tests use: the measurement half runs
    with no llama.cpp installed, and only the conversion half needs it. A
    missing converter raises ``ConverterUnavailable`` from ``convert_to_gguf``
    rather than silently producing an unmeasured matrix.
    """
    cfg = config or MeasurementConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if convert:
        convert_to_gguf(src, out, targets, model_name=model_name)

    reference_name = targets[0] if targets else "F16"
    reference_path = out / f"{model_name}-{reference_name}.gguf"
    reference_bpb = float(
        evaluate(str(reference_path) if reference_path.exists() else reference_name)
    )

    variants: list[QuantVariant] = []
    for quant in targets:
        path = out / f"{model_name}-{quant}.gguf"
        variants.append(
            measure_variant(
                quant,
                path if path.exists() else None,
                bits_per_weight=QUANT_FAMILIES[quant],
                evaluate=evaluate,
                throughput=throughput,
                reference_bpb=reference_bpb,
                config=cfg,
            )
        )
    return QuantMatrix(variants=variants, config=cfg, reference=reference_name)


def timed_decode(generate: Callable[[int], None], n_tokens: int) -> float:
    """Decode tokens per second, wall clock, no warm-up subtracted.

    No warm-up subtraction on purpose. A consumer's first impression of a
    variant includes the warm-up, and a throughput column that quietly
    excludes it reports a number nobody will reproduce.
    """
    started = time.perf_counter()
    generate(n_tokens)
    elapsed = time.perf_counter() - started
    return n_tokens / elapsed if elapsed > 0 else 0.0


def storage_bytes(n_params: float, bits_per_weight: float) -> float:
    """``parameters * bits / 8``. Exact for a dense model, and only that.

    Chapter 51 works this once because the arithmetic is exact for a dense
    model and misleading at the frontier: a 2.8-trillion-parameter
    mixture-of-experts model at four bits computes to roughly 1.4 TB, and
    reported Q4 GGUF variants at that scale land in the 300 to 400 GB range.
    The discrepancy is the lesson. Publish measured sizes.
    """
    return n_params * bits_per_weight / 8.0


def load_matrix(path: str | Path) -> QuantMatrix:
    """Read a matrix back, for a card regeneration that reruns nothing."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = MeasurementConfig(**raw["measurement_config"])
    variants = [
        QuantVariant(
            name=v["name"],
            path=Path(v["path"]) if v.get("path") else None,
            bits_per_weight=float(v["bits_per_weight"]),
            file_bytes=int(v["file_bytes"]),
            val_bits_per_byte=float(v["val_bits_per_byte"]),
            delta_bits_per_byte=float(v["delta_bits_per_byte"]),
            decode_tok_s=float(v["decode_tok_s"]),
            config_fingerprint=v.get("config_fingerprint", ""),
            measured=bool(v.get("measured", True)),
        )
        for v in raw["variants"]
    ]
    return QuantMatrix(
        variants=variants, config=cfg, reference=raw.get("reference", "F16")
    )


__all__ = [
    "ConverterUnavailable",
    "MeasurementConfig",
    "QuantMatrix",
    "QuantVariant",
    "build_matrix",
    "find_knee",
    "load_matrix",
    "measure_variant",
    "storage_bytes",
    "timed_decode",
]
