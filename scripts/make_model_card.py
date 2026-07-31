#!/usr/bin/env python3
"""Render a model card from run records, not from memory.

Chapter 26 (Safety Evaluation and Cards) writes the evaluation half; Chapter
51 (Packaging and Publishing a Release) ships the result inside the published
model directory.

    python scripts/make_model_card.py --run out/small --out out/small/MODEL_CARD.md
    python scripts/make_model_card.py --run out/small --system-card
    python scripts/make_model_card.py --template

The argument the book makes is that a card is a build artifact. Every section
below is rendered from a file some earlier stage wrote: the architecture from
`model_config.json`, the training configuration from the trainer's run record,
the data section from the corpus manifest, the results from the evaluation
report with its config hash, and the safety section from the probe report. A
field with no source renders as an explicit gap rather than as prose, because
a card that reads well and says nothing is worse than one with holes in it.

This script is self-contained on purpose: it needs nothing from the release
package, so `make cards` works from the first training run onward. When
`llmbook.release.model_card` is present it delegates, so the released card and
this one never drift.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common

# Rendered when a source file is missing. Named gaps beat plausible prose:
# a reader can tell the difference between "not measured" and "measured well".
MISSING = "_not recorded — no source file in the run directory_"

SECTIONS = (
    "Model details",
    "Intended use",
    "Training data",
    "Training configuration",
    "Evaluation",
    "Safety",
    "Limitations",
    "Environmental and compute cost",
    "Licence and citation",
)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def _first(run: Path, *names: str) -> dict[str, Any] | None:
    """First readable JSON among several candidate names in a run directory."""
    for name in names:
        data = _read_json(run / name)
        if data is not None:
            return data
    return None


def _table(rows: list[tuple[str, Any]]) -> str:
    lines = ["| field | value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in rows]
    return "\n".join(lines)


def render_card(run: Path, name: str | None, system: bool = False) -> str:
    """Build the Markdown card from whatever the run directory contains."""
    model_config = _first(run, "model_config.json", "config.json")
    record = _first(run, "run_record.json", "provenance.json")
    manifest = _first(run, "manifest.json", "corpus_manifest.json")
    evaluation = _first(run, "eval_report.json", "results.json")
    safety = _first(run, "safety_report.json")
    quant = _first(run, "quant_report.json")

    title = name or run.name
    kind = "System card" if system else "Model card"
    out = [f"# {kind}: {title}", ""]

    out += ["## Model details", ""]
    if model_config:
        out.append(
            _table(
                [
                    ("architecture", "decoder-only transformer"),
                    ("layers", model_config.get("n_layer", "?")),
                    ("width", model_config.get("n_embd", "?")),
                    (
                        "heads",
                        f"{model_config.get('n_head', '?')} query / "
                        f"{model_config.get('n_kv_head') or model_config.get('n_head', '?')} kv",
                    ),
                    ("attention", model_config.get("attn_impl", "?")),
                    ("feed-forward", model_config.get("mlp_impl", "?")),
                    ("positions", "NoPE" if model_config.get("nope") else "RoPE"),
                    ("context length", model_config.get("block_size", "?")),
                    ("vocabulary", model_config.get("vocab_size", "?")),
                    ("tied embeddings", model_config.get("tie_embeddings", "?")),
                    ("mixture of experts", model_config.get("moe", False)),
                ]
            )
        )
    else:
        out.append(MISSING)
    out.append("")

    out += [
        "## Intended use",
        "",
        "This model was trained as the worked example of a book. It is "
        "intended for reading the code beside it and for reproducing the "
        "measurements in the report; it is not intended for production use, "
        "and it has not been evaluated for any deployed application.",
        "",
    ]

    out += ["## Training data", ""]
    if manifest:
        sources = manifest.get("sources") or manifest.get("records") or []
        out.append(
            _table(
                [
                    ("corpus", manifest.get("source", "?")),
                    ("documents", manifest.get("n_documents", len(sources) or "?")),
                    ("tokens", manifest.get("n_tokens", "?")),
                    ("distinct sources", len(sources) if sources else "?"),
                    ("licences", ", ".join(sorted(manifest.get("licenses", []))) or "?"),
                ]
            )
        )
        unresolved = [
            s for s in sources if isinstance(s, dict) and not s.get("license")
        ]
        if unresolved:
            out += [
                "",
                f"**{len(unresolved)} source(s) have no recorded licence.** The "
                "release gate in Chapter 51 refuses a package in this state.",
            ]
    else:
        out.append(MISSING)
    out.append("")

    out += ["## Training configuration", ""]
    if record:
        train = record.get("train", record)
        out.append(
            _table(
                [
                    ("steps", train.get("max_steps", "?")),
                    ("batch (sequences)", train.get("batch_size", "?")),
                    ("gradient accumulation", train.get("grad_accum_steps", "?")),
                    ("sequence length", train.get("seq_len", "?")),
                    ("precision", train.get("precision", "?")),
                    ("optimizer", (train.get("optimizer") or {}).get("kind", "?")),
                    ("peak learning rate", (train.get("schedule") or {}).get("lr", "?")),
                    ("schedule", (train.get("schedule") or {}).get("kind", "?")),
                    ("seed", train.get("seed", "?")),
                    ("commit", (record.get("git") or {}).get("commit", "?")),
                ]
            )
        )
    else:
        out.append(MISSING)
    out.append("")

    out += ["## Evaluation", ""]
    if evaluation:
        config_hash = evaluation.get("config_hash")
        if not config_hash:
            out += [
                "**No evaluation-config hash.** Numbers produced without one "
                "cannot be compared against anything, including a later run of "
                "the same model.",
                "",
            ]
        else:
            out += [f"Evaluation config hash: `{config_hash}`", ""]
        rows = evaluation.get("results") or evaluation.get("rows") or []
        if rows:
            out += ["| task | metric | value | 95% interval |", "|---|---|---|---|"]
            for row in rows:
                interval = row.get("ci") or row.get("interval") or "—"
                if isinstance(interval, (list, tuple)) and len(interval) == 2:
                    interval = f"[{interval[0]:.3f}, {interval[1]:.3f}]"
                out.append(
                    f"| {row.get('task', '?')} | {row.get('metric', '?')} "
                    f"| {row.get('value', '?')} | {interval} |"
                )
    else:
        out.append(MISSING)
    out.append("")

    out += ["## Safety", ""]
    out.append(
        _table(
            [
                ("policy hash", safety.get("policy_hash", "?")),
                ("probe families", safety.get("n_families", "?")),
                ("refusal rate", safety.get("refusal_rate", "?")),
                ("over-refusal rate", safety.get("over_refusal_rate", "?")),
            ]
        )
        if safety
        else MISSING
    )
    out.append("")

    out += [
        "## Limitations",
        "",
        "- The model is small and trained on a small corpus; it will state "
        "false things fluently.",
        "- Every benchmark number above is a measurement of this checkpoint "
        "under one configuration, not a capability claim.",
        "- No adversarial evaluation beyond the probe families listed above "
        "has been performed.",
        "",
    ]

    out += ["## Environmental and compute cost", ""]
    if record and record.get("compute"):
        compute = record["compute"]
        out.append(
            _table(
                [
                    ("device", compute.get("device", "?")),
                    ("device-hours", compute.get("device_hours", "?")),
                    ("achieved MFU", compute.get("mfu", "?")),
                    ("total FLOPs", compute.get("flops", "?")),
                ]
            )
        )
    else:
        out.append(MISSING)
    out.append("")

    if quant:
        out += [
            "## Released variants",
            "",
            _table(
                [
                    ("method", quant.get("method", "?")),
                    ("bits", quant.get("bits", "?")),
                    ("group size", quant.get("group_size", "?")),
                    ("calibration corpus", quant.get("calibration", "?")),
                ]
            ),
            "",
        ]

    out += [
        "## Licence and citation",
        "",
        "Code: MIT. Weights: see `LICENSE` in the release directory. The "
        "licence named here must match that file; the release gate checks it "
        "first.",
        "",
        "---",
        "",
        "Rendered by `scripts/make_model_card.py` from the run record. Do not "
        "edit by hand: regenerate it, or fix the source file it read.",
    ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="make_model_card.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="CPU only. It reads JSON and writes Markdown.",
    )
    parser.add_argument(
        "--run",
        type=str,
        default=None,
        help="run or release directory holding the record files",
    )
    parser.add_argument("--name", type=str, default=None, help="model name for the title")
    parser.add_argument("--out", type=str, default=None, help="write the card here")
    parser.add_argument(
        "--system-card",
        dest="system_card",
        action="store_true",
        help="render the system card, which describes the served configuration",
    )
    parser.add_argument(
        "--template",
        action="store_true",
        help="print an empty card with every required section and exit",
    )
    args = parser.parse_args(argv)

    if args.template:
        print("\n\n".join(f"## {s}\n\n{MISSING}" for s in SECTIONS))
        return 0

    if not args.run:
        raise SystemExit("--run is required unless --template is given")
    run = Path(args.run)
    if not run.exists():
        raise SystemExit(f"no such run directory: {run}")

    # Prefer the packaged renderer when it exists, so the card shipped inside a
    # release and the card written here can never disagree.
    packaged = _common.optional("llmbook.release.model_card")
    if packaged is not None and hasattr(packaged, "render"):
        text = packaged.render(run, name=args.name, system=args.system_card)
    else:
        text = render_card(run, args.name, system=args.system_card)

    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")
        print(f"card written to {path}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
