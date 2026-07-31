"""GGUF conversion: a wrapper around llama.cpp's tools, discovered at run time.

Chapter 51 (Distributing a Model at Scale).

safetensors solves the datacenter case and does not solve the laptop case,
because safetensors is deliberately tensor-only: it carries weights and
nothing else. GGUF takes the other approach. It encodes both the tensors *and*
a standardized metadata set in a single file — architecture and its
hyperparameters, the full tokenizer including merges and special tokens, the
chat template, quantization details — so it is self-describing, needs no
accompanying directory, and needs no Python runtime to interpret. That is why
the local ecosystem converged on it and why community redistribution happens
in GGUF rather than in safetensors.

Two things about the metadata are worth knowing before you convert rather than
after:

* **The metadata is keyed by architecture.** The converter needs to recognize
  your architecture to write the right hyperparameter keys. An unrecognized
  architecture either fails or, worse, converts with defaults that load and
  generate nonsense. ``preflight`` checks the architecture against the
  converter's known list and refuses rather than guessing.
* **The tokenizer is embedded rather than referenced.** Every tokenizer bug
  you shipped is now baked into every GGUF variant in circulation, and fixing
  it requires every one of them to be rebuilt by whoever built it. Chapter 7's
  point that the tokenizer is part of the model contract has a distribution
  consequence here: in GGUF, that contract is literally welded to the weights.

**Nothing in this module vendors llama.cpp.** It shells out to
``convert_hf_to_gguf.py`` and ``llama-quantize``, discovered through
``LLAMA_CPP_DIR`` or ``PATH``, and degrades to a clear
``ConverterUnavailable`` when they are absent so the CPU test suite skips
rather than fails. ``plan`` builds the command lines without running them,
which is what makes the matrix testable offline.

Sources:
    Hugging Face, "GGUF" — huggingface.co/docs/hub/gguf. Format description,
    metadata set, viewer, and the consuming tools.
    ``ggml-org/llama.cpp`` — github.com/ggml-org/llama.cpp. Reference
    implementation of the GGUF quantization families.
    ``ggml-org/gguf-my-repo`` — huggingface.co/spaces/ggml-org/gguf-my-repo.
    The public conversion path that will produce variants of your release
    whether or not you do.
    Ollama, "Modelfile reference" — github.com/ollama/ollama.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

# The families the local ecosystem had standardized on as of mid-2026, with
# their nominal bits per weight. The values are the format's own nominal
# figures, not measurements: what a converter actually did with your experts,
# and which tensors it kept at higher precision, are empirical facts about the
# conversion. Measure the file, do not compute it.
QUANT_FAMILIES: dict[str, float] = {
    "F16": 16.0,
    "Q8_0": 8.5,
    "Q6_K": 6.6,
    "Q5_K_M": 5.7,
    "Q4_K_M": 4.8,
    "Q3_K_M": 3.9,
    "IQ2_XXS": 2.4,
}

DEFAULT_TARGETS = ("F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ2_XXS")


class ConverterUnavailable(RuntimeError):
    """llama.cpp's conversion tooling was not found on this machine."""


@dataclass(frozen=True)
class GGUFTarget:
    """One requested variant."""

    quant: str
    outfile: str

    def __post_init__(self) -> None:
        if self.quant not in QUANT_FAMILIES:
            raise ValueError(
                f"unknown quantization {self.quant!r}; known families are "
                f"{sorted(QUANT_FAMILIES)}. Check llama.cpp's current list "
                "rather than trusting this one: the families move."
            )

    @property
    def bits_per_weight(self) -> float:
        return QUANT_FAMILIES[self.quant]


@dataclass
class ConverterPaths:
    """Where the tools are. Everything is discovered, nothing is vendored."""

    convert_script: Path | None = None
    quantize_bin: Path | None = None
    python: str = field(default_factory=lambda: sys.executable)

    @property
    def available(self) -> bool:
        return self.convert_script is not None and self.quantize_bin is not None

    def require(self) -> None:
        if self.available:
            return
        raise ConverterUnavailable(
            "llama.cpp's conversion tooling was not found. Set LLAMA_CPP_DIR "
            "to a checkout containing convert_hf_to_gguf.py, and put "
            "llama-quantize on PATH or in that checkout's build directory. "
            "Everything else in llmbook.release works without it."
        )


def discover(root: str | Path | None = None) -> ConverterPaths:
    """Find the converter and the quantizer, or report that they are absent.

    Search order: the explicit argument, then ``LLAMA_CPP_DIR``, then ``PATH``.
    No download, no install, no network.
    """
    candidates: list[Path] = []
    if root is not None:
        candidates.append(Path(root))
    env = os.environ.get("LLAMA_CPP_DIR")
    if env:
        candidates.append(Path(env))

    convert: Path | None = None
    quantize: Path | None = None
    for base in candidates:
        for name in ("convert_hf_to_gguf.py", "convert-hf-to-gguf.py"):
            hit = base / name
            if convert is None and hit.exists():
                convert = hit
        for rel in ("llama-quantize", "build/bin/llama-quantize", "quantize"):
            hit = base / rel
            if quantize is None and hit.exists():
                quantize = hit
    if quantize is None:
        found = shutil.which("llama-quantize")
        quantize = Path(found) if found else None
    return ConverterPaths(convert_script=convert, quantize_bin=quantize)


def plan(
    src: str | Path,
    out_dir: str | Path,
    targets: Sequence[str] = DEFAULT_TARGETS,
    *,
    paths: ConverterPaths | None = None,
    model_name: str = "model",
) -> list[tuple[GGUFTarget, list[str]]]:
    """Build the command lines without running them.

    Separating the plan from the execution is what makes the matrix testable
    with no toolchain installed, and it is also how you find out that a
    conversion is about to write twelve files before it writes them.

    Every variant is produced from the F16 intermediate rather than from the
    source repository, because converting once and quantizing many times is
    both faster and the only way the variants are comparable: two variants
    converted independently can differ in which tensors were kept at higher
    precision, and then the accuracy column is measuring the converter.
    """
    p = paths or discover()
    src_path, out_path = Path(src), Path(out_dir)
    f16 = out_path / f"{model_name}-F16.gguf"
    convert_exe = str(p.convert_script) if p.convert_script else "convert_hf_to_gguf.py"
    quant_exe = str(p.quantize_bin) if p.quantize_bin else "llama-quantize"

    out: list[tuple[GGUFTarget, list[str]]] = []
    for quant in targets:
        target = GGUFTarget(quant=quant, outfile=f"{model_name}-{quant}.gguf")
        if quant == "F16":
            cmd = [
                p.python,
                convert_exe,
                str(src_path),
                "--outfile",
                str(f16),
                "--outtype",
                "f16",
            ]
        else:
            cmd = [quant_exe, str(f16), str(out_path / target.outfile), quant]
        out.append((target, cmd))
    return out


def convert_to_gguf(
    src: str | Path,
    out_dir: str | Path,
    targets: Sequence[str] = DEFAULT_TARGETS,
    *,
    paths: ConverterPaths | None = None,
    model_name: str = "model",
    dry_run: bool = False,
) -> list[Path]:
    """Convert and quantize. Returns the files written, in target order.

    Args:
        src: A directory holding the safetensors export, config, and tokenizer.
        out_dir: Where the ``.gguf`` files go.
        targets: Quantization families, ``"F16"`` first if you want the
            intermediate that the rest are built from.
        paths: Override discovery, for a pinned toolchain.
        model_name: File-name stem.
        dry_run: Print the commands and write nothing. Useful for checking a
            conversion plan into a release script's log.

    Raises:
        ConverterUnavailable: when the tooling is absent and ``dry_run`` is
            False.
    """
    p = paths or discover()
    if not dry_run:
        p.require()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for target, cmd in plan(
        src, out_dir, targets, paths=p, model_name=model_name
    ):
        if dry_run:
            print(" ".join(cmd))
            written.append(Path(out_dir) / target.outfile)
            continue
        subprocess.run(cmd, check=True)
        written.append(Path(out_dir) / target.outfile)
    return written


def preflight(config_path: str | Path, known: Sequence[str] | None = None) -> list[str]:
    """Check a config against the architectures the converter recognizes.

    Returns a list of findings rather than raising, because "your architecture
    is not upstream yet" is a release-planning fact and not an error: Chapter
    51's advice is to ship remote code to launch and upstream to land, and to
    say clearly in the card which one is currently true.
    """
    import json

    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    arch = config.get("model_type") or config.get("architectures", [None])[0]
    findings: list[str] = []
    if not arch:
        findings.append(
            "config declares no model_type or architectures; the GGUF "
            "converter keys its metadata on architecture and will either fail "
            "or write defaults that load and generate nonsense"
        )
        return findings
    if known is not None and arch not in known:
        findings.append(
            f"architecture {arch!r} is not in the converter's known list; "
            "convert on a branch that supports it, or expect community "
            "variants built around whatever workaround people find"
        )
    if not config.get("tokenizer_class") and not config.get("bos_token_id"):
        findings.append(
            "no tokenizer signal in the config; GGUF embeds the tokenizer "
            "rather than referencing it, so a wrong one is welded into every "
            "variant in circulation"
        )
    return findings


def write_modelfile(
    path: str | Path,
    gguf_name: str,
    *,
    template: str = "",
    parameters: dict[str, object] | None = None,
) -> Path:
    """Write an Ollama ``Modelfile`` beside a GGUF variant.

    Short, and it is what turns a GGUF file into a one-command install for the
    local-inference audience. Given that the community will produce variants
    anyway, providing this is how you make sure at least one canonical variant
    is configured correctly.
    """
    lines = [f"FROM ./{gguf_name}"]
    if template:
        lines.append(f'TEMPLATE """{template}"""')
    for key, value in sorted((parameters or {}).items()):
        lines.append(f"PARAMETER {key} {value}")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
