"""The four training stages, as configs rather than as branching code.

Chapter 46 (Multimodal Language Models).

Three parameter groups exist: the encoder, the projector, and the language
model. Two of them arrive pretrained and one arrives random. Everything about
the training schedule follows from that asymmetry.

A randomly initialized projector produces garbage vectors. Those vectors enter
the residual stream of a language model that has spent a great deal of compute
learning what its residual stream means. If the language model is trainable at
that moment, the first few hundred steps of gradient descent will damage it,
adapting a good model to bad inputs. The damage is real, it is measurable on
text-only benchmarks, and it is largely unrecoverable within the fine-tuning
budget you have.

**So the stages exist to protect the pretrained modules from the random one.**

* **Stage 0: obtain the encoder.** Download a contrastively pretrained one.
  For every reader of this book, download it.
* **Stage 1: alignment.** Freeze the encoder. Freeze the language model. Train
  the projector alone on image-caption pairs. This is the stage people skip,
  and skipping it is the most common cause of a multimodal fine-tune that
  degrades text performance.
* **Stage 2: joint pretraining.** Unfreeze the language model. Optionally
  unfreeze the encoder's last few layers, at a substantially lower learning
  rate. Train on a large mixture of interleaved image-text data — and the
  mixture must contain text-only data, typically a substantial fraction,
  because a model trained exclusively on image-conditioned text forgets how to
  be a language model.
* **Stage 3: instruction tuning.** Chat template, image placeholder inside the
  user turn, assistant-only loss masking.

Represented as configs rather than as branching code because the schedule is
the thing you sweep, and a schedule expressed as `if stage == 2:` is a
schedule you cannot log, diff, or reproduce.

The encoder learning-rate ratio of about one tenth is **a common starting
point rather than a law**: the encoder is further from the loss, it is more
sensitive to disruption, and a broken encoder is harder to detect than a
broken language model because its outputs are not human-readable.

Sources:
    Kimi Team, "Kimi K3" — arXiv:2607.24653. MoonViT-V2 and the
    gradient-norm-stability argument [EXPERIMENTAL].
    Hu et al., "LoRA" — ICLR 2022, arXiv:2106.09685. The standard mechanism
    for stages 2 and 3 when full fine-tuning does not fit.
    Hugging Face, "The Smol Training Playbook" (SmolLM3) — secondary; the
    ablation-budget discipline these stage decisions assume.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from torch import nn

MIN_TEXT_FRACTION = 0.2


@dataclass(frozen=True)
class StageConfig:
    """One training stage: what is frozen, what is trainable, at what rate.

    ``text_fraction`` is a stage property rather than a data-pipeline detail
    because it is the knob that decides whether a multimodal fine-tune costs
    you your text capabilities, and a knob that lives in the data loader is a
    knob nobody reviews.
    """

    name: str
    train_encoder: bool
    train_projector: bool
    train_language_model: bool
    lr: float
    encoder_lr_ratio: float = 0.1
    text_fraction: float = 0.0
    encoder_last_n: int | None = None  # None means all layers, when trainable
    chat_template: bool = False
    assistant_only_loss: bool = False
    note: str = ""

    @property
    def encoder_lr(self) -> float:
        return self.lr * self.encoder_lr_ratio

    def warnings(self) -> list[str]:
        """Everything this configuration is about to do wrong."""
        out: list[str] = []
        if self.train_language_model and not self.train_projector:
            out.append(
                f"{self.name}: the language model is trainable and the "
                "projector is frozen. If the projector was never aligned, "
                "you are adapting a good model to bad inputs."
            )
        if (
            self.train_language_model
            and self.text_fraction < MIN_TEXT_FRACTION
        ):
            out.append(
                f"{self.name}: text_fraction is {self.text_fraction:.0%}. A "
                "model trained almost entirely on image-conditioned text "
                "forgets how to be a language model, and Chapter 27's "
                "catastrophic-forgetting measurement is the instrument that "
                "tells you when."
            )
        if self.train_encoder and self.encoder_lr_ratio >= 1.0:
            out.append(
                f"{self.name}: the encoder learning rate is not below the "
                "language model's. It is further from the loss, more "
                "sensitive to disruption, and a broken encoder is harder to "
                "detect because its outputs are not human-readable."
            )
        return out


STAGE_0 = StageConfig(
    name="stage0-obtain-encoder",
    train_encoder=False,
    train_projector=False,
    train_language_model=False,
    lr=0.0,
    note=(
        "Download a contrastively pretrained encoder. Training one from "
        "scratch is a project, not a configuration change, and the "
        "MoonViT-V2 result is a single-source frontier claim rather than a "
        "recipe available to a reader with one node."
    ),
)

STAGE_1 = StageConfig(
    name="stage1-alignment",
    train_encoder=False,
    train_projector=True,
    train_language_model=False,
    lr=1e-3,
    text_fraction=0.0,
    note=(
        "Projector only, on image-caption pairs, plain next-token objective "
        "on the caption. Cheap, since only a two-layer MLP has gradients, and "
        "fast, since the objective is easy. Skipping it is the most common "
        "cause of a multimodal fine-tune that degrades text performance."
    ),
)

STAGE_2 = StageConfig(
    name="stage2-joint",
    train_encoder=True,
    train_projector=True,
    train_language_model=True,
    lr=2e-5,
    encoder_lr_ratio=0.1,
    text_fraction=0.4,
    encoder_last_n=4,
    note=(
        "Unfreeze the language model at a substantially lower rate, since you "
        "are fine-tuning a converged model rather than training a fresh one. "
        "Optionally unfreeze the encoder's last few layers. The mixture must "
        "contain text-only data and the task shapes you care about: a model "
        "trained only on captions answers only caption-shaped questions."
    ),
)

STAGE_3 = StageConfig(
    name="stage3-instruction",
    train_encoder=False,
    train_projector=True,
    train_language_model=True,
    lr=1e-5,
    text_fraction=0.3,
    chat_template=True,
    assistant_only_loss=True,
    note=(
        "Chat template with an image placeholder inside the user turn, and "
        "assistant-only loss masking. The placeholder token and the number of "
        "image tokens it expands to are now part of the model contract."
    ),
)

SCHEDULE: tuple[StageConfig, ...] = (STAGE_0, STAGE_1, STAGE_2, STAGE_3)


@dataclass
class FreezeReport:
    """What ``apply_stage`` actually did, counted."""

    stage: str
    trainable_params: int
    frozen_params: int
    groups: Mapping[str, bool] = field(default_factory=dict)

    @property
    def trainable_fraction(self) -> float:
        total = self.trainable_params + self.frozen_params
        return self.trainable_params / total if total else 0.0

    def render(self) -> str:
        groups = ", ".join(
            f"{k}={'train' if v else 'frozen'}" for k, v in sorted(self.groups.items())
        )
        return (
            f"{self.stage}: {self.trainable_params:,} trainable / "
            f"{self.trainable_params + self.frozen_params:,} total "
            f"({self.trainable_fraction:.1%})  [{groups}]"
        )


def apply_stage(
    stage: StageConfig,
    *,
    encoder: nn.Module,
    projector: nn.Module,
    language_model: nn.Module,
) -> FreezeReport:
    """Set ``requires_grad`` across the three groups. Returns what it did.

    Returning a report rather than nothing is deliberate: "I froze the
    language model" is a claim, and the parameter count is the evidence. A
    stage that was supposed to freeze 99% of the model and froze 40% of it is
    a bug you want to see in a log line rather than in a text benchmark three
    days later.
    """
    _set_grad(encoder.parameters(), stage.train_encoder)
    if stage.train_encoder and stage.encoder_last_n is not None:
        _freeze_all_but_last(encoder, stage.encoder_last_n)
    _set_grad(projector.parameters(), stage.train_projector)
    _set_grad(language_model.parameters(), stage.train_language_model)

    trainable = frozen = 0
    for module in (encoder, projector, language_model):
        for param in module.parameters():
            if param.requires_grad:
                trainable += param.numel()
            else:
                frozen += param.numel()
    return FreezeReport(
        stage=stage.name,
        trainable_params=trainable,
        frozen_params=frozen,
        groups={
            "encoder": stage.train_encoder,
            "projector": stage.train_projector,
            "language_model": stage.train_language_model,
        },
    )


def _set_grad(params: Iterable[nn.Parameter], flag: bool) -> None:
    for param in params:
        param.requires_grad_(flag)


def _freeze_all_but_last(encoder: nn.Module, last_n: int) -> None:
    """Keep only the final ``last_n`` transformer layers trainable.

    Walks the named children looking for anything that behaves like a layer
    list. Fragile by nature, which is why it reports through
    ``FreezeReport.trainable_fraction`` rather than trusting itself.
    """
    layer_lists = [
        module
        for module in encoder.modules()
        if isinstance(module, (nn.ModuleList, nn.Sequential)) and len(module) > 1
    ]
    if not layer_lists:
        return
    layers = max(layer_lists, key=len)
    for i, layer in enumerate(layers):
        _set_grad(layer.parameters(), i >= len(layers) - last_n)


def param_groups(
    stage: StageConfig,
    *,
    encoder: nn.Module,
    projector: nn.Module,
    language_model: nn.Module,
) -> list[dict[str, object]]:
    """Optimizer parameter groups with the per-group learning rates.

    The encoder gets ``lr * encoder_lr_ratio``. One optimizer, three rates,
    which is what makes the ratio a number you can sweep rather than a
    property of which script you ran.
    """
    groups: list[dict[str, object]] = []
    if stage.train_encoder:
        params = [p for p in encoder.parameters() if p.requires_grad]
        if params:
            groups.append({"params": params, "lr": stage.encoder_lr, "name": "encoder"})
    if stage.train_projector:
        groups.append(
            {"params": list(projector.parameters()), "lr": stage.lr, "name": "projector"}
        )
    if stage.train_language_model:
        groups.append(
            {
                "params": list(language_model.parameters()),
                "lr": stage.lr,
                "name": "language_model",
            }
        )
    return groups


def mixture_check(
    n_image_examples: int, n_text_examples: int, stage: StageConfig
) -> list[str]:
    """Does the actual mixture match what the stage config claims?

    The config says ``text_fraction: 0.4``. The loader delivers whatever the
    dataset weights produce. Those two disagreeing is the cause of "text-only
    benchmarks dropped after stage 2" often enough to be worth a check that
    reads the batch counts rather than the config.
    """
    total = n_image_examples + n_text_examples
    if total == 0:
        return ["mixture is empty"]
    actual = n_text_examples / total
    out: list[str] = []
    if abs(actual - stage.text_fraction) > 0.05:
        out.append(
            f"{stage.name}: configured text_fraction is "
            f"{stage.text_fraction:.0%}, the loader delivered {actual:.0%}"
        )
    out.extend(stage.warnings())
    return out


def schedule_report(schedule: Sequence[StageConfig] = SCHEDULE) -> str:
    """The whole schedule as a table, with every warning it carries."""
    head = f"{'stage':<24} {'enc':>4} {'proj':>5} {'lm':>4} {'lr':>9} {'text%':>6}"
    lines = [head, "-" * len(head)]
    for stage in schedule:
        lines.append(
            f"{stage.name:<24} "
            f"{'Y' if stage.train_encoder else 'n':>4} "
            f"{'Y' if stage.train_projector else 'n':>5} "
            f"{'Y' if stage.train_language_model else 'n':>4} "
            f"{stage.lr:>9.1e} {stage.text_fraction:>6.0%}"
        )
    warnings = [w for stage in schedule for w in stage.warnings()]
    if warnings:
        lines.append("")
        lines.extend(f"warning: {w}" for w in warnings)
    return "\n".join(lines)


def get_stage(name: str) -> StageConfig:
    """Look a stage up by name, so a config file can select one."""
    table = {s.name: s for s in SCHEDULE}
    short = {s.name.split("-")[0]: s for s in SCHEDULE}
    if name in table:
        return table[name]
    if name in short:
        return short[name]
    raise ValueError(f"unknown stage {name!r}; have {sorted(table)}")
