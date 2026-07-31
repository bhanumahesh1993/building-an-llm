#!/usr/bin/env python3
"""Turn a model config and a token budget into hours and dollars.

Chapter 16 (Scaling Laws and Compute Planning), extended by Chapter 22
(Infrastructure, Cost, and Failure Handling) with the itemized run budget.

    python scripts/plan_compute.py --model small --tokens 30e9
    python scripts/plan_compute.py --model configs/model/medium.yaml \\
        --tokens 140e9 --full-budget
    python scripts/plan_compute.py --model small --tokens 30e9 --mfu 0.31

The arithmetic is the whole chapter: C = 6ND, wall clock = C / (MFU x peak x
devices), cost = wall clock x hourly rate. Nothing here is measured, and that
is the point -- a plan is a prediction you make before spending, and the gap
between it and the wall clock you observe is your MFU.

Every price below is a list rate observed in mid-2026 and will be wrong by the
time you read it. They are inputs, not facts; override them with --price.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common


@dataclass(frozen=True)
class Accelerator:
    """A device, its dense BF16 peak, and what an hour of it costs."""

    name: str
    track: str
    peak_bf16_tflops: float
    memory_gib: float
    usd_per_hour: float
    typical_mfu: float


# Dense BF16 peak without sparsity, from each vendor's published datasheet.
# The MFU column is the achievable fraction for a well-tuned dense transformer
# at the sizes this book trains, not a ceiling.
CATALOGUE: tuple[Accelerator, ...] = (
    Accelerator("RTX 4090", "local", 165.0, 24.0, 0.45, 0.30),
    Accelerator("Apple M3 Max", "local", 28.0, 96.0, 0.00, 0.15),
    Accelerator("A100 80GB", "cloud", 312.0, 80.0, 1.80, 0.45),
    Accelerator("H100 SXM", "cloud", 989.0, 80.0, 3.20, 0.42),
    Accelerator("H200 SXM", "research", 989.0, 141.0, 4.10, 0.42),
    Accelerator("B200", "research", 2250.0, 192.0, 6.50, 0.38),
)


@dataclass
class Plan:
    """One row of the planning table."""

    accelerator: str
    track: str
    n_devices: int
    mfu: float
    exaflops: float
    device_hours: float
    wall_clock_hours: float
    usd: float


@dataclass
class CostLineItems:
    """Storage, egress, restarts, and steady-state overhead, in dollars.

    Training compute is never the whole bill. The three lines below it are the
    ones that surprise people: a run that checkpoints every 30 minutes for two
    weeks writes more bytes than the corpus it reads, and a spot fleet that
    preempts twice a day pays for the lost steps twice.

    This is the dollar-denominated half of Chapter 22's "The dollars" section.
    ``RunBudget`` below is the other half: the GPU-hours itemization behind
    Figure 22-3, which adds the line item everybody omits -- ablations.
    """

    train_usd: float = 0.0
    restart_usd: float = 0.0
    storage_usd: float = 0.0
    egress_usd: float = 0.0
    eval_usd: float = 0.0
    idle_usd: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def total_usd(self) -> float:
        return (
            self.train_usd
            + self.restart_usd
            + self.storage_usd
            + self.egress_usd
            + self.eval_usd
            + self.idle_usd
        )


@dataclass(frozen=True)
class RunBudget:
    """GPU-hours for a full project, not just the final run.

    Chapter 22, "Hands-on: the run budget". The Hugging Face Smol Training
    Playbook reports SmolLM3's ablations at 161,280 GPU-hours, more than half
    the final run's cost -- this is the line item everybody's budget omits
    and every retrospective mentions. ``ablation_multiplier=0.50`` is the
    chapter's defensible starting assumption, not a measurement.

    ``checkpoint_mtbf_s`` and ``checkpoint_cost_s`` feed the same Young-style
    optimum as the spot-pricing formula earlier in the chapter: writes and
    lost work should cost the same at the optimal interval, which is what
    ``failure_overhead`` computes.
    """

    final_run_hours: float  # from plan_compute.plan()
    ablation_multiplier: float = 0.50
    checkpoint_mtbf_s: float = 21_600.0
    checkpoint_cost_s: float = 90.0
    restart_s: float = 600.0
    data_prep_hours: float = 0.0
    eval_hours: float = 0.0
    setup_waste_hours: float = 0.0

    def optimal_interval_s(self) -> float:
        """Young-style optimum: writes and lost work cost the same."""
        return math.sqrt(2 * self.checkpoint_cost_s * self.checkpoint_mtbf_s)

    def failure_overhead(self) -> float:
        """Fraction of running time spent writing checkpoints or redoing
        work lost to a failure, at the optimal interval.

        At the optimum the write-cost term and the lost-work term
        (``i / 2``, the expected progress erased by a failure) are equal by
        construction -- that equality *is* the defining property of the
        optimum, not a coincidence to be verified after the fact. Restart
        latency is additional lost work on top of both and does not share
        that equality, which is why the chapter's own worked example
        reports it as the smaller, second-order contribution it is.
        """
        i = self.optimal_interval_s()
        write_term = self.checkpoint_cost_s / i
        lost_work_term = (i / 2 + self.restart_s) / self.checkpoint_mtbf_s
        return write_term + lost_work_term

    def total_hours(self) -> float:
        running = self.final_run_hours * (1 + self.ablation_multiplier)
        return (
            running * (1 + self.failure_overhead())
            + self.data_prep_hours
            + self.eval_hours
            + self.setup_waste_hours
        )


def flops_for_run(n_params_active: int, n_tokens: float) -> float:
    """The 6ND estimate: two FLOPs per multiply-accumulate, three passes."""
    return 6.0 * n_params_active * n_tokens


def plan(
    n_params_active: int,
    n_tokens: float,
    accelerator: Accelerator,
    n_devices: int = 1,
    mfu: float | None = None,
    scaling_efficiency: float = 0.9,
) -> Plan:
    """Predicted cost of one run on one accelerator type.

    `scaling_efficiency` is the fraction of linear speedup retained per
    doubling of device count. At 0.9, 64 devices deliver about 53 devices'
    worth of throughput, which is roughly what a well-configured single-node
    NVLink domain achieves and optimistic across a slow fabric.
    """
    total_flops = flops_for_run(n_params_active, n_tokens)
    achieved_mfu = accelerator.typical_mfu if mfu is None else mfu
    per_device = accelerator.peak_bf16_tflops * 1e12 * achieved_mfu

    doublings = max(0.0, (n_devices - 1).bit_length() - 1) if n_devices > 1 else 0.0
    efficiency = scaling_efficiency**doublings
    aggregate = per_device * n_devices * efficiency

    seconds = total_flops / aggregate if aggregate > 0 else float("inf")
    hours = seconds / 3600.0
    return Plan(
        accelerator=accelerator.name,
        track=accelerator.track,
        n_devices=n_devices,
        mfu=achieved_mfu,
        exaflops=total_flops / 1e18,
        device_hours=hours * n_devices,
        wall_clock_hours=hours,
        usd=hours * n_devices * accelerator.usd_per_hour,
    )


def measured_mfu(
    n_params_active: int,
    tokens_per_step: int,
    seconds_per_step: float,
    peak_tflops: float,
    n_devices: int = 1,
) -> float:
    """MFU from a wall clock you actually observed.

    This is the other half of the chapter. Run the planner, then run the
    trainer, then call this on the numbers the trainer printed; the ratio of
    the two is the only honest efficiency figure you will get.
    """
    achieved = 6.0 * n_params_active * tokens_per_step / seconds_per_step
    return achieved / (peak_tflops * 1e12 * n_devices)


def build_budget(
    base: Plan,
    *,
    checkpoint_gib: float,
    checkpoint_every_hours: float,
    retained: int,
    interruptions_per_day: float,
    restart_minutes: float,
    storage_usd_per_gib_month: float = 0.023,
    egress_gib: float = 0.0,
    egress_usd_per_gib: float = 0.09,
) -> CostLineItems:
    """The dollar-denominated itemization on top of a Chapter 16 plan."""
    budget = CostLineItems(train_usd=base.usd)
    days = base.wall_clock_hours / 24.0

    lost_hours = (
        interruptions_per_day * days * (restart_minutes / 60.0 + checkpoint_every_hours / 2)
    )
    budget.restart_usd = lost_hours * base.n_devices * (
        base.usd / max(base.device_hours, 1e-9)
    )
    budget.notes.append(
        f"restarts assume {interruptions_per_day:.2f}/day, each losing "
        f"{restart_minutes:.0f} min of startup plus half a checkpoint interval"
    )

    n_checkpoints = max(1.0, base.wall_clock_hours / max(checkpoint_every_hours, 1e-9))
    resident_gib = checkpoint_gib * min(retained, n_checkpoints)
    budget.storage_usd = resident_gib * storage_usd_per_gib_month * (days / 30.0)
    budget.egress_usd = egress_gib * egress_usd_per_gib

    # Evaluation during training is small but not zero, and it is the line
    # people forget: a full harness pass every 1000 steps on a 100k-step run
    # is a hundred passes.
    budget.eval_usd = 0.03 * base.usd
    budget.idle_usd = 0.05 * base.usd
    budget.notes.append("eval at 3% and idle/provisioning at 5% of training cost")
    return budget


def resolve_model(spec: str) -> tuple[str, int, int]:
    """Return (label, active params, total params) for a preset or YAML path."""
    config = _common.require("llmbook.model.config")
    if spec in ("tiny", "small", "medium", "moe"):
        cfg = config.get_preset(spec)
        label = spec
    else:
        cfg = config.GPTConfig.from_yaml(spec)
        label = Path(spec).stem
    breakdown = cfg.param_breakdown()
    return label, breakdown["active"], breakdown["total"]


def _parse_tokens(text: str) -> float:
    """Accept 30e9, 30B, 140_000_000_000."""
    cleaned = text.strip().replace("_", "").upper()
    multiplier = 1.0
    if cleaned.endswith("B"):
        multiplier, cleaned = 1e9, cleaned[:-1]
    elif cleaned.endswith("M"):
        multiplier, cleaned = 1e6, cleaned[:-1]
    elif cleaned.endswith("T"):
        multiplier, cleaned = 1e12, cleaned[:-1]
    return float(cleaned) * multiplier


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="plan_compute.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Runs on CPU. It allocates nothing and trains nothing.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="small",
        help="preset name (tiny/small/medium/moe) or a configs/model/*.yaml path",
    )
    parser.add_argument(
        "--tokens",
        type=str,
        default="20e9",
        help="training token budget, e.g. 30e9 or 30B (default: 20e9)",
    )
    parser.add_argument(
        "--devices",
        type=int,
        nargs="*",
        default=None,
        help="device counts to plan for; default is 1 per local part, 8 otherwise",
    )
    parser.add_argument(
        "--mfu",
        type=float,
        default=None,
        help="override the assumed MFU with one you measured",
    )
    parser.add_argument(
        "--price",
        type=str,
        nargs="*",
        default=[],
        metavar="NAME=USD_PER_HOUR",
        help="override a catalogue price, e.g. 'H100 SXM=2.10'",
    )
    parser.add_argument(
        "--chinchilla",
        action="store_true",
        help="ignore --tokens and use 20 tokens per active parameter",
    )
    parser.add_argument(
        "--full-budget",
        action="store_true",
        help="add the Chapter 22 itemized budget for the cheapest cloud row",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args(argv)

    label, active, total = resolve_model(args.model)
    tokens = 20.0 * active if args.chinchilla else _parse_tokens(args.tokens)

    overrides: dict[str, float] = {}
    for item in args.price:
        name, _, value = item.partition("=")
        overrides[name.strip()] = float(value)

    catalogue = [
        Accelerator(
            a.name,
            a.track,
            a.peak_bf16_tflops,
            a.memory_gib,
            overrides.get(a.name, a.usd_per_hour),
            a.typical_mfu,
        )
        for a in CATALOGUE
    ]

    print(
        f"model      {label}: {total / 1e6:.1f}M parameters, "
        f"{active / 1e6:.1f}M active"
    )
    print(f"tokens     {tokens / 1e9:.2f}B   ({tokens / max(active, 1):.1f} per param)")
    print(f"compute    {flops_for_run(active, tokens) / 1e18:.3f} exaFLOPs (6ND)")
    print()

    plans: list[Plan] = []
    for accel in catalogue:
        counts = args.devices or ([1] if accel.track == "local" else [1, 8])
        for n in counts:
            plans.append(plan(active, tokens, accel, n, args.mfu))

    rows = [
        [
            p.accelerator,
            p.track,
            p.n_devices,
            f"{p.mfu:.2f}",
            f"{p.wall_clock_hours:,.1f}",
            f"{p.device_hours:,.0f}",
            "free" if p.usd == 0 else f"${p.usd:,.0f}",
        ]
        for p in plans
    ]
    _common.print_table(
        rows,
        ["accelerator", "track", "n", "mfu", "wall hours", "dev hours", "cost"],
    )

    if args.full_budget:
        cloud = [p for p in plans if p.track != "local"]
        if not cloud:
            print("\nno cloud row to itemize; pass --devices to add one")
        else:
            base = min(cloud, key=lambda p: p.usd)
            # Optimizer state dominates a checkpoint: AdamW carries two fp32
            # moments plus an fp32 master copy, so 16 bytes per parameter.
            ckpt_gib = total * 16 / 2**30
            budget = build_budget(
                base,
                checkpoint_gib=ckpt_gib,
                checkpoint_every_hours=0.5,
                retained=3,
                interruptions_per_day=0.5,
                restart_minutes=12.0,
                egress_gib=total * 2 / 2**30,
            )
            print(f"\nitemized budget for {base.accelerator} x{base.n_devices}")
            _common.print_table(
                [
                    ["training compute", f"${budget.train_usd:,.0f}"],
                    ["restarts and lost steps", f"${budget.restart_usd:,.0f}"],
                    ["checkpoint storage", f"${budget.storage_usd:,.0f}"],
                    ["weight egress", f"${budget.egress_usd:,.0f}"],
                    ["evaluation", f"${budget.eval_usd:,.0f}"],
                    ["idle and provisioning", f"${budget.idle_usd:,.0f}"],
                    ["TOTAL", f"${budget.total_usd:,.0f}"],
                ],
                ["line", "usd"],
            )
            print(f"\ncheckpoint size {ckpt_gib:.1f} GiB (weights + AdamW state, fp32)")
            for note in budget.notes:
                print(f"  note: {note}")

            # Figure 22-3: the project-wide GPU-hours itemization, separate
            # from the dollar table above. Ablations and failure overhead are
            # a property of the run plan, not of any one accelerator's price.
            run_budget = RunBudget(final_run_hours=base.wall_clock_hours)
            ablation_hours = run_budget.final_run_hours * run_budget.ablation_multiplier
            running_hours = run_budget.final_run_hours + ablation_hours
            failure_hours = running_hours * run_budget.failure_overhead()
            total_hours = run_budget.total_hours()
            print(f"\nrun budget (GPU-hours, {base.accelerator} plan)")
            _common.print_table(
                [
                    ["final run", f"{run_budget.final_run_hours:,.0f}"],
                    ["ablations", f"{ablation_hours:,.0f}"],
                    ["failure overhead", f"{failure_hours:,.0f}"],
                    ["TOTAL", f"{total_hours:,.0f}"],
                ],
                ["line", "gpu-hours"],
            )
            print(
                f"  final run is {100 * base.wall_clock_hours / total_hours:.0f}% "
                "of the GPU-hours total"
            )

    if args.json:
        import json

        print(
            json.dumps(
                {
                    "model": label,
                    "active_params": active,
                    "total_params": total,
                    "tokens": tokens,
                    "plans": [asdict(p) for p in plans],
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
