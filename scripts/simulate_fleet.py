#!/usr/bin/env python3
"""Drive the router and the canary controller against synthetic traffic.

Chapter 36 (Inference Serving), fleet section. This exists so the chapter's
exercises run without a GPU: the request stream, the weighted router, and the
gated canary controller are all real, and the model behind them is replaced by
a latency model fitted to whatever `make bench-frontier` measured on your own
hardware.

    python scripts/simulate_fleet.py --rps 40 --duration 120
    python scripts/simulate_fleet.py --canary 0.05 --error-rate 0.02
    python scripts/simulate_fleet.py --rps 200 --replicas 8 --plot

What the simulation is for: seeing admission control and preemption behave
under a load you cannot afford to generate for real, and watching the canary
controller roll back on an error-rate breach before it has served much traffic.

What it is not for: latency numbers. Those come from `make bench-frontier` on
the hardware you intend to use. A simulated p99 is a property of the
simulator.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="simulate_fleet.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="CPU only, by design. No model weights are loaded.",
    )
    parser.add_argument("--rps", type=float, default=20.0, help="offered load")
    parser.add_argument("--duration", type=float, default=60.0, help="seconds")
    parser.add_argument("--replicas", type=int, default=4)
    parser.add_argument(
        "--max-batch", dest="max_batch", type=int, default=32, help="per replica"
    )
    parser.add_argument(
        "--prompt-tokens",
        dest="prompt_tokens",
        type=int,
        default=512,
        help="mean prompt length; sampled around this",
    )
    parser.add_argument(
        "--output-tokens",
        dest="output_tokens",
        type=int,
        default=128,
        help="mean completion length; sampled around this",
    )
    parser.add_argument(
        "--arrival",
        choices=["poisson", "bursty", "constant"],
        default="poisson",
        help="arrival process (default: poisson)",
    )
    parser.add_argument(
        "--canary",
        type=float,
        default=0.0,
        help="fraction of traffic routed to the canary version",
    )
    parser.add_argument(
        "--error-rate",
        dest="error_rate",
        type=float,
        default=0.0,
        help="injected error rate on the canary, to exercise the rollback gate",
    )
    parser.add_argument(
        "--error-budget",
        dest="error_budget",
        type=float,
        default=0.01,
        help="canary error rate above which the controller rolls back",
    )
    parser.add_argument(
        "--latency-model",
        dest="latency_model",
        type=str,
        default=None,
        help="CSV from `make bench-frontier`; defaults to the built-in fit",
    )
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", type=str, default=None, help="write metrics CSV here")
    parser.add_argument(
        "--plot", action="store_true", help="also render the queue-depth trace"
    )
    args = parser.parse_args(argv)

    rollout = _common.require(
        "llmbook.serve.rollout", what="route traffic and gate the canary"
    )
    result = rollout.simulate(
        rps=args.rps,
        duration=args.duration,
        replicas=args.replicas,
        max_batch=args.max_batch,
        prompt_tokens=args.prompt_tokens,
        output_tokens=args.output_tokens,
        arrival=args.arrival,
        canary=args.canary,
        error_rate=args.error_rate,
        error_budget=args.error_budget,
        latency_model=Path(args.latency_model) if args.latency_model else None,
        seed=args.seed,
        out=Path(args.out) if args.out else None,
        plot=args.plot,
    )
    print(result if isinstance(result, str) else str(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
