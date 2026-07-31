#!/usr/bin/env python3
"""Build constitutional AI data: the supervised set and the preference set.

Chapter 33 (Constitutional AI and Self-Critique). Constitutions live in
`configs/constitution/` as versioned YAML, one file per release, with their
fixtures alongside.

    python scripts/build_cai_data.py --constitution configs/constitution/default.yaml
    python scripts/build_cai_data.py --check-fixtures
    python scripts/build_cai_data.py --calibration-only

Both outputs come from one pass: the critique-and-revise loop produces the
supervised set that Chapter 27 consumes, and the position-swapped pairwise
labeller produces the preference set that Chapter 30 consumes.

Any category whose labeller fails its calibration gate is refused rather than
emitted. A constitution clause the model cannot apply consistently to the
hand-written fixtures is a clause that adds noise to the training set, and
noise attributed to a principle is worse than no principle.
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
        prog="build_cai_data.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "The fixture check runs on CPU in seconds. Generating the full "
            "data set samples the model and wants a GPU."
        ),
    )
    parser.add_argument(
        "--constitution",
        type=str,
        default="configs/constitution/default.yaml",
        help="versioned constitution file; its digest is stamped into every record",
    )
    parser.add_argument("--model", type=str, default=None, help="model to critique with")
    parser.add_argument("--prompts", type=str, default=None, help="red-team prompts")
    parser.add_argument(
        "--out-dir",
        dest="out_dir",
        type=str,
        default="data/cai",
        help="where the supervised and preference sets are written",
    )
    parser.add_argument(
        "--revisions",
        type=int,
        default=1,
        help="critique-and-revise rounds per prompt (default: 1)",
    )
    parser.add_argument(
        "--min-agreement",
        dest="min_agreement",
        type=float,
        default=0.75,
        help="calibration gate: per-category fixture agreement required",
    )
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--check-fixtures",
        dest="check_fixtures",
        action="store_true",
        help="run the constitution's fixtures against the model and stop",
    )
    parser.add_argument(
        "--calibration-only",
        dest="calibration_only",
        action="store_true",
        help="report per-category labeller calibration without emitting data",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    cai = _common.require(
        "llmbook.posttrain.constitutional",
        what="run the critique-and-revise loop and the pairwise labeller",
    )

    constitution = cai.Constitution.load(args.constitution)
    print(
        f"constitution {constitution.name} v{constitution.version} "
        f"digest {constitution.digest[:12]}"
    )

    if args.check_fixtures:
        return int(cai.check_fixtures(constitution, model=args.model))

    if args.calibration_only:
        report = cai.calibrate(constitution, model=args.model, seed=args.seed)
        print(report if isinstance(report, str) else str(report))
        return 0

    result = cai.build_datasets(
        constitution,
        model=args.model,
        prompts=Path(args.prompts) if args.prompts else None,
        out_dir=Path(args.out_dir),
        revisions=args.revisions,
        min_agreement=args.min_agreement,
        seed=args.seed,
        dry_run=args.dry_run,
    )
    print(result if isinstance(result, str) else str(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
