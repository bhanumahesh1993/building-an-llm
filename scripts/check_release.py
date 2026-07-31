#!/usr/bin/env python3
"""The release gate. Exits non-zero on any finding.

Chapter 51 (Packaging and Publishing a Release). This is what CI runs on a
release commit, and it is the whole of Part III compressed into one exit code.

    python scripts/check_release.py artifacts/release/llmbook-small-v1
    python scripts/check_release.py artifacts/release/llmbook-small-v1 --json
    python scripts/check_release.py --explain

Run it first against a deliberately incomplete directory. Seeing the gate fail
with a named finding is the fastest way to understand what it enforces, and it
is cheaper to learn that now than on the day you intended to publish.

The checks are deliberately boring: does the tokenizer exist, does the config
load, does the evaluation report carry a config hash, does every corpus in the
manifest have a resolved licence, does the declared licence match the file in
the directory. None of them is clever. All of them have blocked a real
release somewhere.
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
        prog="check_release.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="CPU only. It reads files and compares hashes; it loads no weights.",
    )
    parser.add_argument(
        "directory",
        nargs="?",
        default="artifacts/release",
        help="release directory to gate (default: artifacts/release)",
    )
    parser.add_argument(
        "--license-policy",
        dest="license_policy",
        type=str,
        default="configs/release/license_policy.yaml",
    )
    parser.add_argument(
        "--skip",
        nargs="*",
        default=[],
        metavar="CHECK",
        help="skip named checks; every skip is printed in the summary",
    )
    parser.add_argument(
        "--warn-only",
        dest="warn_only",
        action="store_true",
        help="report findings but exit zero; for a first look, never for CI",
    )
    parser.add_argument("--json", action="store_true", help="emit findings as JSON")
    parser.add_argument(
        "--explain",
        action="store_true",
        help="list every check and what it enforces, then exit",
    )
    args = parser.parse_args(argv)

    check = _common.require("llmbook.release.check", what="run the release gate")

    if args.explain:
        print(check.explain())
        return 0

    directory = Path(args.directory)
    if not directory.exists():
        raise SystemExit(
            f"no such release directory: {directory}\n"
            "  build one with `make release-package` first"
        )

    findings = check.run_gate(
        directory, license_policy=args.license_policy, skip=list(args.skip)
    )

    if args.json:
        import json

        print(json.dumps([str(f) for f in findings], indent=2))
    elif findings:
        print(f"{len(findings)} finding(s) in {directory}:")
        for finding in findings:
            print(f"  * {finding}")
    else:
        print(f"{directory}: all checks passed")

    if args.skip:
        print(f"\nskipped: {', '.join(args.skip)}")
    return 0 if (not findings or args.warn_only) else 1


if __name__ == "__main__":
    raise SystemExit(main())
