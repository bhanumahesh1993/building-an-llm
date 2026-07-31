#!/usr/bin/env python3
"""Serve a checkpoint behind the Chapter 37 API.

Chapter 36 (Inference Serving) provides the scheduler and the paged cache;
Chapter 37 (The API Layer) provides the routes, the SSE stream, and the
probes. `make serve` runs this on CPU against the `tiny` config, which is
enough to exercise every code path in both chapters.

    python scripts/serve.py --config configs/model/tiny.yaml
    python scripts/serve.py --checkpoint out/small/checkpoints/latest.pt \\
        --host 0.0.0.0 --port 8000
    python scripts/serve.py --checkpoint out/small/latest.pt --speculative \\
        --draft out/small-draft/latest.pt

Speculative decoding is on below `--spec-max-batch` and off above it. That
cutoff is not a tuning preference: above it the target model's forward pass is
already compute-bound and verifying several draft tokens costs what generating
them would have, so the speedup goes to zero and then negative.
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
        prog="serve.py",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Runs on CPU with the `tiny` config. Real throughput needs a GPU; "
            "the CPU path exists so the API contract tests have a server."
        ),
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="model to serve")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="model config when serving an untrained model (demo and tests)",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--max-batch",
        dest="max_batch",
        type=int,
        default=32,
        help="maximum sequences in flight per engine step",
    )
    parser.add_argument(
        "--max-model-len",
        dest="max_model_len",
        type=int,
        default=None,
        help="context ceiling; defaults to the model's block_size",
    )
    parser.add_argument(
        "--kv-blocks",
        dest="kv_blocks",
        type=int,
        default=None,
        help="paged KV cache blocks to preallocate; default sizes to free memory",
    )
    parser.add_argument(
        "--block-size",
        dest="block_size",
        type=int,
        default=16,
        help="tokens per KV block (default: 16)",
    )
    parser.add_argument(
        "--chunked-prefill",
        dest="chunked_prefill",
        type=int,
        default=None,
        help="prefill chunk size in tokens; disables chunking when omitted",
    )
    parser.add_argument(
        "--speculative",
        action="store_true",
        help="enable speculative decoding with --draft below the batch cutoff",
    )
    parser.add_argument("--draft", type=str, default=None, help="draft checkpoint")
    parser.add_argument("--spec-k", dest="spec_k", type=int, default=4)
    parser.add_argument(
        "--spec-max-batch", dest="spec_max_batch", type=int, default=8
    )
    parser.add_argument(
        "--api-key-env",
        dest="api_key_env",
        default="LLMBOOK_API_KEY",
        help="environment variable holding the API key; never a literal key",
    )
    parser.add_argument(
        "--no-metrics",
        dest="metrics",
        action="store_false",
        help="do not expose the Prometheus registry at /metrics",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="build the engine, run one generation, print the metrics, and exit",
    )
    args = parser.parse_args(argv)

    if args.speculative and not args.draft:
        raise SystemExit("--speculative needs --draft <checkpoint>")

    engine_mod = _common.require(
        "llmbook.serve.engine", what="schedule and batch requests"
    )
    engine = engine_mod.build_engine(
        checkpoint=args.checkpoint,
        config=args.config,
        max_batch=args.max_batch,
        max_model_len=args.max_model_len,
        kv_blocks=args.kv_blocks,
        block_size=args.block_size,
        chunked_prefill=args.chunked_prefill,
        speculative=args.speculative,
        draft=args.draft,
        spec_k=args.spec_k,
        spec_max_batch=args.spec_max_batch,
    )

    if args.check:
        print(engine_mod.self_check(engine))
        return 0

    api = _common.require("llmbook.serve.api", what="expose the HTTP routes")
    uvicorn = _common.optional("uvicorn")
    if uvicorn is None:
        raise SystemExit(
            "uvicorn is not installed; run `pip install -e '.[serve]'`.\n"
            "  --check runs the engine without the HTTP layer if you only "
            "want to test generation."
        )

    app = api.build_app(engine, api_key_env=args.api_key_env, metrics=args.metrics)
    print(f"serving on http://{args.host}:{args.port}  (Ctrl-C to stop)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
