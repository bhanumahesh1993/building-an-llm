"""Shared utilities: logging, config, environment, seeding, run records,
benchmarking, and model-card assembly (Chapters 4, 14, 21, 26).
"""

from llmbook.utils.bench import BenchResult, bench, bench_stats, compare
from llmbook.utils.config import (
    apply_overrides,
    deep_merge,
    dump_config,
    get_dotted,
    load_config,
    load_yaml,
    set_dotted,
    split_known_args,
)
from llmbook.utils.env import (
    HardwareInfo,
    autocast_dtype,
    best_device,
    get_hardware_info,
    git_revision,
    run_record,
    supports_bf16,
)
from llmbook.utils.logging import (
    MetricLogger,
    MetricRecord,
    format_bytes,
    format_count,
    get_logger,
    is_main_process,
    timed,
)
from llmbook.utils.model_card import assemble_card, eval_results_from_dicts
from llmbook.utils.run_record import (
    RunRecord,
    config_hash,
    load_run_record,
    update_run_record,
    write_run_record,
)
from llmbook.utils.seed import NONDETERMINISM_NOTES, seed_everything, worker_init_fn

__all__ = [
    "NONDETERMINISM_NOTES",
    "BenchResult",
    "HardwareInfo",
    "MetricLogger",
    "MetricRecord",
    "RunRecord",
    "apply_overrides",
    "assemble_card",
    "autocast_dtype",
    "bench",
    "bench_stats",
    "best_device",
    "compare",
    "config_hash",
    "deep_merge",
    "dump_config",
    "eval_results_from_dicts",
    "format_bytes",
    "format_count",
    "get_dotted",
    "get_hardware_info",
    "get_logger",
    "git_revision",
    "is_main_process",
    "load_config",
    "load_run_record",
    "load_yaml",
    "run_record",
    "seed_everything",
    "set_dotted",
    "split_known_args",
    "supports_bf16",
    "timed",
    "update_run_record",
    "worker_init_fn",
    "write_run_record",
]
