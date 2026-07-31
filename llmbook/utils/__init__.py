"""Shared utilities: logging, config, environment (Chapter 4)."""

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

__all__ = [
    "HardwareInfo",
    "MetricLogger",
    "MetricRecord",
    "apply_overrides",
    "autocast_dtype",
    "best_device",
    "deep_merge",
    "dump_config",
    "format_bytes",
    "format_count",
    "get_dotted",
    "get_hardware_info",
    "get_logger",
    "git_revision",
    "is_main_process",
    "load_config",
    "load_yaml",
    "run_record",
    "set_dotted",
    "split_known_args",
    "supports_bf16",
    "timed",
]
