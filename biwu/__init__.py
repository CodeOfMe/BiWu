"""BiWu (比武): Comprehensive benchmark suite."""

from .__version__ import __version__
from .api import (
    ToolResult,
    auto_run,
    discover_models,
    gpu_info,
    list_benchmarks,
    run_benchmark,
    run_suite,
)

__all__ = [
    "ToolResult",
    "auto_run",
    "discover_models",
    "gpu_info",
    "list_benchmarks",
    "run_benchmark",
    "run_suite",
    "__version__",
]