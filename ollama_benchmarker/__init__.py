"""ollama-benchmarker: Comprehensive benchmark suite for Ollama models."""

from .__version__ import __version__
from .api import ToolResult, discover_models, list_benchmarks, run_benchmark, run_suite

__all__ = [
    "ToolResult",
    "list_benchmarks",
    "run_benchmark",
    "run_suite",
    "discover_models",
    "__version__",
]
