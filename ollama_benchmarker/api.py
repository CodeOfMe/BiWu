"""Unified Python API for ollama-benchmarker with ToolResult pattern."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .__version__ import __version__
from .core import (
    BenchmarkCategory,
    OllamaClient,
    list_all_benchmarks,
    run_benchmark_on_model,
    run_benchmarks_on_model,
)


def _ensure_loaded():
    pass  # noqa: F401


@dataclass
class ToolResult:
    success: bool
    data: Any = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "data": self.data,
            "error": self.error,
            "metadata": self.metadata,
        }


def list_benchmarks(
    *,
    category: str = "all",
    host: str = "http://localhost:11434",
) -> ToolResult:
    """List available benchmarks, optionally filtered by category.

    Args:
        category: Filter by category: "llm", "embedding", "reranking", or "all".
        host: Ollama host URL.

    Returns:
        ToolResult with list of benchmark info dicts.
    """
    _ensure_loaded()
    try:
        benchmarks = list_all_benchmarks()
        if category != "all":
            cat_map = {
                "llm": BenchmarkCategory.LLM,
                "embedding": BenchmarkCategory.EMBEDDING,
                "reranking": BenchmarkCategory.RERANKING,
            }
            cat = cat_map.get(category)
            if cat:
                benchmarks = [b for b in benchmarks if b["category"] == cat.value]
        return ToolResult(
            success=True,
            data=benchmarks,
            metadata={"version": __version__, "category_filter": category},
        )
    except Exception as e:
        return ToolResult(success=False, error=str(e))


def discover_models(
    *,
    host: str = "http://localhost:11434",
) -> ToolResult:
    """Discover models available on the Ollama server.

    Args:
        host: Ollama host URL.

    Returns:
        ToolResult with list of ModelInfo dicts.
    """
    try:
        with OllamaClient(host=host) as client:
            models = client.list_models()
        return ToolResult(
            success=True,
            data=[
                {
                    "name": m.name,
                    "type": m.model_type.value,
                    "family": m.family,
                    "size": m.size,
                    "parameter_count": m.parameter_count,
                    "quantization": m.quantization,
                }
                for m in models
            ],
            metadata={"version": __version__, "host": host},
        )
    except Exception as e:
        return ToolResult(success=False, error=str(e))


def run_benchmark(
    *,
    benchmark_name: str,
    model: str,
    num_samples: int = 0,
    host: str = "http://localhost:11434",
) -> ToolResult:
    """Run a single benchmark on a model.

    Args:
        benchmark_name: Name of the benchmark to run.
        model: Ollama model name.
        num_samples: Number of samples (0=all).
        host: Ollama host URL.

    Returns:
        ToolResult with benchmark result.
    """
    _ensure_loaded()
    try:
        with OllamaClient(host=host) as client:
            result = run_benchmark_on_model(client, benchmark_name, model, num_samples)
        return ToolResult(
            success=True,
            data=result.to_dict(),
            metadata={"version": __version__},
        )
    except Exception as e:
        return ToolResult(success=False, error=str(e))


def run_suite(
    *,
    models: list[str],
    benchmarks: list[str] | None = None,
    category: str = "all",
    num_samples: int = 0,
    host: str = "http://localhost:11434",
) -> ToolResult:
    """Run a benchmark suite on multiple models.

    Args:
        models: List of Ollama model names.
        benchmarks: List of benchmark names (default: all in category).
        category: Filter benchmarks by category: "llm", "embedding", "reranking", "all".
        num_samples: Number of samples (0=all).
        host: Ollama host URL.

    Returns:
        ToolResult with suite results for all models.
    """
    _ensure_loaded()
    try:
        if benchmarks is None:
            all_benches = list_all_benchmarks()
            if category != "all":
                cat_map = {
                    "llm": BenchmarkCategory.LLM,
                    "embedding": BenchmarkCategory.EMBEDDING,
                    "reranking": BenchmarkCategory.RERANKING,
                }
                cat = cat_map.get(category)
                if cat:
                    all_benches = [b for b in all_benches if b["category"] == cat.value]
            benchmarks = [b["name"] for b in all_benches]

        results = []
        with OllamaClient(host=host) as client:
            for model in models:
                suite = run_benchmarks_on_model(client, benchmarks, model, num_samples)
                results.append(suite.to_dict())

        return ToolResult(
            success=True,
            data=results,
            metadata={"version": __version__, "category": category},
        )
    except Exception as e:
        return ToolResult(success=False, error=str(e))
