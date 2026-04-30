"""Unified Python API for BiWu with ToolResult pattern."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .__version__ import __version__
from .core import (
    Backend,
    BenchmarkCategory,
    detect_gpus,
    filter_models_by_vram,
    get_total_free_vram,
    get_total_vram,
    list_all_benchmarks,
    run_benchmark_on_model,
    run_benchmarks_on_model,
)


def _ensure_loaded():
    import biwu.benchmarks.arc  # noqa: F401
    import biwu.benchmarks.bbh  # noqa: F401
    import biwu.benchmarks.ceval_cmmlu  # noqa: F401
    import biwu.benchmarks.gsm8k  # noqa: F401
    import biwu.benchmarks.hellaswag  # noqa: F401
    import biwu.benchmarks.humaneval  # noqa: F401
    import biwu.benchmarks.mmlu  # noqa: F401
    import biwu.benchmarks.mteb  # noqa: F401
    import biwu.benchmarks.reranking  # noqa: F401
    import biwu.benchmarks.truthfulqa  # noqa: F401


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
) -> ToolResult:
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
            success=True, data=benchmarks,
            metadata={"version": __version__, "category_filter": category},
        )
    except Exception as e:
        return ToolResult(success=False, error=str(e))


def discover_models(
    *,
    backend: str = "ollama",
    host: str = "http://localhost:11434",
    gpu_only: bool = False,
) -> ToolResult:
    _ensure_loaded()
    try:
        b = _create_backend(backend, host=host)
        models = b.list_models()
        if gpu_only:
            models = filter_models_by_vram(models)
        gpu_list = [g.to_dict() for g in detect_gpus()]
        b.close()
        return ToolResult(
            success=True,
            data=[m.to_dict() for m in models],
            metadata={
                "version": __version__, "backend": backend,
                "gpu_only": gpu_only, "gpus": gpu_list,
            },
        )
    except Exception as e:
        return ToolResult(success=False, error=str(e))


def gpu_info(
    *,
    host: str = "http://localhost:11434",
) -> ToolResult:
    _ensure_loaded()
    try:
        gpus = detect_gpus()
        from .backends import OllamaBackend
        with OllamaBackend(host=host) as client:
            all_models = client.list_models()
        total_vram = get_total_vram()
        free_vram = get_total_free_vram()
        gpu_fitable = filter_models_by_vram(all_models, free_vram)
        return ToolResult(
            success=True,
            data={
                "gpus": [g.to_dict() for g in gpus],
                "total_vram_gb": round(total_vram / (1024**3), 2),
                "free_vram_gb": round(free_vram / (1024**3), 2),
                "all_models": [m.to_dict() for m in all_models],
                "gpu_fitable_models": [m.to_dict() for m in gpu_fitable],
                "offload_required_models": [
                    {**m.to_dict(), "free_vram_gb": round(free_vram / (1024**3), 2)}
                    for m in all_models
                    if m not in gpu_fitable and m.estimated_vram_gb > 0
                ],
            },
            metadata={"version": __version__},
        )
    except Exception as e:
        return ToolResult(success=False, error=str(e))


def run_benchmark(
    *,
    benchmark_name: str,
    model: str,
    backend: str = "ollama",
    host: str = "http://localhost:11434",
    num_samples: int = 0,
) -> ToolResult:
    _ensure_loaded()
    try:
        b = _create_backend(backend, host=host)
        result = run_benchmark_on_model(b, benchmark_name, model, num_samples)
        b.close()
        return ToolResult(success=True, data=result.to_dict(), metadata={"version": __version__})
    except Exception as e:
        return ToolResult(success=False, error=str(e))


def run_suite(
    *,
    models: list[str],
    benchmarks: list[str] | None = None,
    category: str = "all",
    backend: str = "ollama",
    host: str = "http://localhost:11434",
    num_samples: int = 0,
) -> ToolResult:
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

        b = _create_backend(backend, host=host)
        results = []
        for model in models:
            suite = run_benchmarks_on_model(b, benchmarks, model, num_samples)
            results.append(suite.to_dict())
        b.close()
        return ToolResult(
            success=True, data=results,
            metadata={"version": __version__, "category": category, "backend": backend},
        )
    except Exception as e:
        return ToolResult(success=False, error=str(e))


def auto_run(
    *,
    backend: str = "ollama",
    host: str = "http://localhost:11434",
    num_samples: int = 0,
    gpu_only: bool = True,
) -> ToolResult:
    _ensure_loaded()
    try:
        gpus = detect_gpus()
        total_vram = get_total_vram()
        free_vram = get_total_free_vram()

        b = _create_backend(backend, host=host)
        all_models = b.list_models()
        selected_models = filter_models_by_vram(all_models, free_vram) if gpu_only else all_models

        model_plan = []
        for m in selected_models:
            cat = m.model_type.value
            all_benches = list_all_benchmarks()
            cat_map = {
                "llm": BenchmarkCategory.LLM,
                "embedding": BenchmarkCategory.EMBEDDING,
                "reranking": BenchmarkCategory.RERANKING,
            }
            bc = cat_map.get(cat)
            if bc:
                benches = [bb["name"] for bb in all_benches if bb["category"] == bc.value]
            else:
                benches = [bb["name"] for bb in all_benches]
            model_plan.append({
                "name": m.name, "type": cat,
                "backend": m.backend_type.value,
                "benchmarks": benches,
                "estimated_vram_gb": m.estimated_vram_gb,
            })

        results = []
        for plan in model_plan:
            suite = run_benchmarks_on_model(b, plan["benchmarks"], plan["name"], num_samples)
            results.append(suite.to_dict())
        b.close()

        return ToolResult(
            success=True,
            data={
                "gpus": [g.to_dict() for g in gpus],
                "total_vram_gb": round(total_vram / (1024**3), 2) if total_vram > 0 else 0.0,
                "free_vram_gb": round(free_vram / (1024**3), 2) if free_vram > 0 else 0.0,
                "selected_models": len(selected_models),
                "model_plan": model_plan,
                "results": results,
            },
            metadata={"version": __version__, "gpu_only": gpu_only, "backend": backend},
        )
    except Exception as e:
        return ToolResult(success=False, error=str(e))


def _create_backend(backend: str = "ollama", **kwargs) -> Backend:
    from .backends import GGUFBackend, HuggingFaceBackend, ModelScopeBackend, OllamaBackend
    backends = {
        "ollama": OllamaBackend,
        "gguf": GGUFBackend,
        "modelscope": ModelScopeBackend,
        "huggingface": HuggingFaceBackend,
    }
    cls = backends.get(backend)
    if cls is None:
        raise ValueError(f"Unknown backend: {backend}. Available: {list(backends.keys())}")
    return cls(**kwargs)