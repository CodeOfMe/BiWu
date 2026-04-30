"""OpenAI function-calling tools integration for BiWu."""

from __future__ import annotations

import json
from typing import Any

from .api import auto_run, discover_models, gpu_info, list_benchmarks, run_benchmark, run_suite

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "biwu_list_benchmarks",
            "description": "List available benchmarks, filtered by category (llm, embedding, reranking)",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Filter: 'llm', 'embedding', 'reranking', or 'all'",
                        "default": "all",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "biwu_discover_models",
            "description": "Discover models on Ollama or from GGUF/ModelScope/HuggingFace backends",
            "parameters": {
                "type": "object",
                "properties": {
                    "backend": {
                        "type": "string",
                        "description": "Backend: 'ollama', 'gguf', 'modelscope', 'huggingface'",
                        "default": "ollama",
                    },
                    "host": {
                        "type": "string",
                        "description": "Ollama host URL (ollama backend only)",
                        "default": "http://localhost:11434",
                    },
                    "gpu_only": {
                        "type": "boolean",
                        "description": "Only return models that fit in GPU VRAM",
                        "default": False,
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "biwu_gpu_info",
            "description": "Detect GPU info and list models that fit in VRAM vs need CPU offload",
            "parameters": {
                "type": "object",
                "properties": {
                    "host": {
                        "type": "string",
                        "description": "Ollama host URL",
                        "default": "http://localhost:11434",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "biwu_run_benchmark",
            "description": "Run a single benchmark on a model via any backend",
            "parameters": {
                "type": "object",
                "properties": {
                    "benchmark_name": {"type": "string", "description": "Benchmark name"},
                    "model": {"type": "string", "description": "Model name or path"},
                    "backend": {
                        "type": "string",
                        "description": "Backend: 'ollama', 'gguf', 'modelscope', 'huggingface'",
                        "default": "ollama",
                    },
                    "host": {
                        "type": "string",
                        "description": "Ollama host URL",
                        "default": "http://localhost:11434",
                    },
                    "num_samples": {"type": "integer", "description": "Samples (0=all)", "default": 0},
                },
                "required": ["benchmark_name", "model"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "biwu_run_suite",
            "description": "Run a benchmark suite on models via any backend",
            "parameters": {
                "type": "object",
                "properties": {
                    "models": {"type": "array", "items": {"type": "string"}, "description": "Model names/paths"},
                    "category": {"type": "string", "description": "Category filter", "default": "all"},
                    "backend": {"type": "string", "description": "Backend", "default": "ollama"},
                    "host": {"type": "string", "description": "Ollama host URL", "default": "http://localhost:11434"},
                    "num_samples": {"type": "integer", "description": "Samples (0=all)", "default": 0},
                },
                "required": ["models"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "biwu_auto_run",
            "description": "Auto-detect GPU, select models, run all applicable benchmarks",
            "parameters": {
                "type": "object",
                "properties": {
                    "backend": {"type": "string", "description": "Backend", "default": "ollama"},
                    "host": {"type": "string", "description": "Ollama host URL", "default": "http://localhost:11434"},
                    "num_samples": {"type": "integer", "description": "Samples (0=all)", "default": 0},
                    "gpu_only": {"type": "boolean", "description": "Only GPU-fitable models", "default": True},
                },
                "required": [],
            },
        },
    },
]


def dispatch(name: str, arguments: dict[str, Any] | str) -> dict[str, Any]:
    if isinstance(arguments, str):
        arguments = json.loads(arguments)

    handlers = {
        "biwu_list_benchmarks": list_benchmarks,
        "biwu_discover_models": discover_models,
        "biwu_gpu_info": gpu_info,
        "biwu_run_benchmark": run_benchmark,
        "biwu_run_suite": run_suite,
        "biwu_auto_run": auto_run,
    }

    handler = handlers.get(name)
    if handler is None:
        raise ValueError(f"Unknown tool: {name}")
    result = handler(**arguments)
    return result.to_dict()