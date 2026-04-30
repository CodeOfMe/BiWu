"""BiWu (比武): Comprehensive benchmark suite for LLM, embedding, and reranking models.

Supports multiple inference backends: Ollama, GGUF (llama-cpp-python),
ModelScope, and HuggingFace.

References:
- MMLU: Hendrycks et al., arXiv:2009.03300
- HellaSwag: Zellers et al., arXiv:1905.07830
- ARC: Clark et al., arXiv:1803.05457
- GSM8K: Cobbe et al., arXiv:2110.14168
- TruthfulQA: Lin et al., arXiv:2109.07958
- CMMLU: Li et al., arXiv:2306.09212
- C-Eval: Huang et al., arXiv:2305.08322
- HumanEval: Chen et al., arXiv:2107.03374
- MMLU-Pro: Wang et al., arXiv:2406.01564
- BBH: Suzgun et al., arXiv:2206.04615
- HELM: Liang et al., arXiv:2211.09110
- MTEB: Muennighoff et al., arXiv:2210.07316
- C-MTEB: Xiao et al., arXiv:2307.09371
- BEIR: Thakur et al., arXiv:2104.08663
- RankLLM: Askari et al., arXiv:2310.18548
"""

from __future__ import annotations

import logging
import re
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_HOST = "http://localhost:11434"


class ModelType(Enum):
    LLM = "llm"
    EMBEDDING = "embedding"
    RERANKING = "reranking"


class BenchmarkCategory(Enum):
    LLM = "llm"
    EMBEDDING = "embedding"
    RERANKING = "reranking"


class BackendType(Enum):
    OLLAMA = "ollama"
    GGUF = "gguf"
    MODELSCOPE = "modelscope"
    HUGGINGFACE = "huggingface"


QUANT_BYTES_PER_PARAM: dict[str, float] = {
    "F16": 2.0,
    "Q4_0": 0.5,
    "Q4_1": 0.56,
    "Q5_0": 0.56,
    "Q5_1": 0.62,
    "Q8_0": 1.0,
    "Q3_K_S": 0.38,
    "Q3_K_M": 0.44,
    "Q3_K_L": 0.50,
    "Q4_K_S": 0.50,
    "Q4_K_M": 0.56,
    "Q5_K_S": 0.56,
    "Q5_K_M": 0.62,
    "Q6_K": 0.69,
    "Q2_K": 0.31,
    "IQ2_XXS": 0.25,
    "IQ2_XS": 0.28,
    "IQ2_S": 0.31,
    "IQ3_XXS": 0.31,
    "IQ3_S": 0.38,
    "IQ4_XS": 0.44,
    "IQ4_NL": 0.50,
    "IQ1_S": 0.19,
    "IQ1_M": 0.22,
}

DEFAULT_BYTES_PER_PARAM = 0.56
KV_CACHE_OVERHEAD_FACTOR = 1.15


@dataclass
class GPUInfo:
    index: int
    name: str
    total_vram_bytes: int
    used_vram_bytes: int = 0
    free_vram_bytes: int = 0

    @property
    def total_vram_gb(self) -> float:
        return self.total_vram_bytes / (1024**3)

    @property
    def free_vram_gb(self) -> float:
        return self.free_vram_bytes / (1024**3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "total_vram_gb": round(self.total_vram_gb, 2),
            "free_vram_gb": round(self.free_vram_gb, 2),
            "used_vram_gb": round(self.used_vram_bytes / (1024**3), 2),
        }


@dataclass
class ModelInfo:
    name: str
    model_type: ModelType
    backend_type: BackendType = BackendType.OLLAMA
    size: str = ""
    size_bytes: int = 0
    family: str = ""
    parameter_count: str = ""
    quantization: str = ""
    modified_at: str = ""
    estimated_vram_gb: float = 0.0
    path: str = ""
    source_id: str = ""

    @property
    def is_llm(self) -> bool:
        return self.model_type == ModelType.LLM

    @property
    def is_embedding(self) -> bool:
        return self.model_type == ModelType.EMBEDDING

    @property
    def is_reranking(self) -> bool:
        return self.model_type == ModelType.RERANKING

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.model_type.value,
            "backend": self.backend_type.value,
            "family": self.family,
            "size": self.size,
            "parameter_count": self.parameter_count,
            "quantization": self.quantization,
            "estimated_vram_gb": self.estimated_vram_gb,
            "path": self.path,
            "source_id": self.source_id,
        }


@dataclass
class BenchmarkResult:
    benchmark_name: str
    model_name: str
    metric_name: str
    metric_value: float
    num_samples: int = 0
    elapsed_seconds: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_name": self.benchmark_name,
            "model_name": self.model_name,
            "metric_name": self.metric_name,
            "metric_value": self.metric_value,
            "num_samples": self.num_samples,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "details": self.details,
        }


@dataclass
class SuiteResult:
    model_name: str
    results: list[BenchmarkResult] = field(default_factory=list)
    started_at: str = ""
    finished_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "results": [r.to_dict() for r in self.results],
        }


class Backend(ABC):
    """Abstract inference backend for model loading and inference."""

    backend_type: BackendType = BackendType.OLLAMA

    @abstractmethod
    def list_models(self) -> list[ModelInfo]:
        ...

    @abstractmethod
    def generate(
        self, model_id: str, prompt: str, system: str = "",
        temperature: float = 0.0, max_tokens: int = 512,
    ) -> str:
        ...

    @abstractmethod
    def chat(
        self, model_id: str, messages: list[dict[str, str]],
        temperature: float = 0.0, max_tokens: int = 512,
    ) -> str:
        ...

    @abstractmethod
    def embed(self, model_id: str, input: str | list[str]) -> list[list[float]]:
        ...

    @abstractmethod
    def close(self):
        ...

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def detect_gpus() -> list[GPUInfo]:
    gpus: list[GPUInfo] = []
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0:
            return gpus
        for line in result.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                continue
            gpus.append(GPUInfo(
                index=int(parts[0]),
                name=parts[1],
                total_vram_bytes=int(float(parts[2]) * 1024 * 1024),
                used_vram_bytes=int(float(parts[3]) * 1024 * 1024),
                free_vram_bytes=int(float(parts[4]) * 1024 * 1024),
            ))
    except FileNotFoundError:
        logger.debug("nvidia-smi not found")
    except Exception as e:
        logger.warning("GPU detection failed: %s", e)
    return gpus


def get_total_free_vram() -> int:
    gpus = detect_gpus()
    return max(g.free_vram_bytes for g in gpus) if gpus else 0


def get_total_vram() -> int:
    gpus = detect_gpus()
    return max(g.total_vram_bytes for g in gpus) if gpus else 0


def parse_parameter_count(param_str: str) -> float:
    s = param_str.strip().upper().replace(" ", "")
    if not s:
        return 0.0
    m = re.match(r"([\d.]+)\s*([BKMG]?)", s)
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = m.group(2)
    multipliers = {"": 1e9, "B": 1e9, "K": 1e3, "M": 1e6, "G": 1e9}
    return val * multipliers.get(unit, 1e9)


def estimate_model_vram_bytes(param_count_str: str, quantization: str) -> int:
    num_params = parse_parameter_count(param_count_str)
    if num_params <= 0:
        return 0
    bpp = QUANT_BYTES_PER_PARAM.get(quantization, DEFAULT_BYTES_PER_PARAM)
    return int(num_params * bpp * KV_CACHE_OVERHEAD_FACTOR)


def estimate_model_vram_gb(param_count_str: str, quantization: str) -> float:
    return estimate_model_vram_bytes(param_count_str, quantization) / (1024**3)


def _detect_model_type(name: str) -> ModelType:
    name_lower = name.lower()
    if any(k in name_lower for k in ["embed", "e5", "bge-", "jina-embeddings", "nomic-embed", "mxbai-embed"]):
        return ModelType.EMBEDDING
    if any(k in name_lower for k in ["rerank", "jina-reranker", "bge-reranker", "cross-encoder"]):
        return ModelType.RERANKING
    return ModelType.LLM


def filter_models_by_vram(models: list[ModelInfo], vram_bytes: int | None = None) -> list[ModelInfo]:
    if vram_bytes is None:
        vram_bytes = get_total_free_vram()
    if vram_bytes <= 0:
        return models
    result = []
    for m in models:
        est = estimate_model_vram_bytes(m.parameter_count, m.quantization)
        if est <= 0:
            try:
                sz = int(float(m.size.replace("GB", "").replace("MB", "")) * (1024**3 if "GB" in m.size else 1024**2))
                if sz <= vram_bytes:
                    result.append(m)
            except (ValueError, AttributeError):
                result.append(m)
        elif est <= vram_bytes:
            result.append(m)
    return result


class Benchmark(ABC):
    category: BenchmarkCategory = BenchmarkCategory.LLM
    description: str = ""
    reference: str = ""

    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def run(self, backend: Backend, model_id: str, num_samples: int = 0) -> BenchmarkResult: ...

    @abstractmethod
    def applicable_models(self) -> list[ModelType]: ...


_BENCHMARK_REGISTRY: dict[str, type[Benchmark]] = {}


def register_benchmark(cls: type[Benchmark]) -> type[Benchmark]:
    instance = cls.__new__(cls)
    _BENCHMARK_REGISTRY[instance.name()] = cls
    return cls


def list_all_benchmarks() -> list[dict[str, str]]:
    result = []
    for name, cls in sorted(_BENCHMARK_REGISTRY.items()):
        inst = cls.__new__(cls)
        result.append({
            "name": name,
            "category": inst.category.value,
            "description": inst.description,
            "reference": inst.reference,
        })
    return result


def get_benchmark(name: str) -> Benchmark:
    if name not in _BENCHMARK_REGISTRY:
        raise ValueError(f"Unknown benchmark: {name}. Available: {list(_BENCHMARK_REGISTRY.keys())}")
    return _BENCHMARK_REGISTRY[name]()


def run_benchmark_on_model(
    backend: Backend, benchmark_name: str, model_id: str, num_samples: int = 0,
) -> BenchmarkResult:
    benchmark = get_benchmark(benchmark_name)
    return benchmark.run(backend, model_id, num_samples)


def run_benchmarks_on_model(
    backend: Backend, benchmark_names: list[str], model_id: str, num_samples: int = 0,
) -> SuiteResult:
    from datetime import datetime, timezone

    result = SuiteResult(model_name=model_id)
    result.started_at = datetime.now(timezone.utc).isoformat()
    for bname in benchmark_names:
        try:
            bench_result = run_benchmark_on_model(backend, bname, model_id, num_samples)
            result.results.append(bench_result)
        except Exception as e:
            logger.error("Benchmark %s failed on model %s: %s", bname, model_id, e)
            result.results.append(BenchmarkResult(
                benchmark_name=bname, model_name=model_id,
                metric_name="error", metric_value=0.0, details={"error": str(e)},
            ))
    result.finished_at = datetime.now(timezone.utc).isoformat()
    return result