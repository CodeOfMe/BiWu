"""GGUF direct loading backend using llama-cpp-python."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ..core import (
    Backend,
    BackendType,
    ModelInfo,
    ModelType,
    _detect_model_type,
    estimate_model_vram_gb,
)

logger = logging.getLogger(__name__)


class GGUFBackend(Backend):
    """Backend for loading .gguf files directly via llama-cpp-python."""

    backend_type = BackendType.GGUF

    def __init__(
        self,
        n_gpu_layers: int = -1,
        n_ctx: int = 4096,
        verbose: bool = False,
    ):
        self.n_gpu_layers = n_gpu_layers
        self.n_ctx = n_ctx
        self.verbose = verbose
        self._loaded_models: dict[str, Any] = {}
        self._embed_models: dict[str, Any] = {}

    def _get_llama(self):
        try:
            from llama_cpp import Llama
            return Llama
        except ImportError:
            raise ImportError(
                "llama-cpp-python is required for GGUF backend. "
                "Install with: pip install llama-cpp-python"
            )

    def _get_model_info_from_path(self, path: str) -> ModelInfo:
        p = Path(path)
        name = p.stem
        stat = p.stat() if p.exists() else None
        size_bytes = stat.st_size if stat else 0
        size_str = f"{size_bytes / 1e9:.1f}GB" if size_bytes else ""
        quant = ""
        for q in ["Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0", "Q4_0", "Q5_0", "F16", "IQ4_XS"]:
            if q.lower() in name.lower():
                quant = q
                break
        param_str = ""
        for tag in ["70B", "34B", "13B", "8B", "7B", "3B", "1.5B", "1B", "0.5B"]:
            if tag.lower() in name.lower():
                param_str = tag
                break
        model_type = _detect_model_type(name)
        est = estimate_model_vram_gb(param_str, quant)
        return ModelInfo(
            name=name, model_type=model_type, backend_type=BackendType.GGUF,
            size=size_str, size_bytes=size_bytes, family=name.split("-")[0] if "-" in name else name,
            parameter_count=param_str, quantization=quant,
            estimated_vram_gb=round(est, 2) if est > 0 else 0.0,
            path=str(p.resolve()),
        )

    def list_models(self) -> list[ModelInfo]:
        return [self._get_model_info_from_path(mid) for mid in self._loaded_models]

    def _load_model(self, model_id: str) -> Any:
        Llama = self._get_llama()
        path = model_id
        if model_id not in self._loaded_models:
            if not Path(path).exists():
                raise FileNotFoundError(f"GGUF file not found: {path}")
            model_type = _detect_model_type(path)
            if model_type == ModelType.EMBEDDING:
                self._loaded_models[model_id] = Llama(
                    model_path=path, n_gpu_layers=self.n_gpu_layers,
                    n_ctx=self.n_ctx, verbose=self.verbose, embedding=True,
                )
            else:
                self._loaded_models[model_id] = Llama(
                    model_path=path, n_gpu_layers=self.n_gpu_layers,
                    n_ctx=self.n_ctx, verbose=self.verbose,
                )
        return self._loaded_models[model_id]

    def generate(
        self, model_id: str, prompt: str, system: str = "",
        temperature: float = 0.0, max_tokens: int = 512,
    ) -> str:
        llm = self._load_model(model_id)
        kwargs: dict[str, Any] = {
            "prompt": prompt, "max_tokens": max_tokens,
            "temperature": temperature if temperature > 0 else 0.01,
        }
        if system:
            kwargs["system_prompt"] = system
        result = llm(**kwargs)
        return result["choices"][0]["text"].strip()

    def chat(
        self, model_id: str, messages: list[dict[str, str]],
        temperature: float = 0.0, max_tokens: int = 512,
    ) -> str:
        llm = self._load_model(model_id)
        result = llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature if temperature > 0 else 0.01,
        )
        return result["choices"][0]["message"]["content"].strip()

    def embed(self, model_id: str, input: str | list[str]) -> list[list[float]]:
        llm = self._load_model(model_id)
        texts = input if isinstance(input, list) else [input]
        all_embeddings = []
        for text in texts:
            result = llm.create_embedding(input=text)
            all_embeddings.append(result["data"][0]["embedding"])
        return all_embeddings

    def close(self):
        self._loaded_models.clear()
        self._embed_models.clear()