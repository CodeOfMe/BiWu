"""Ollama inference backend."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from ..core import (
    Backend,
    BackendType,
    ModelInfo,
    _detect_model_type,
    estimate_model_vram_gb,
)

logger = logging.getLogger(__name__)


class OllamaBackend(Backend):
    """Backend for Ollama server API."""

    backend_type = BackendType.OLLAMA

    def __init__(self, host: str = "http://localhost:11434", timeout: float = 120.0):
        self.host = host.rstrip("/")
        self.timeout = timeout
        self._client: httpx.Client | None = None

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(base_url=self.host, timeout=self.timeout)
        return self._client

    def list_models(self) -> list[ModelInfo]:
        try:
            resp = self.client.get("/api/tags")
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            logger.error("Failed to connect to Ollama at %s: %s", self.host, e)
            return []

        models = []
        for m in data.get("models", []):
            name = m.get("name", "")
            size_bytes = m.get("size", 0)
            size_str = f"{size_bytes / 1e9:.1f}GB" if size_bytes else ""
            details = m.get("details", {})
            family = details.get("family", "")
            param_count = details.get("parameter_count", "")
            quant = details.get("quantization_level", "")
            model_type = _detect_model_type(name)
            est_vram = estimate_model_vram_gb(param_count, quant)
            models.append(ModelInfo(
                name=name, model_type=model_type, backend_type=BackendType.OLLAMA,
                size=size_str, size_bytes=size_bytes, family=family,
                parameter_count=param_count, quantization=quant,
                modified_at=m.get("modified_at", ""), estimated_vram_gb=round(est_vram, 2) if est_vram > 0 else 0.0,
            ))
        return models

    def generate(
        self, model_id: str, prompt: str, system: str = "",
        temperature: float = 0.0, max_tokens: int = 512,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model_id, "prompt": prompt, "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if system:
            payload["system"] = system
        resp = self.client.post("/api/generate", json=payload)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()

    def chat(
        self, model_id: str, messages: list[dict[str, str]],
        temperature: float = 0.0, max_tokens: int = 512,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model_id, "messages": messages, "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        resp = self.client.post("/api/chat", json=payload)
        resp.raise_for_status()
        return resp.json().get("message", {}).get("content", "").strip()

    def embed(self, model_id: str, input: str | list[str]) -> list[list[float]]:
        payload: dict[str, Any] = {
            "model": model_id,
            "input": input if isinstance(input, list) else [input],
        }
        resp = self.client.post("/api/embed", json=payload)
        resp.raise_for_status()
        return resp.json().get("embeddings", [])

    def close(self):
        if self._client:
            self._client.close()
            self._client = None