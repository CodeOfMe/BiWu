"""HuggingFace backend: download GGUF models from HuggingFace Hub and load locally."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from ..core import BackendType, ModelInfo
from .gguf_backend import GGUFBackend

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = os.path.expanduser("~/.cache/biwu/huggingface")


class HuggingFaceBackend(GGUFBackend):
    """Backend for downloading GGUF models from HuggingFace Hub and running locally."""

    backend_type = BackendType.HUGGINGFACE

    def __init__(
        self,
        n_gpu_layers: int = -1,
        n_ctx: int = 4096,
        verbose: bool = False,
        cache_dir: str = DEFAULT_CACHE_DIR,
        hf_token: str | None = None,
    ):
        super().__init__(n_gpu_layers=n_gpu_layers, n_ctx=n_ctx, verbose=verbose)
        self.cache_dir = cache_dir
        self.hf_token = hf_token or os.environ.get("HF_TOKEN", os.environ.get("HUGGING_FACE_HUB_TOKEN"))
        os.makedirs(self.cache_dir, exist_ok=True)
        self._model_id_to_path: dict[str, str] = {}

    def _download_from_hub(self, repo_id: str, filename: str | None = None) -> Path:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            raise ImportError(
                "huggingface_hub is required for HuggingFace backend. "
                "Install with: pip install huggingface_hub"
            )

        kwargs: dict[str, Any] = {"repo_id": repo_id, "cache_dir": self.cache_dir}
        if self.hf_token:
            kwargs["token"] = self.hf_token

        if filename:
            kwargs["filename"] = filename
            local_path = hf_hub_download(**kwargs)
        else:
            kwargs["filename"] = "*.gguf"
            try:
                local_path = hf_hub_download(**kwargs)
            except Exception:
                del kwargs["filename"]
                results = hf_hub_download(**kwargs, glob_pattern="*.gguf")
                local_path = results if isinstance(results, str) else results

        return Path(local_path)

    def download_model(self, repo_id: str, filename: str | None = None) -> ModelInfo:
        local = self._download_from_hub(repo_id, filename)
        info = self._get_model_info_from_path(str(local))
        info.source_id = repo_id
        info.name = f"{repo_id}/{info.name}" if "/" not in info.name else info.name
        self._model_id_to_path[repo_id] = str(local)
        return info

    def list_models(self) -> list[ModelInfo]:
        return list(self._loaded_models.values())

    def generate(
        self, model_id: str, prompt: str, system: str = "",
        temperature: float = 0.0, max_tokens: int = 512,
    ) -> str:
        local_path = self._ensure_local(model_id)
        return super().generate(local_path, prompt, system, temperature, max_tokens)

    def chat(
        self, model_id: str, messages: list[dict[str, str]],
        temperature: float = 0.0, max_tokens: int = 512,
    ) -> str:
        local_path = self._ensure_local(model_id)
        return super().chat(local_path, messages, temperature, max_tokens)

    def embed(self, model_id: str, input: str | list[str]) -> list[list[float]]:
        local_path = self._ensure_local(model_id)
        return super().embed(local_path, input)

    def _ensure_local(self, model_id: str) -> str:
        if model_id in self._loaded_models:
            return model_id
        p = Path(model_id)
        if p.exists():
            return model_id
        if model_id in self._model_id_to_path:
            return self._model_id_to_path[model_id]
        info = self.download_model(model_id)
        return str(Path(info.path).resolve())