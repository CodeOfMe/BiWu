"""ModelScope backend: download GGUF models from ModelScope and load locally."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from urllib.parse import urlparse

from ..core import BackendType, ModelInfo
from .gguf_backend import GGUFBackend

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = os.path.expanduser("~/.cache/biwu/modelscope")


class ModelScopeBackend(GGUFBackend):
    """Backend for downloading GGUF models from ModelScope and running locally."""

    backend_type = BackendType.MODELSCOPE

    def __init__(
        self,
        n_gpu_layers: int = -1,
        n_ctx: int = 4096,
        verbose: bool = False,
        cache_dir: str = DEFAULT_CACHE_DIR,
    ):
        super().__init__(n_gpu_layers=n_gpu_layers, n_ctx=n_ctx, verbose=verbose)
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    def _download_file(self, url: str, dest: Path) -> Path:
        if dest.exists():
            logger.info("Using cached file: %s", dest)
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading %s -> %s", url, dest)
        try:
            import tempfile

            from huggingface_hub import hf_hub_download
            tmp = tempfile.mktemp(suffix=".gguf")
            import urllib.request
            urllib.request.urlretrieve(url, tmp)
            import shutil
            shutil.move(tmp, str(dest))
        except ImportError:
            import urllib.request
            urllib.request.urlretrieve(url, str(dest))
        return dest

    def _resolve_modelscope_url(self, model_id: str) -> tuple[str, str]:
        if model_id.startswith("http"):
            filename = os.path.basename(urlparse(model_id).path)
            return model_id, filename
        parts = model_id.split("/")
        if len(parts) >= 2:
            org = parts[0]
            model = "/".join(parts[1:])
            base = f"https://modelscope.cn/models/{org}/{model}"
            return base, f"{org}--{model}".replace("/", "--") + ".gguf"
        return model_id, model_id + ".gguf"

    def download_model(self, model_id: str) -> ModelInfo:
        url, filename = self._resolve_modelscope_url(model_id)
        cache_path = Path(self.cache_dir) / filename
        if url.startswith("http"):
            local_path = self._download_file(url, cache_path)
        else:
            local_path = Path(url)
            if not local_path.exists():
                raise FileNotFoundError(f"Model file not found: {url}")
        info = self._get_model_info_from_path(str(local_path))
        info.source_id = model_id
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
        info = self.download_model(model_id)
        return str(Path(info.path).resolve())