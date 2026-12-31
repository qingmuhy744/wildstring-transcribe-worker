"""Lazy Qwen3 text embeddings for retrieval queries and documents."""

from __future__ import annotations

import gc
import re
from pathlib import Path
from typing import Any

import numpy as np

from wildstring_transcribe.runtime import (
    WorkerRuntime,
    clear_device_cache,
    resolve_model_source,
    torch_dtype_from_name,
)
from wildstring_transcribe.schemas import TextEmbedItem

DEFAULT_EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_EMBED_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
DEFAULT_QUERY_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)


class TextEmbedder:
    """Encode one batch at a time, keeping the model resident until unload()."""

    embedding_dim = 1024

    def __init__(self, runtime: WorkerRuntime, model: str | None = None):
        self.runtime = runtime
        source = resolve_model_source(
            model,
            env_var="WILDSTRING_EMBED_MODEL",
            cache_subdir="qwen3-embedding-0.6b",
            default_repo_id=DEFAULT_EMBED_MODEL,
        )
        self.model_source = source
        # Only publish full repository IDs, never a worker's local model path.
        is_repo = re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", source) and not Path(source).exists()
        self.model_id = source if is_repo else DEFAULT_EMBED_MODEL
        self._model: Any = None
        self._tokenizer: Any = None
        self._torch: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Text embeddings require the hf extra (uv sync --frozen --extra hf)"
            ) from exc

        dtype = torch_dtype_from_name(self.runtime.dtype, torch_module=torch)
        revision = DEFAULT_EMBED_REVISION if self.model_source == DEFAULT_EMBED_MODEL else None
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_source, revision=revision, padding_side="left"
        )
        model = AutoModel.from_pretrained(self.model_source, revision=revision, dtype=dtype)
        self._model = model.to(self.runtime.device).eval()
        self._tokenizer = tokenizer
        self._torch = torch

    def encode(self, items: list[TextEmbedItem]) -> np.ndarray:
        """Return L2-normalized float32 rows in input order."""
        self._ensure_loaded()
        texts = [
            f"Instruct: {item.instruction or DEFAULT_QUERY_INSTRUCTION}\nQuery:{item.text}"
            if item.purpose == "query"
            else item.text
            for item in items
        ]
        inputs = self._tokenizer(
            texts, padding=True, truncation=True, max_length=8192, return_tensors="pt"
        ).to(self.runtime.device)
        with self._torch.inference_mode():
            # Left padding places every sequence's last valid token in the final column.
            hidden = self._model(**inputs, use_cache=False).last_hidden_state
            vectors = hidden[:, -1].float().cpu().numpy()
        del hidden, inputs
        if self.runtime.device == "mps":
            clear_device_cache(self.runtime.device, torch_module=self._torch)

        if vectors.shape != (len(items), self.embedding_dim):
            raise ValueError(f"Unexpected text embedding shape: {vectors.shape}")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError("Text embeddings must have a finite, positive norm")
        return vectors / norms

    def unload(self) -> None:
        if self._model is None:
            return
        self._model = None
        self._tokenizer = None
        gc.collect()
        clear_device_cache(self.runtime.device, torch_module=self._torch)
