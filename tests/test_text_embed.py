"""Offline tests for Qwen3 text embedding, including lightweight installations."""

from __future__ import annotations

import runpy
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from wildstring_transcribe.runtime import WorkerRuntime
from wildstring_transcribe.schemas import TextEmbedItem
from wildstring_transcribe.text_embed import DEFAULT_EMBED_REVISION, TextEmbedder

CPU = WorkerRuntime("cpu", "float32", 180, "cpu")
MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
LONG_QUERY = " orange" * 8187 + " keep" + " drop" * 8
ITEMS = [
    TextEmbedItem("q1", "橘子", "query"),
    TextEmbedItem("d1", " 文档\x00e\u0301👩‍💻\n", "document", "ignored"),
    TextEmbedItem("q2", LONG_QUERY, "query", "Find fruit"),
]


def test_model_resolution_and_public_id(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("WILDSTRING_TRANSCRIBE_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("WILDSTRING_EMBED_MODEL", raising=False)
    cached = tmp_path / "qwen3-embedding-0.6b"
    cached.mkdir()
    assert TextEmbedder(CPU).model_source == MODEL_ID
    (cached / "config.json").touch()
    local = TextEmbedder(CPU)
    assert local.model_source == str(cached)
    assert local.model_id == MODEL_ID

    monkeypatch.setenv("WILDSTRING_EMBED_MODEL", "example/mirror")
    assert TextEmbedder(CPU).model_id == "example/mirror"
    assert TextEmbedder(CPU, "example/override").model_id == "example/override"
    assert TextEmbedder(CPU, "local").model_id == MODEL_ID
    assert TextEmbedder(CPU, str(tmp_path / "missing")).model_id == MODEL_ID
    monkeypatch.chdir(tmp_path)
    Path("models/local").mkdir(parents=True)
    assert TextEmbedder(CPU, "models/local").model_id == MODEL_ID


@pytest.mark.parametrize("missing", ["torch", "transformers"])
def test_missing_hf_extra_is_only_needed_at_encode(monkeypatch, missing: str) -> None:
    monkeypatch.setitem(sys.modules, "torch", None if missing == "torch" else SimpleNamespace())
    monkeypatch.setitem(sys.modules, "transformers", None)
    # Run the module afresh even when the CLI has imported it during test collection.
    monkeypatch.delitem(sys.modules, "wildstring_transcribe.text_embed")
    module = runpy.run_module("wildstring_transcribe.text_embed")
    embedder = module["TextEmbedder"](CPU, MODEL_ID)
    assert embedder.model_id == MODEL_ID
    assert embedder.embedding_dim == 1024
    embedder.unload()
    with pytest.raises(ImportError, match="--extra hf"):
        embedder.encode(ITEMS)


class _Tensor(np.ndarray):
    def float(self):
        return self.astype(np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


@pytest.fixture
def hf(monkeypatch):
    torch = SimpleNamespace(
        float16="float16",
        bfloat16="bfloat16",
        float32="float32",
        inference_mode=nullcontext,
        cuda=SimpleNamespace(is_available=lambda: True, empty_cache=Mock()),
        mps=SimpleNamespace(empty_cache=Mock()),
    )
    transformers = SimpleNamespace(AutoModel=Mock(), AutoTokenizer=Mock())
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    tokenizer = transformers.AutoTokenizer.from_pretrained.return_value
    mask = np.array([[0, 1, 1], [0, 0, 1], [1, 1, 1]])
    tokenizer.return_value.to.return_value = {"attention_mask": mask}
    model = transformers.AutoModel.from_pretrained.return_value
    model.to.return_value.eval.return_value = model
    hidden = np.zeros((3, 3, 1024), dtype=np.float16).view(_Tensor)
    hidden[:, -1, :2] = [[3, 4], [-4, 3], [0, 1]]
    model.return_value.last_hidden_state = hidden
    return torch, transformers, tokenizer, model


@pytest.mark.parametrize(
    "device,dtype", [("cpu", "float32"), ("cuda:1", "bfloat16"), ("mps", "float16")]
)
def test_encode_batch_and_unload(hf, device: str, dtype: str) -> None:
    torch, transformers, tokenizer, model = hf
    embedder = TextEmbedder(WorkerRuntime(device, dtype, 180, "cpu"), MODEL_ID)
    load_model = transformers.AutoModel.from_pretrained
    load_model.assert_not_called()
    vectors = embedder.encode(ITEMS)
    transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
        MODEL_ID, revision=DEFAULT_EMBED_REVISION, padding_side="left"
    )
    tokenizer.assert_called_once_with(
        [
            "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:橘子",
            " 文档\x00e\u0301👩‍💻\n",
            f"Instruct: Find fruit\nQuery:{LONG_QUERY}",
        ],
        padding=True,
        truncation=True,
        max_length=8192,
        return_tensors="pt",
    )
    tokenizer.return_value.to.assert_called_once_with(device)
    model.to.assert_called_once_with(device)
    model.assert_called_once_with(**tokenizer.return_value.to.return_value, use_cache=False)
    assert vectors.dtype == np.float32
    assert vectors.shape == (3, 1024)
    np.testing.assert_allclose(vectors[:, :2], [[0.6, 0.8], [-0.8, 0.6], [0, 1]])
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1)

    embedder.encode(ITEMS)
    load_model.assert_called_once_with(MODEL_ID, revision=DEFAULT_EMBED_REVISION, dtype=dtype)
    torch.cuda.empty_cache.assert_not_called()
    embedder.unload()
    embedder.unload()
    assert torch.mps.empty_cache.call_count == (3 if device == "mps" else 0)
    assert torch.cuda.empty_cache.call_count == (1 if device.startswith("cuda") else 0)
    embedder.encode(ITEMS)
    assert load_model.call_count == 2


def test_hf_truncates_after_8192_tokens_including_instruction(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    # A local vocabulary makes the boundary deterministic without downloading Qwen.
    vocab = {"<unk>": 0, "<pad>": 1, "orange": 2, "keep": 3, "drop": 4}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>")
    model = Mock()
    model.to.return_value.eval.return_value = model
    model.return_value.last_hidden_state = torch.ones(1, 1, 1024).expand(1, 8192, -1)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", Mock(return_value=tokenizer))
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", Mock(return_value=model))

    TextEmbedder(CPU, MODEL_ID).encode([ITEMS[2]])
    ids = model.call_args.kwargs["input_ids"]
    # Four prompt tokens, 8187 oranges, then exactly one "keep".
    assert ids.shape == (1, 8192)
    assert ids[0, -1].item() == vocab["keep"]


@pytest.mark.parametrize("width,value", [(1024, 0), (1024, np.nan), (256, 1)])
def test_reject_invalid_model_outputs(hf, width: int, value: float) -> None:
    _, _, _, model = hf
    model.return_value.last_hidden_state = np.full((3, 3, width), value).view(_Tensor)
    with pytest.raises(ValueError, match="shape|norm"):
        TextEmbedder(CPU, MODEL_ID).encode(ITEMS)
