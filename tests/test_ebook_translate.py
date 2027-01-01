"""Offline coverage of both Hy-MT3 inference paths."""

import json
import sys
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest

from wildstring_transcribe.ebook_translate import (
    DEFAULT_TRANSLATION_MODEL,
    DEFAULT_TRANSLATION_REVISION,
    EbookTranslationTooLong,
    EbookTranslatorBackend,
    HyMt3TranslatorBackend,
    clean_translation,
)
from wildstring_transcribe.runtime import WorkerRuntime
from wildstring_transcribe.schemas import JobCancelledError

CPU = WorkerRuntime("cpu", "float32", 180, "cpu")


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("  <think>思考\n过程</think>好的，翻译如下：\n“天亮了。” \n", "天亮了。"),
        ("当然可以！以下是简体中文译文：『日出』\n希望对你有帮助！", "日出"),
        ("<THINK>draft</THINK><analysis>notes</analysis>Translation: 'Dawn'", "Dawn"),
        ("Sure! Here's the English translation:\n“Daybreak.”\nI hope this helps!", "Daybreak."),
        ('"**Translation:** Dawn"', "Dawn"),
        ("  他说：“好。”\n她答：“走吧。”  ", "他说：“好。”\n她答：“走吧。”"),
        ("Of course, she knew the answer.", "Of course, she knew the answer."),
    ],
)
def test_clean_translation(raw: str, expected: str) -> None:
    assert clean_translation(raw) == expected


@pytest.mark.parametrize(
    "raw", [" ", "翻译如下：“ ”", "a\x00b", "<think>draft</think>", "<think>..."]
)
def test_reject_invalid_output(raw: str) -> None:
    with pytest.raises(ValueError):
        clean_translation(raw)


def test_preserve_quotes_from_the_book() -> None:
    assert clean_translation('译文："“好。”"', source='"Yes."') == "“好。”"


def test_local_imports_only_at_first_use(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)
    backend = HyMt3TranslatorBackend(CPU)
    assert isinstance(backend, EbookTranslatorBackend)
    assert backend.translation_model_id == DEFAULT_TRANSLATION_MODEL == "tencent/Hy-MT3-1.8B"
    backend.unload()
    with pytest.raises(ImportError, match="--extra hf"):
        backend.translate("天亮了。", "en")


@pytest.fixture
def hf(monkeypatch):
    torch = SimpleNamespace(
        float32="float32",
        bfloat16="bfloat16",
        float16="float16",
        inference_mode=nullcontext,
        cuda=SimpleNamespace(is_available=lambda: True, empty_cache=Mock()),
        mps=SimpleNamespace(empty_cache=Mock()),
    )
    transformers = SimpleNamespace(AutoModelForCausalLM=Mock(), AutoTokenizer=Mock())
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    tokenizer = transformers.AutoTokenizer.from_pretrained.return_value
    tokenizer.apply_chat_template.return_value.to.return_value = {"input_ids": np.array([[1, 2]])}
    tokenizer.decode.return_value = "<think>draft</think>Translation: “Dawn.”"
    model = transformers.AutoModelForCausalLM.from_pretrained.return_value
    model.to.return_value.eval.return_value = model
    model.generate.return_value = [[1, 2, 3, 4]]
    return torch, transformers, tokenizer, model


@pytest.mark.parametrize("device,dtype", [("mps", "float16"), ("cuda:0", "bfloat16")])
def test_hf_inference_and_unload(hf, device, dtype, tmp_path) -> None:
    torch, transformers, tokenizer, model = hf
    backend = HyMt3TranslatorBackend(
        WorkerRuntime(device, dtype, 180, "cpu"), "example/model", model_path=str(tmp_path)
    )
    assert backend.translation_model_id == "example/model"
    load = transformers.AutoModelForCausalLM.from_pretrained
    load.assert_not_called()
    assert backend.translate("黎明。", "en") == "Dawn."
    (message,) = tokenizer.apply_chat_template.call_args.args[0]
    assert message["role"] == "user"
    assert "into English" in message["content"]
    assert message["content"].endswith("\n\n黎明。")
    tokenizer.decode.assert_called_once_with(
        [3, 4], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    model.to.assert_called_once_with(device)
    assert model.generate.call_args.kwargs["max_new_tokens"] == 4096
    tokenizer.decode.return_value = "翻译如下：黎明。"
    assert backend.translate("Dawn.", "zh-CN") == "黎明。"
    assert "简体中文" in tokenizer.apply_chat_template.call_args.args[0][0]["content"]
    load.assert_called_once_with(str(tmp_path), revision=None, dtype=dtype)
    backend.unload()
    backend.unload()
    assert torch.cuda.empty_cache.call_count == (1 if device == "cuda:0" else 0)
    assert torch.mps.empty_cache.call_count == (3 if device == "mps" else 0)
    backend.translate("Dawn.", "zh-CN")
    assert load.call_count == 2


def test_default_weights_and_tokenizer_use_the_same_revision(hf) -> None:
    _, transformers, _, _ = hf
    HyMt3TranslatorBackend(CPU).translate("黎明。", "en")
    for loader in (transformers.AutoModelForCausalLM, transformers.AutoTokenizer):
        kwargs = loader.from_pretrained.call_args.kwargs
        assert kwargs["revision"] == DEFAULT_TRANSLATION_REVISION


def test_hf_cancel_during_generation(hf) -> None:
    _, _, _, model = hf
    backend = HyMt3TranslatorBackend(CPU)
    backend.cancel_event = threading.Event()

    def generate(*, stopping_criteria, **kwargs):
        assert not stopping_criteria[0](None, None)
        backend.cancel_event.set()
        assert stopping_criteria[0](None, None)
        return [[1, 2, 3]]

    model.generate.side_effect = generate
    with pytest.raises(JobCancelledError):
        backend.translate("黎明。", "en")


def test_hf_rejects_truncated_response(hf) -> None:
    _, _, tokenizer, model = hf
    tokenizer.apply_chat_template.return_value.to.return_value = {"input_ids": np.zeros((1, 8191))}
    model.generate.return_value = [[1] * 8192]
    with pytest.raises(ValueError, match="Truncated"):
        HyMt3TranslatorBackend(CPU).translate("长文", "en")
    assert model.generate.call_args.kwargs["max_new_tokens"] == 1


def test_hf_rejects_full_prompt_before_generation(hf) -> None:
    _, _, tokenizer, model = hf
    tokenizer.apply_chat_template.return_value.to.return_value = {"input_ids": np.zeros((1, 8192))}
    with pytest.raises(EbookTranslationTooLong):
        HyMt3TranslatorBackend(CPU).translate("长文", "en")
    model.generate.assert_not_called()


@pytest.fixture
def endpoint(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)
    handler = Mock()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        monkeypatch.setattr(httpx, "stream", client.stream)
        yield (
            HyMt3TranslatorBackend(CPU, "local-gguf", base_url="http://localhost:8080/v1/"),
            handler,
        )


def test_chat_completion(endpoint) -> None:
    backend, handler = endpoint
    handler.return_value = httpx.Response(
        200, json={"choices": [{"message": {"content": "译文：天亮了。"}}]}
    )
    assert backend.translate("Dawn.", "zh-CN") == "天亮了。"
    request = handler.call_args.args[0]
    assert request.method == "POST"
    assert request.url == "http://localhost:8080/v1/chat/completions"
    assert "authorization" not in request.headers
    payload = json.loads(request.content)
    assert payload["model"] == "local-gguf"
    assert payload["stream"] is True
    assert "简体中文" in payload["messages"][0]["content"]
    backend.unload()


def _event(text: str) -> bytes:
    data = {"choices": [{"delta": {"content": text}}]}
    return f"data: {json.dumps(data)}\n\n".encode()


def test_streamed_chat_completion(endpoint) -> None:
    backend, handler = endpoint
    handler.return_value = httpx.Response(
        200,
        headers={"Content-Type": "text/event-stream; charset=utf-8"},
        content=[
            _event("<think>draft"),
            _event("</think> Translation: Dawn."),
            b"data: [DONE]\n\n",
        ],
    )
    assert backend.translate("黎明。", "en") == "Dawn."


def test_cancel_closes_stream_before_more_tokens(endpoint) -> None:
    backend, handler = endpoint
    backend.cancel_event = threading.Event()

    def events():
        yield _event("partial")
        backend.cancel_event.set()
        yield _event("response")
        pytest.fail("stream still being read after cancellation")

    handler.return_value = httpx.Response(
        200, headers={"Content-Type": "text/event-stream"}, content=events()
    )
    with pytest.raises(JobCancelledError):
        backend.translate("黎明。", "en")
    assert handler.return_value.is_closed


def test_reject_stream_that_ends_mid_translation(endpoint) -> None:
    backend, handler = endpoint
    handler.return_value = httpx.Response(
        200, headers={"Content-Type": "text/event-stream"}, content=[_event("partial")]
    )
    with pytest.raises(ValueError, match="Incomplete"):
        backend.translate("黎明。", "en")
