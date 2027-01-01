"""Lazy Hy-MT3 ebook translation with local Transformers or a chat completions server."""

from __future__ import annotations

import gc
import json
import re
import threading
from typing import Any, Protocol, runtime_checkable

import httpx

from wildstring_transcribe.runtime import WorkerRuntime, clear_device_cache, torch_dtype_from_name
from wildstring_transcribe.schemas import JobCancelledError

DEFAULT_TRANSLATION_MODEL = "tencent/Hy-MT3-1.8B"
DEFAULT_TRANSLATION_REVISION = "3e6f986e50bc409f31168973183bf653b236174d"
_PROMPTS = {
    "zh-CN": "将以下英文段落翻译为简体中文。忠实保留原意，人名、书名和专有名词采用通行译法。只输出译文，不要额外解释。",
    "en": (
        "Translate the following text into English. Output only the translation, "
        "without explanations, introductory text or added quotation marks."
    ),
}
_MAX_NEW_TOKENS = 4096


class EbookTranslationTooLong(ValueError):
    """The paragraph and prompt leave no space for a translation."""


@runtime_checkable
class EbookTranslatorBackend(Protocol):
    translation_model_id: str

    def translate(self, text: str, target_lang: str) -> str:
        raise NotImplementedError

    def unload(self) -> None:
        raise NotImplementedError


_THOUGHT = re.compile(r"<(think|thinking|analysis|reasoning)\b[^>]*>.*?</\1\s*>", re.I | re.S)
_INTRO = re.compile(
    r"^(?:(?:好的?|当然(?:可以)?|没问题|sure|of course|certainly|ok(?:ay)?)\s*[，,。.!！]?\s*)?"
    r"(?:\*\*)?(?:"
    r"(?:(?:以下|下面)(?:是|为))?(?:(?:简体)?中文|英文|英语)?(?:翻译(?:结果)?|译文)(?:如下)?"
    r"|(?:here(?:'s|’s| is) (?:the |your )?)?(?:(?:simplified )?chinese |english )?"
    r"(?:translation|translated text)"
    r")(?:\*\*)?\s*[:：](?:\*\*)?\s*",
    re.I,
)
_SIGN_OFF = re.compile(
    r"\n\s*(?:希望(?:这)?(?:能帮到|对)(?:你|您)(?:有帮助)?|(?:I )?hope this helps)[！。!.]?$",
    re.I,
)
_QUOTES = {'"': '"', "'": "'", "“": "”", "‘": "’", "「": "」", "『": "』"}


def _quoted(text: str) -> bool:
    return len(text) >= 2 and _QUOTES.get(text[0]) == text[-1]


def clean_translation(text: str, *, source: str = "") -> str:
    """Remove model wrappers, preserving quoted dialogue and internal line breaks."""
    if not isinstance(text, str) or "\x00" in text:
        raise ValueError("Invalid translation content")
    result = _THOUGHT.sub("", text).strip()
    if re.search(r"</?(?:think|thinking|analysis|reasoning)\b", result, re.I):
        raise ValueError("Incomplete reasoning block in translation")
    source_quoted = _quoted(source.strip())
    while result:
        body = _INTRO.sub("", _SIGN_OFF.sub("", result)).strip()
        if _quoted(body) and (not source_quoted or _quoted(body[1:-1])):
            body = body[1:-1].strip()
        if body == result:
            return body
        result = body
    raise ValueError("Empty translation")


class HyMt3TranslatorBackend:
    """Load Hy-MT3 only on the first local job. Keep the public ID separate from its path."""

    def __init__(
        self,
        runtime: WorkerRuntime,
        model: str = DEFAULT_TRANSLATION_MODEL,
        *,
        base_url: str | None = None,
        model_path: str | None = None,
    ):
        self.runtime = runtime
        self.translation_model_id = model
        self.model_source = model_path or model
        self.cancel_event: threading.Event | None = None
        self._model: Any = None
        self._tokenizer: Any = None
        self._torch: Any = None
        self._endpoint = (base_url or "").rstrip("/")
        if self._endpoint and not self._endpoint.endswith("/chat/completions"):
            if not self._endpoint.endswith("/v1"):
                self._endpoint += "/v1"
            self._endpoint += "/chat/completions"

    def _check_cancelled(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise JobCancelledError("Ebook translation cancelled")

    def translate(self, text: str, target_lang: str) -> str:
        self._check_cancelled()
        messages = [{"role": "user", "content": f"{_PROMPTS[target_lang]}\n\n{text}"}]
        if self._endpoint:
            output = self._chat_completion(messages)
        else:
            output = self._generate(messages)
            if self.runtime.device == "mps":
                clear_device_cache(self.runtime.device, torch_module=self._torch)
        self._check_cancelled()
        return clean_translation(output, source=text)

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Local ebook translation requires the hf extra (uv sync --frozen --extra hf)"
            ) from exc

        dtype = torch_dtype_from_name(self.runtime.dtype, torch_module=torch)
        revision = (
            DEFAULT_TRANSLATION_REVISION if self.model_source == DEFAULT_TRANSLATION_MODEL else None
        )
        tokenizer = AutoTokenizer.from_pretrained(self.model_source, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_source, revision=revision, dtype=dtype
        )
        self._model = model.to(self.runtime.device).eval()
        self._tokenizer = tokenizer
        self._torch = torch

    def _generate(self, messages: list[dict[str, str]]) -> str:
        self._ensure_loaded()
        self._check_cancelled()
        inputs = self._tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(self.runtime.device)
        prompt_length = inputs["input_ids"].shape[-1]
        limit = min(_MAX_NEW_TOKENS, 8192 - prompt_length)
        if limit <= 0:
            raise EbookTranslationTooLong("Ebook text exceeds the local translation token budget")
        event = self.cancel_event
        with self._torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=limit,
                do_sample=True,
                temperature=0.7,
                top_p=0.6,
                top_k=20,
                repetition_penalty=1.05,
                stopping_criteria=[lambda *args, **kwargs: event.is_set()] if event else None,
            )
        generated = output[0][prompt_length:]
        if len(generated) == limit and int(generated[-1]) != self._tokenizer.eos_token_id:
            raise ValueError("Truncated ebook translation")
        return self._tokenizer.decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

    def _chat_completion(self, messages: list[dict[str, str]]) -> str:
        payload = {
            "model": self.translation_model_id,
            "messages": messages,
            "max_tokens": _MAX_NEW_TOKENS,
            "temperature": 0.7,
            "top_p": 0.6,
            "stream": True,
        }
        with httpx.stream("POST", self._endpoint, json=payload, timeout=120.0) as response:
            response.raise_for_status()
            if "text/event-stream" not in response.headers.get("content-type", ""):
                response.read()
                choice = response.json()["choices"][0]
                if choice.get("finish_reason") not in (None, "stop"):
                    raise ValueError("Incomplete ebook translation")
                return choice["message"]["content"]

            parts = []
            for line in response.iter_lines():
                self._check_cancelled()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return "".join(parts)
                choices = json.loads(data)["choices"]
                if not choices:
                    continue
                choice = choices[0]
                parts.append(choice["delta"].get("content") or "")
                if choice.get("finish_reason") == "stop":
                    return "".join(parts)
                if choice.get("finish_reason"):
                    break
        raise ValueError("Incomplete ebook translation")

    def unload(self) -> None:
        if self._model is None:
            return
        self._model = self._tokenizer = None
        gc.collect()
        clear_device_cache(self.runtime.device, torch_module=self._torch)
