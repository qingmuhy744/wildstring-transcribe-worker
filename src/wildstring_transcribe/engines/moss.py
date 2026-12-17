"""MOSS-Transcribe-Diarize backends (Hugging Face Transformers & OpenAI-compatible vLLM)."""

from __future__ import annotations

import contextlib
import copy
import gc
import importlib.util
import io
import json
import logging
import time
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from wildstring_transcribe.engines.base import ChunkTranscriptionOutput
from wildstring_transcribe.parser import parse_transcript
from wildstring_transcribe.runtime import (
    WorkerRuntime,
    clear_device_cache,
    torch_dtype_from_name,
)

LOGGER = logging.getLogger(__name__)

# Upstream OpenMOSS-Team/MOSS-Transcribe-Diarize remote model code still defines
# `feature_extractor_class = "AutoFeatureExtractor"` and forwards `past_key_values`
# alongside `cache` under transformers 5.x. Filter only those two harmless notices.
_UPSTREAM_TRANSFORMERS_LOG_SNIPPETS = (
    "MossTranscribeDiarizeProcessor",
    "`past_key_values`/`cache_params` are deprecated",
)


class _MossUpstreamDeprecationFilter(logging.Filter):
    """Drop known harmless upstream MOSS remote-code deprecation logs under transformers 5.x."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not any(snippet in message for snippet in _UPSTREAM_TRANSFORMERS_LOG_SNIPPETS)


def _install_transformers_log_filter() -> None:
    logger = logging.getLogger("transformers")
    if not any(isinstance(f, _MossUpstreamDeprecationFilter) for f in logger.filters):
        logger.addFilter(_MossUpstreamDeprecationFilter())


@contextlib.contextmanager
def _suppress_moss_upstream_warnings() -> Iterator[None]:
    _install_transformers_log_filter()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Both `past_key_values` and `cache` are set.*",
            category=FutureWarning,
        )
        yield


DEFAULT_MOSS_PROMPT = (
    "请将音频转写为文本，每一段需以起始时间戳和说话人编号"
    "（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，"
    "并在段末标注结束时间戳，以清晰标明该段语音范围。"
)


def build_prompt(
    base_prompt: str | None = None,
    hotwords: list[str] | None = None,
    *,
    max_hotwords: int = 80,
) -> str:
    """Build the MOSS transcription prompt with optional deduplicated hotwords."""
    base = (base_prompt or "").strip() or DEFAULT_MOSS_PROMPT
    if not hotwords:
        return base

    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in hotwords:
        word = str(raw).strip()
        if not word or word in seen:
            continue
        seen.add(word)
        cleaned.append(word)
        if len(cleaned) >= max_hotwords:
            break

    if not cleaned:
        return base
    return f"{base}\n热词提示：{'、'.join(cleaned)}"


def _attention_candidates(device: Any) -> tuple[str, ...]:
    if device.type == "cuda" and importlib.util.find_spec("flash_attn") is not None:
        return ("flash_attention_2", "sdpa", "eager")
    return ("sdpa", "eager")


def _load_audio_waveform(audio_path: Path, sampling_rate: int) -> np.ndarray:
    try:
        audio, sr = sf.read(str(audio_path), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=-1, dtype=np.float32)
        if sr == sampling_rate:
            return np.ascontiguousarray(audio, dtype=np.float32)
    except (OSError, RuntimeError, ValueError):
        # Fallback to transformers.audio_utils.load_audio when soundfile cannot decode or resample.
        LOGGER.debug(
            "soundfile fast-path unavailable for %s; falling back to transformers loader",
            audio_path,
        )

    from transformers.audio_utils import load_audio

    return load_audio(str(audio_path), sampling_rate=sampling_rate)


class MossHFBackend:
    """Local Hugging Face Transformers backend supporting CUDA, MPS, and CPU."""

    backend_name = "hf"

    def __init__(
        self,
        model_source: str,
        runtime: WorkerRuntime,
        *,
        max_length: int = 131072,
        revision: str | None = None,
    ):
        self.model_name = str(model_source)
        self.runtime = runtime
        self.max_length = int(max_length)
        self.revision = revision
        self._model: Any = None
        self._processor: Any = None
        self._torch: Any = None
        self._torch_device: Any = None
        self._torch_dtype: Any = None
        self.last_load_sec: float = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def _ensure_loaded(self) -> None:
        if self.is_loaded:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        torch_device = torch.device(self.runtime.device)
        torch_dtype = torch_dtype_from_name(self.runtime.dtype, torch_module=torch)
        if torch_device.type == "cpu":
            torch_dtype = torch.float32

        load_started = time.monotonic()
        candidates = _attention_candidates(torch_device)
        model = None
        chosen_attn = candidates[-1]
        with _suppress_moss_upstream_warnings():
            for attn_impl in candidates:
                try:
                    model = AutoModelForCausalLM.from_pretrained(
                        self.model_name,
                        revision=self.revision,
                        trust_remote_code=True,
                        dtype="auto",
                        attn_implementation=attn_impl,
                    )
                    chosen_attn = attn_impl
                    if attn_impl == "eager":
                        LOGGER.warning(
                            "Loaded MOSS model with eager attention; SDPA/flash-attn recommended."
                        )
                    break
                except Exception:
                    if attn_impl == candidates[-1]:
                        raise
                    LOGGER.warning(
                        "attn_implementation=%s failed, trying fallback",
                        attn_impl,
                        exc_info=True,
                    )

            try:
                processor = AutoProcessor.from_pretrained(
                    self.model_name,
                    revision=self.revision,
                    trust_remote_code=True,
                    fix_mistral_regex=True,
                )
            except TypeError:
                processor = AutoProcessor.from_pretrained(
                    self.model_name,
                    revision=self.revision,
                    trust_remote_code=True,
                )

        self._model = model.to(dtype=torch_dtype).to(torch_device).eval()
        self._processor = processor
        self._torch = torch
        self._torch_device = torch_device
        self._torch_dtype = torch_dtype
        self.last_load_sec = time.monotonic() - load_started
        LOGGER.info(
            "Loaded MOSS model %s on %s (%s, attn=%s) in %.1fs",
            self.model_name,
            torch_device,
            self.runtime.dtype,
            chosen_attn,
            self.last_load_sec,
        )

    def transcribe_chunk(
        self,
        audio_path: Path,
        *,
        prompt: str,
        max_new_tokens: int,
    ) -> ChunkTranscriptionOutput:
        self._ensure_loaded()
        torch = self._torch
        device = self._torch_device
        dtype = self._torch_dtype
        processor = self._processor
        model = self._model

        started = time.monotonic()
        sampling_rate = int(processor.feature_extractor.sampling_rate)
        waveform = _load_audio_waveform(audio_path, sampling_rate=sampling_rate)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": str(audio_path)},
                    {"type": "text", "text": prompt.strip() or DEFAULT_MOSS_PROMPT},
                ],
            }
        ]
        chat_text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        audio_kwargs = {"device": str(device)} if device.type == "cuda" else {}
        use_cuda_amp = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)

        inputs = None
        outputs = None
        generated_ids = None
        try:
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=dtype)
                if use_cuda_amp
                else contextlib.nullcontext()
            )
            with torch.inference_mode(), amp_ctx:
                inputs = processor(
                    text=chat_text,
                    audio=[waveform],
                    max_length=self.max_length,
                    audio_kwargs=audio_kwargs,
                    return_tensors="pt",
                ).to(device)

                prompt_len = int(inputs["attention_mask"][0].sum().item())
                generation_config = copy.deepcopy(model.generation_config)
                generation_config.max_new_tokens = int(max_new_tokens)
                generation_config.do_sample = False

                with _suppress_moss_upstream_warnings():
                    outputs = model.generate(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        input_features=inputs["input_features"],
                        audio_feature_lengths=inputs["audio_feature_lengths"],
                        audio_chunk_mapping=inputs["audio_chunk_mapping"],
                        generation_config=generation_config,
                    )

            generated_ids = outputs[0][prompt_len:]
            generated_tokens = int(generated_ids.numel())
            text = processor.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        finally:
            del inputs, outputs, generated_ids
            clear_device_cache(self.runtime.device, torch_module=torch)

        segments = parse_transcript(text)
        return ChunkTranscriptionOutput(
            text=text,
            segments=segments,
            prompt_tokens=prompt_len,
            generated_tokens=generated_tokens,
            wall_sec=time.monotonic() - started,
        )

    def unload(self) -> None:
        torch = self._torch
        self._model = None
        self._processor = None
        self._torch_device = None
        self._torch_dtype = None
        gc.collect()
        clear_device_cache(self.runtime.device, torch_module=torch)


class MossVllmBackend:
    """OpenAI-compatible remote vLLM audio transcription backend."""

    backend_name = "vllm"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 600.0,
        client: Any = None,
    ):
        import httpx

        self._httpx = httpx
        self.base_url = base_url.rstrip("/")
        self.model_name = model
        self.api_key = api_key or "EMPTY"
        self.timeout = float(timeout)
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(timeout=self.timeout)

    def _transcriptions_url(self) -> str:
        if self.base_url.endswith("/audio/transcriptions"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/audio/transcriptions"
        return f"{self.base_url}/v1/audio/transcriptions"

    def transcribe_chunk(
        self,
        audio_path: Path,
        *,
        prompt: str,
        max_new_tokens: int,
    ) -> ChunkTranscriptionOutput:
        started = time.monotonic()
        wav_bytes = _audio_path_to_wav_bytes(audio_path)
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        data = {
            "model": self.model_name,
            "prompt": prompt.strip() or DEFAULT_MOSS_PROMPT,
            "response_format": "json",
            "max_completion_tokens": str(int(max_new_tokens)),
            "temperature": "0.0",
        }
        files = {"file": ("audio.wav", wav_bytes, "audio/wav")}
        resp = self._client.post(
            self._transcriptions_url(),
            data=data,
            files=files,
            headers=headers,
            timeout=self.timeout,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"vLLM request failed with HTTP {resp.status_code}: {resp.text}")

        content_type = resp.headers.get("Content-Type", "")
        if "text/event-stream" in content_type:
            parsed = _parse_sse_response(resp.text)
        else:
            try:
                parsed = resp.json()
            except ValueError:
                parsed = {"text": resp.text}

        text = str(parsed.get("text") or "").strip()
        usage = parsed.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        generated_tokens = int(usage.get("completion_tokens") or 0)
        segments = parse_transcript(text)
        return ChunkTranscriptionOutput(
            text=text,
            segments=segments,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            wall_sec=time.monotonic() - started,
        )

    def unload(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None


def _audio_path_to_wav_bytes(audio_path: Path) -> bytes:
    if audio_path.suffix.lower() == ".wav":
        info = sf.info(str(audio_path))
        if info.samplerate == 16000 and info.channels == 1:
            return audio_path.read_bytes()

    audio, sr = sf.read(str(audio_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1, dtype=np.float32)
    if sr != 16000:
        from transformers.audio_utils import load_audio

        audio = load_audio(str(audio_path), sampling_rate=16000)
    buf = io.BytesIO()
    sf.write(buf, audio, 16000, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _parse_sse_response(body: str) -> dict[str, Any]:
    parts: list[str] = []
    usage: dict[str, int] = {}
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        payload = line.removeprefix("data:").strip()
        if not payload or payload == "[DONE]":
            continue
        chunk = json.loads(payload)
        chunk_usage = chunk.get("usage")
        if isinstance(chunk_usage, dict):
            if isinstance(chunk_usage.get("prompt_tokens"), int):
                usage["prompt_tokens"] = chunk_usage["prompt_tokens"]
            if isinstance(chunk_usage.get("completion_tokens"), int):
                usage["completion_tokens"] = chunk_usage["completion_tokens"]
        for choice in chunk.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") or {}
            content = delta.get("content") if isinstance(delta, dict) else None
            if isinstance(content, str) and content:
                parts.append(content)
    return {"text": "".join(parts), "usage": usage}
