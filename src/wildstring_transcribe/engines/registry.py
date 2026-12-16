"""Registry for pluggable transcription and diarization engines."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from wildstring_transcribe import DEFAULT_TRANSCRIPTION_MODEL
from wildstring_transcribe.engines.base import ChunkedDiarizeEngine, TranscriptionEngine
from wildstring_transcribe.engines.moss import MossHFBackend, MossVllmBackend, build_prompt
from wildstring_transcribe.runtime import WorkerRuntime, resolve_model_source


@dataclass(slots=True, frozen=True)
class EngineSpec:
    """Registered transcription engine metadata and factory."""

    engine_id: str
    description: str
    aliases: tuple[str, ...]
    factory: Callable[..., TranscriptionEngine]


_ENGINE_SPECS: dict[str, EngineSpec] = {}
_ENGINE_ALIASES: dict[str, str] = {}


def register_engine(spec: EngineSpec) -> None:
    """Register a transcription engine and its CLI aliases."""
    canonical = spec.engine_id.strip().lower()
    _ENGINE_SPECS[canonical] = spec
    _ENGINE_ALIASES[canonical] = canonical
    for alias in spec.aliases:
        _ENGINE_ALIASES[alias.strip().lower()] = canonical


def resolve_engine_id(name: str) -> str:
    """Resolve a canonical engine ID from an engine name or alias."""
    key = name.strip().lower()
    if key not in _ENGINE_ALIASES:
        supported = ", ".join(sorted(_ENGINE_SPECS))
        raise ValueError(f"Unknown engine {name!r}; supported engines: {supported}")
    return _ENGINE_ALIASES[key]


def list_engines() -> list[dict[str, Any]]:
    """Return metadata for all registered transcription engines."""
    return [
        {
            "id": spec.engine_id,
            "aliases": list(spec.aliases),
            "description": spec.description,
        }
        for spec in _ENGINE_SPECS.values()
    ]


def create_engine(
    name: str,
    *,
    runtime: WorkerRuntime,
    model_source: str | None = None,
    vllm_base_url: str | None = None,
    vllm_model: str | None = None,
    vllm_api_key: str | None = None,
    vllm_timeout: float = 600.0,
    max_length: int = 131072,
    revision: str | None = None,
) -> TranscriptionEngine:
    """Instantiate a registered TranscriptionEngine."""
    canonical = resolve_engine_id(name)
    spec = _ENGINE_SPECS[canonical]
    return spec.factory(
        runtime=runtime,
        model_source=model_source,
        vllm_base_url=vllm_base_url,
        vllm_model=vllm_model,
        vllm_api_key=vllm_api_key,
        vllm_timeout=vllm_timeout,
        max_length=max_length,
        revision=revision,
    )


def _create_moss_hf(
    *,
    runtime: WorkerRuntime,
    model_source: str | None = None,
    max_length: int = 131072,
    revision: str | None = None,
    **_kwargs: Any,
) -> TranscriptionEngine:
    resolved_model = resolve_model_source(
        model_source,
        env_var="WILDSTRING_TRANSCRIBE_MODEL",
        cache_subdir="moss-transcribe-diarize",
        default_repo_id=DEFAULT_TRANSCRIPTION_MODEL,
    )
    backend = MossHFBackend(
        resolved_model,
        runtime,
        max_length=max_length,
        revision=revision,
    )
    return ChunkedDiarizeEngine(
        backend,
        engine_id="moss-hf",
        prompt_builder=build_prompt,
    )


def _create_moss_vllm(
    *,
    model_source: str | None = None,
    vllm_base_url: str | None = None,
    vllm_model: str | None = None,
    vllm_api_key: str | None = None,
    vllm_timeout: float = 600.0,
    **_kwargs: Any,
) -> TranscriptionEngine:
    if not vllm_base_url:
        raise ValueError("--vllm-base-url is required for moss-vllm engine")
    resolved_model = vllm_model or resolve_model_source(
        model_source,
        env_var="WILDSTRING_TRANSCRIBE_MODEL",
        cache_subdir="moss-transcribe-diarize",
        default_repo_id=DEFAULT_TRANSCRIPTION_MODEL,
    )
    backend = MossVllmBackend(
        base_url=vllm_base_url,
        model=resolved_model,
        api_key=vllm_api_key,
        timeout=vllm_timeout,
    )
    return ChunkedDiarizeEngine(
        backend,
        engine_id="moss-vllm",
        prompt_builder=build_prompt,
    )


register_engine(
    EngineSpec(
        engine_id="moss-hf",
        aliases=("hf",),
        description="Local MOSS-Transcribe-Diarize via Hugging Face Transformers (CUDA/MPS/CPU)",
        factory=_create_moss_hf,
    )
)
register_engine(
    EngineSpec(
        engine_id="moss-vllm",
        aliases=("vllm",),
        description="Remote MOSS-Transcribe-Diarize via OpenAI-compatible vLLM API",
        factory=_create_moss_vllm,
    )
)
