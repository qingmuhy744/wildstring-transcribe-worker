"""Pluggable ASR and diarization engine abstractions and registry."""

from __future__ import annotations

from wildstring_transcribe.engines.base import (
    ChunkedDiarizeEngine,
    ChunkTranscriber,
    ChunkTranscriptionOutput,
    EngineContext,
    ProgressCallback,
    TranscriptionEngine,
)
from wildstring_transcribe.engines.moss import (
    DEFAULT_MOSS_PROMPT,
    MossHFBackend,
    MossVllmBackend,
    build_prompt,
)
from wildstring_transcribe.engines.registry import (
    EngineSpec,
    create_engine,
    list_engines,
    register_engine,
)

__all__ = [
    "ChunkTranscriptionOutput",
    "ChunkTranscriber",
    "ChunkedDiarizeEngine",
    "DEFAULT_MOSS_PROMPT",
    "EngineContext",
    "EngineSpec",
    "MossHFBackend",
    "MossVllmBackend",
    "ProgressCallback",
    "TranscriptionEngine",
    "build_prompt",
    "create_engine",
    "list_engines",
    "register_engine",
]
