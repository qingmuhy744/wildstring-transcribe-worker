"""Backward-compatible re-exports for MOSS transcription backends."""

from __future__ import annotations

from wildstring_transcribe.engines.base import (
    ChunkTranscriber as TranscriberBackend,
)
from wildstring_transcribe.engines.base import (
    ChunkTranscriptionOutput,
)
from wildstring_transcribe.engines.moss import (
    DEFAULT_MOSS_PROMPT,
    MossHFBackend,
    MossVllmBackend,
    build_prompt,
)
from wildstring_transcribe.parser import parse_transcript

__all__ = [
    "ChunkTranscriptionOutput",
    "DEFAULT_MOSS_PROMPT",
    "MossHFBackend",
    "MossVllmBackend",
    "TranscriberBackend",
    "build_prompt",
    "parse_transcript",
]
