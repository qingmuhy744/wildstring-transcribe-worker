"""Base protocols and shared chunked runner for transcription engines."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from wildstring_transcribe.chunking import plan_chunks, slice_wav_chunks
from wildstring_transcribe.merge import merge_chunk_segments
from wildstring_transcribe.runtime import WorkerRuntime, reset_peak_vram
from wildstring_transcribe.schemas import (
    ChunkMetric,
    EngineResult,
    JobCancelledError,
    TranscriptSegment,
)

ProgressCallback = Callable[[str, int, int, float], None]
PromptBuilder = Callable[[str | None, list[str] | None], str]


@dataclass(slots=True)
class ChunkTranscriptionOutput:
    """Raw output and metrics from transcribing a single audio chunk."""

    text: str
    segments: list[TranscriptSegment]
    prompt_tokens: int
    generated_tokens: int
    wall_sec: float


@dataclass(slots=True)
class EngineContext:
    """Execution context passed to any TranscriptionEngine."""

    runtime: WorkerRuntime
    work_dir: Path
    source_name: str = "audio.wav"
    hotwords: list[str] = field(default_factory=list)
    prompt: str | None = None
    chunk_target_sec: float | None = None
    overlap_sec: float = 15.0
    started_at: float = field(default_factory=time.monotonic)
    progress_callback: ProgressCallback | None = None
    cancel_event: threading.Event | None = None
    language: str | None = None
    extra_options: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ChunkTranscriber(Protocol):
    """Single-chunk ASR+diarization inference interface."""

    backend_name: str
    model_name: str

    def transcribe_chunk(
        self,
        audio_path: Path,
        *,
        prompt: str,
        max_new_tokens: int,
    ) -> ChunkTranscriptionOutput: ...

    def unload(self) -> None: ...


@runtime_checkable
class TranscriptionEngine(Protocol):
    """Model-agnostic transcription + diarization engine producing global segments."""

    engine_id: str
    model_name: str

    def transcribe(
        self,
        audio_16k_path: Path,
        duration_sec: float,
        context: EngineContext,
    ) -> EngineResult: ...

    def unload(self) -> None: ...


class ChunkedDiarizeEngine:
    """Adapter turning any ChunkTranscriber into a silence-chunked TranscriptionEngine."""

    def __init__(
        self,
        transcriber: ChunkTranscriber,
        *,
        engine_id: str | None = None,
        prompt_builder: PromptBuilder | None = None,
    ):
        self.transcriber = transcriber
        self.engine_id = engine_id or transcriber.backend_name
        self._prompt_builder = prompt_builder

    @property
    def model_name(self) -> str:
        return self.transcriber.model_name

    def transcribe(
        self,
        audio_16k_path: Path,
        duration_sec: float,
        context: EngineContext,
    ) -> EngineResult:
        target = float(
            context.chunk_target_sec
            if context.chunk_target_sec is not None
            else context.runtime.chunk_target_sec
        )
        plan = plan_chunks(
            audio_16k_path,
            duration_sec=duration_sec,
            target_sec=target,
            overlap_sec=context.overlap_sec,
        )
        plan.source = context.source_name
        chunk_wavs = slice_wav_chunks(audio_16k_path, plan, context.work_dir / "chunks")

        if self._prompt_builder is not None:
            full_prompt = self._prompt_builder(context.prompt, context.hotwords)
        else:
            full_prompt = (context.prompt or "").strip()

        total_chunks = len(plan.chunks)
        chunk_segments: dict[int, list[TranscriptSegment]] = {}
        chunk_metrics: list[ChunkMetric] = []

        reset_peak_vram(context.runtime.device)
        for chunk in plan.chunks:
            if context.cancel_event is not None and context.cancel_event.is_set():
                raise JobCancelledError("Transcription job cancelled before chunk inference")
            out = self.transcriber.transcribe_chunk(
                chunk_wavs[chunk.index],
                prompt=full_prompt,
                max_new_tokens=chunk.max_new_tokens,
            )
            chunk_segments[chunk.index] = out.segments
            chunk_metrics.append(
                ChunkMetric(
                    index=chunk.index,
                    duration_sec=chunk.duration,
                    wall_sec=out.wall_sec,
                    prompt_tokens=out.prompt_tokens,
                    generated_tokens=out.generated_tokens,
                    max_new_tokens=chunk.max_new_tokens,
                    segment_count=len(out.segments),
                )
            )
            if context.progress_callback is not None:
                context.progress_callback(
                    "transcribing",
                    chunk.index + 1,
                    total_chunks,
                    time.monotonic() - context.started_at,
                )

        merged_segments = merge_chunk_segments(plan, chunk_segments)
        return EngineResult(
            segments=merged_segments,
            transcription_model=self.transcriber.model_name,
            backend_name=self.engine_id,
            total_chunks=total_chunks,
            chunk_metrics=chunk_metrics,
            chunk_plan=plan,
        )

    def unload(self) -> None:
        self.transcriber.unload()
