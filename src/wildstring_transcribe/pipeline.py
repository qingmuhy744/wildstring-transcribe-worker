"""End-to-end podcast transcription and voiceprint extraction pipeline."""

from __future__ import annotations

import logging
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from wildstring_transcribe import PROTOCOL_VERSION
from wildstring_transcribe.chunking import normalize_to_wav16k
from wildstring_transcribe.engines.base import (
    ChunkedDiarizeEngine,
    ChunkTranscriber,
    EngineContext,
    ProgressCallback,
    TranscriptionEngine,
)
from wildstring_transcribe.engines.moss import build_prompt
from wildstring_transcribe.runtime import WorkerRuntime, get_peak_vram_mib
from wildstring_transcribe.schemas import (
    AudioTruncatedError,
    ClusterEmbedding,
    CompletePayload,
    CueSeed,
    JobCancelledError,
    PipelineMetrics,
    TranscriptSegment,
)
from wildstring_transcribe.voiceprint import (
    VoiceprintBackend,
    detect_cue_candidates,
    extract_cluster_embeddings_from_audio,
    extract_cue_seeds,
    resolve_local_speakers,
)

LOGGER = logging.getLogger(__name__)


def _emit_progress(
    callback: ProgressCallback | None,
    stage: str,
    chunk: int,
    total_chunks: int,
    elapsed_sec: float,
) -> None:
    if callback is not None:
        callback(stage, chunk, total_chunks, elapsed_sec)


def ensure_transcription_engine(
    engine_or_transcriber: TranscriptionEngine | ChunkTranscriber,
) -> TranscriptionEngine:
    """Normalize a TranscriptionEngine or legacy ChunkTranscriber into a TranscriptionEngine."""
    if isinstance(engine_or_transcriber, TranscriptionEngine):
        return engine_or_transcriber
    return ChunkedDiarizeEngine(
        engine_or_transcriber,
        engine_id=engine_or_transcriber.backend_name,
        prompt_builder=build_prompt,
    )


def _check_audio_not_truncated(
    actual_duration_sec: float,
    expected_duration_sec: float | None,
) -> None:
    if expected_duration_sec is None or expected_duration_sec < 20.0:
        return
    if (
        actual_duration_sec < expected_duration_sec * 0.90
        and (expected_duration_sec - actual_duration_sec) > 10.0
    ):
        raise AudioTruncatedError(
            f"Normalized audio appears truncated ({actual_duration_sec:.1f}s vs expected "
            f"{expected_duration_sec:.1f}s)"
        )


def run_transcription_pipeline(
    audio_path: Path,
    transcriber: TranscriptionEngine | ChunkTranscriber,
    runtime: WorkerRuntime,
    *,
    voiceprint_extractor: VoiceprintBackend | None = None,
    hotwords: list[str] | None = None,
    prompt: str | None = None,
    chunk_target_sec: float | None = None,
    overlap_sec: float = 15.0,
    work_dir: Path | None = None,
    keep_temp: bool = False,
    resolve_speakers_locally: bool = True,
    worker_name: str | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    audio_source: str = "local",
    downloaded_bytes: int | None = None,
    audio_sha256: str | None = None,
    expected_duration_sec: float | None = None,
    language: str | None = None,
    extra_options: dict[str, Any] | None = None,
) -> CompletePayload:
    """Run audio normalization, pluggable engine ASR+diarization, and voiceprint extraction."""
    started = time.monotonic()
    auto_temp = work_dir is None
    run_dir = (
        Path(tempfile.mkdtemp(prefix="wildstring-transcribe-"))
        if work_dir is None
        else Path(work_dir)
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    engine = ensure_transcription_engine(transcriber)

    try:
        _emit_progress(progress_callback, "chunking", 0, 0, time.monotonic() - started)
        wav16k, audio_duration_sec = normalize_to_wav16k(
            audio_path,
            run_dir / "audio_16k.wav",
        )
        _check_audio_not_truncated(audio_duration_sec, expected_duration_sec)
        LOGGER.info("Normalized audio to 16 kHz mono WAV (duration=%.1fs)", audio_duration_sec)
        context = EngineContext(
            runtime=runtime,
            work_dir=run_dir,
            source_name=audio_path.name,
            hotwords=list(hotwords or []),
            prompt=prompt,
            chunk_target_sec=chunk_target_sec,
            overlap_sec=overlap_sec,
            started_at=started,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            language=language,
            extra_options=dict(extra_options or {}),
        )
        engine_result = engine.transcribe(wav16k, audio_duration_sec, context)
        merged_segments = engine_result.segments

        cluster_embeddings: dict[str, ClusterEmbedding] = {}
        cue_seeds: list[CueSeed] = []
        speaker_map: dict[str, str] | None = None
        final_segments = merged_segments
        embedding_model_id: str | None = None

        if voiceprint_extractor is not None:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("Transcription job cancelled before voiceprint extraction")
            embedding_model_id = voiceprint_extractor.embedding_model_id
            _emit_progress(
                progress_callback,
                "voiceprint",
                engine_result.total_chunks,
                engine_result.total_chunks,
                time.monotonic() - started,
            )
            vp_started = time.monotonic()
            cluster_embeddings = extract_cluster_embeddings_from_audio(
                wav16k,
                merged_segments,
                voiceprint_extractor,
            )
            cue_candidates = detect_cue_candidates(
                merged_segments,
                known_names=hotwords,
            )
            cue_seeds = extract_cue_seeds(
                wav16k,
                cue_candidates,
                voiceprint_extractor,
            )
            LOGGER.info(
                "Voiceprint extraction finished in %.1fs (model=%s, clusters=%d, cue_seeds=%d)",
                time.monotonic() - vp_started,
                embedding_model_id,
                len(cluster_embeddings),
                len(cue_seeds),
            )
            if resolve_speakers_locally:
                final_segments, speaker_map = resolve_local_speakers(
                    merged_segments,
                    cluster_embeddings,
                    cue_seeds,
                )
        elif resolve_speakers_locally:
            final_segments, speaker_map = resolve_local_speakers(
                merged_segments,
                {},
                [],
            )

        embedding_dim: int | None = None
        if cluster_embeddings:
            first_emb = next(iter(cluster_embeddings.values()))
            embedding_dim = len(first_emb.embedding)
        elif cue_seeds:
            embedding_dim = len(cue_seeds[0].embedding)

        total_elapsed = max(1e-6, time.monotonic() - started)
        metrics = PipelineMetrics(
            audio_duration_sec=audio_duration_sec,
            total_chunks=engine_result.total_chunks,
            elapsed_sec=total_elapsed,
            realtime_factor=round(audio_duration_sec / total_elapsed, 2),
            backend=engine_result.backend_name,
            device=runtime.device,
            dtype=runtime.dtype,
            transcription_model=engine_result.transcription_model,
            embedding_model=embedding_model_id,
            embedding_dim=embedding_dim,
            audio_source=audio_source,
            downloaded_bytes=downloaded_bytes,
            audio_sha256=audio_sha256,
            peak_vram_mib=get_peak_vram_mib(runtime.device),
            chunk_metrics=engine_result.chunk_metrics,
        )

        return CompletePayload(
            protocol_version=PROTOCOL_VERSION,
            job_type="transcribe",
            transcription_model=engine_result.transcription_model,
            embedding_model=embedding_model_id,
            segments=final_segments,
            cluster_embeddings=cluster_embeddings,
            cue_seeds=cue_seeds,
            metrics=metrics,
            worker_name=worker_name,
            speaker_map=speaker_map,
            chunk_plan=engine_result.chunk_plan,
        )
    finally:
        if auto_temp and not keep_temp:
            shutil.rmtree(run_dir, ignore_errors=True)


def run_voiceprint_pipeline(
    audio_path: Path,
    input_segments: list[TranscriptSegment],
    voiceprint_extractor: VoiceprintBackend,
    runtime: WorkerRuntime,
    *,
    hotwords: list[str] | None = None,
    work_dir: Path | None = None,
    keep_temp: bool = False,
    resolve_speakers_locally: bool = False,
    worker_name: str | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    audio_source: str = "local",
    downloaded_bytes: int | None = None,
    audio_sha256: str | None = None,
    expected_duration_sec: float | None = None,
) -> CompletePayload:
    """Run voiceprint-only extraction over pre-transcribed diarized segments."""
    started = time.monotonic()
    auto_temp = work_dir is None
    run_dir = (
        Path(tempfile.mkdtemp(prefix="wildstring-voiceprint-"))
        if work_dir is None
        else Path(work_dir)
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    try:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Voiceprint job cancelled before normalization")
        _emit_progress(progress_callback, "chunking", 0, 1, time.monotonic() - started)
        wav16k, audio_duration_sec = normalize_to_wav16k(
            audio_path,
            run_dir / "audio_16k.wav",
        )
        _check_audio_not_truncated(audio_duration_sec, expected_duration_sec)
        LOGGER.info("Normalized audio to 16 kHz mono WAV (duration=%.1fs)", audio_duration_sec)
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Voiceprint job cancelled before voiceprint extraction")
        _emit_progress(progress_callback, "voiceprint", 1, 1, time.monotonic() - started)

        cluster_embeddings = extract_cluster_embeddings_from_audio(
            wav16k,
            input_segments,
            voiceprint_extractor,
        )
        cue_candidates = detect_cue_candidates(
            input_segments,
            known_names=hotwords,
        )
        cue_seeds = extract_cue_seeds(
            wav16k,
            cue_candidates,
            voiceprint_extractor,
        )

        final_segments = list(input_segments)
        speaker_map: dict[str, str] | None = None
        if resolve_speakers_locally:
            final_segments, speaker_map = resolve_local_speakers(
                input_segments,
                cluster_embeddings,
                cue_seeds,
            )

        embedding_dim: int | None = None
        if cluster_embeddings:
            embedding_dim = len(next(iter(cluster_embeddings.values())).embedding)
        elif cue_seeds:
            embedding_dim = len(cue_seeds[0].embedding)

        total_elapsed = max(1e-6, time.monotonic() - started)
        metrics = PipelineMetrics(
            audio_duration_sec=audio_duration_sec,
            total_chunks=1,
            elapsed_sec=total_elapsed,
            realtime_factor=round(audio_duration_sec / total_elapsed, 2),
            backend=voiceprint_extractor.embedder_id,
            device=runtime.voiceprint_device,
            dtype="float32",
            transcription_model=None,
            embedding_model=voiceprint_extractor.embedding_model_id,
            embedding_dim=embedding_dim,
            audio_source=audio_source,
            downloaded_bytes=downloaded_bytes,
            audio_sha256=audio_sha256,
            peak_vram_mib=None,
            chunk_metrics=[],
        )

        return CompletePayload(
            protocol_version=PROTOCOL_VERSION,
            job_type="voiceprint_only",
            transcription_model=None,
            embedding_model=voiceprint_extractor.embedding_model_id,
            segments=final_segments,
            cluster_embeddings=cluster_embeddings,
            cue_seeds=cue_seeds,
            metrics=metrics,
            worker_name=worker_name,
            speaker_map=speaker_map,
            chunk_plan=None,
        )
    finally:
        if auto_temp and not keep_temp:
            shutil.rmtree(run_dir, ignore_errors=True)
