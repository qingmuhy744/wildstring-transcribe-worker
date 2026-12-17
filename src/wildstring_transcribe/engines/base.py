"""Base protocols and shared chunked runner for transcription engines."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import soundfile as sf

from wildstring_transcribe.chunking import plan_chunks, slice_wav_chunks
from wildstring_transcribe.merge import merge_chunk_segments
from wildstring_transcribe.runtime import WorkerRuntime, reset_peak_vram
from wildstring_transcribe.schemas import (
    ChunkMetric,
    ChunkPlan,
    EngineResult,
    JobCancelledError,
    TranscriptSegment,
)

LOGGER = logging.getLogger(__name__)
ProgressCallback = Callable[[str, int, int, float], None]
PromptBuilder = Callable[[str | None, list[str] | None], str]
ChunkBoundaryCallback = Callable[[int, int], None]


def _format_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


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
    job_id: str | None = None
    audio_sha256: str | None = None
    checkpoint_path: Path | None = None
    max_chunk_retries: int = 2
    on_chunk_boundary: ChunkBoundaryCallback | None = None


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
    ) -> ChunkTranscriptionOutput:
        raise NotImplementedError

    def unload(self) -> None:
        raise NotImplementedError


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
    ) -> EngineResult:
        raise NotImplementedError

    def unload(self) -> None:
        raise NotImplementedError


def _analyze_voiced_regions(
    wav_path: Path,
    *,
    frame_ms: int = 50,
    abs_floor_rms: float = 0.008,
) -> tuple[float, float, np.ndarray, float]:
    """Compute voiced speech duration, last voiced timestamp, and per-frame mask from WAV."""
    try:
        audio, sr = sf.read(str(wav_path), dtype="float32")
    except Exception:
        return 0.0, 0.0, np.zeros(0, dtype=bool), frame_ms / 1000.0
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1, dtype=np.float32)
    if len(audio) == 0 or sr <= 0:
        return 0.0, 0.0, np.zeros(0, dtype=bool), frame_ms / 1000.0

    frame_sec = frame_ms / 1000.0
    frame_samples = max(1, int(sr * frame_sec))
    n_frames = len(audio) // frame_samples
    if n_frames <= 0:
        rms_val = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
        voiced = rms_val >= abs_floor_rms
        dur = len(audio) / float(sr)
        return (dur if voiced else 0.0), (dur if voiced else 0.0), np.array([voiced]), frame_sec

    trimmed = audio[: n_frames * frame_samples].reshape(n_frames, frame_samples)
    rms = np.sqrt(np.mean(trimmed.astype(np.float64) ** 2, axis=1))
    ref = float(np.percentile(rms, 90))
    thresh = max(abs_floor_rms, 0.15 * ref)
    mask = rms >= thresh
    total_voiced = float(np.sum(mask) * frame_sec)
    voiced_idxs = np.flatnonzero(mask)
    last_voiced = float((voiced_idxs[-1] + 1) * frame_sec) if len(voiced_idxs) else 0.0
    return total_voiced, last_voiced, mask, frame_sec


def _voiced_sec_in_interval(
    mask: np.ndarray,
    frame_sec: float,
    start_sec: float,
    end_sec: float,
) -> float:
    if len(mask) == 0 or end_sec <= start_sec:
        return 0.0
    i0 = max(0, int(start_sec / frame_sec))
    i1 = min(len(mask), int(end_sec / frame_sec))
    if i1 <= i0:
        return 0.0
    return float(np.sum(mask[i0:i1]) * frame_sec)


def detect_chunk_anomaly(
    out: ChunkTranscriptionOutput,
    *,
    chunk_duration_sec: float,
    max_new_tokens: int,
    wav_path: Path,
) -> str | None:
    """Detect empty output, token truncation, or long voiced time gaps without forcing silence."""
    total_voiced, last_voiced, mask, frame_sec = _analyze_voiced_regions(wav_path)
    if total_voiced < 3.0:
        # Silent / pure-music chunk: never force hallucinated transcript text.
        return None

    if not out.segments:
        if total_voiced >= 8.0:
            return "empty_output_on_voiced_chunk"
        return None

    sorted_segs = sorted(out.segments, key=lambda s: (s.start, s.end))
    last_seg_end = max(s.end for s in sorted_segs)

    if (
        max_new_tokens > 0
        and out.generated_tokens >= int(max_new_tokens * 0.98)
        and (last_voiced - last_seg_end) >= 12.0
    ):
        return "output_truncated"

    # Check leading, interior, and trailing gaps for long unaligned voiced speech (>=45s voiced).
    boundaries: list[tuple[float, float]] = [(0.0, sorted_segs[0].start)]
    cursor = sorted_segs[0].end
    for seg in sorted_segs[1:]:
        if seg.start > cursor:
            boundaries.append((cursor, seg.start))
        cursor = max(cursor, seg.end)
    if chunk_duration_sec > cursor:
        boundaries.append((cursor, chunk_duration_sec))

    for g_start, g_end in boundaries:
        if (g_end - g_start) >= 45.0:
            voiced_gap = _voiced_sec_in_interval(mask, frame_sec, g_start, g_end)
            if voiced_gap >= 30.0:
                return "voiced_time_gap"
    return None


def _split_wav_for_retry(
    wav_path: Path,
    out_dir: Path,
    *,
    overlap_sec: float = 5.0,
) -> list[tuple[Path, float]]:
    """Split a problematic WAV chunk into two slightly overlapping halves for targeted retry."""
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1, dtype=np.float32)
    total = len(audio)
    mid = total // 2
    ov = min(mid // 2, int(overlap_sec * sr))
    out_dir.mkdir(parents=True, exist_ok=True)
    p0 = out_dir / f"{wav_path.stem}_retry_0.wav"
    p1 = out_dir / f"{wav_path.stem}_retry_1.wav"
    start1 = max(0, mid - ov)
    sf.write(str(p0), audio[: min(total, mid + ov)], sr, subtype="PCM_16")
    sf.write(str(p1), audio[start1:], sr, subtype="PCM_16")
    return [(p0, 0.0), (p1, start1 / float(sr))]


def _plan_fingerprint(plan: ChunkPlan) -> str:
    canonical = json.dumps(plan.to_dict(), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_checkpoint(
    path: Path | None,
    *,
    job_id: str | None,
    audio_sha256: str | None,
    transcription_model: str,
    plan_digest: str,
) -> tuple[dict[int, list[TranscriptSegment]], dict[int, ChunkMetric]]:
    if path is None or not path.is_file():
        return {}, {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}, {}
    if not isinstance(raw, dict):
        return {}, {}
    if (
        raw.get("job_id") != job_id
        or raw.get("audio_sha256") != audio_sha256
        or raw.get("transcription_model") != transcription_model
        or raw.get("plan_digest") != plan_digest
    ):
        LOGGER.warning("Ignoring stale checkpoint %s due to identity mismatch", path)
        return {}, {}

    segs_by_idx: dict[int, list[TranscriptSegment]] = {}
    metrics_by_idx: dict[int, ChunkMetric] = {}
    for key, rows in (raw.get("chunk_segments") or {}).items():
        idx = int(key)
        segs_by_idx[idx] = [TranscriptSegment.from_dict(r) for r in rows]
    for key, m_raw in (raw.get("chunk_metrics") or {}).items():
        idx = int(key)
        metrics_by_idx[idx] = ChunkMetric.from_dict(m_raw)
    return segs_by_idx, metrics_by_idx


def _save_checkpoint(
    path: Path | None,
    *,
    job_id: str | None,
    audio_sha256: str | None,
    transcription_model: str,
    plan_digest: str,
    chunk_segments: dict[int, list[TranscriptSegment]],
    chunk_metrics: dict[int, ChunkMetric],
) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "job_id": job_id,
        "audio_sha256": audio_sha256,
        "transcription_model": transcription_model,
        "plan_digest": plan_digest,
        "chunk_segments": {
            str(idx): [s.to_protocol_dict() for s in segs] for idx, segs in chunk_segments.items()
        },
        "chunk_metrics": {str(idx): m.to_dict() for idx, m in chunk_metrics.items()},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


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

    def _run_chunk_with_retries(
        self,
        chunk_wav: Path,
        *,
        chunk_index: int,
        chunk_duration: float,
        prompt: str,
        max_new_tokens: int,
        max_retries: int,
        work_dir: Path,
        cancel_event: threading.Event | None,
    ) -> tuple[ChunkTranscriptionOutput, int, str | None, float]:
        out = self.transcriber.transcribe_chunk(
            chunk_wav,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
        )
        anomaly = detect_chunk_anomaly(
            out,
            chunk_duration_sec=chunk_duration,
            max_new_tokens=max_new_tokens,
            wav_path=chunk_wav,
        )
        if anomaly is None or max_retries <= 0:
            return out, 0, anomaly, 0.0

        best_out = out
        best_anomaly: str | None = anomaly
        retries_done = 0
        retry_wall = 0.0

        for attempt in range(1, max_retries + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("Transcription job cancelled before chunk retry")
            retries_done += 1
            t_retry = time.monotonic()
            LOGGER.warning(
                "Chunk %d anomaly (%s); targeted retry %d/%d",
                chunk_index + 1,
                best_anomaly,
                attempt,
                max_retries,
            )
            if best_anomaly == "output_truncated" and attempt == 1:
                boosted = min(8192, max(max_new_tokens + 1024, int(max_new_tokens * 1.5)))
                cand = self.transcriber.transcribe_chunk(
                    chunk_wav,
                    prompt=prompt,
                    max_new_tokens=boosted,
                )
            elif chunk_duration >= 30.0:
                sub_dir = work_dir / "chunk_retries"
                halves = _split_wav_for_retry(chunk_wav, sub_dir)
                combined_segs: list[TranscriptSegment] = []
                combined_texts: list[str] = []
                p_toks = 0
                g_toks = 0
                w_sec = 0.0
                for sub_wav, offset_sec in halves:
                    sub_out = self.transcriber.transcribe_chunk(
                        sub_wav,
                        prompt=prompt,
                        max_new_tokens=max_new_tokens,
                    )
                    p_toks += sub_out.prompt_tokens
                    g_toks += sub_out.generated_tokens
                    w_sec += sub_out.wall_sec
                    combined_texts.append(sub_out.text)
                    for seg in sub_out.segments:
                        combined_segs.append(
                            TranscriptSegment(
                                start=round(seg.start + offset_sec, 3),
                                end=round(seg.end + offset_sec, 3),
                                speaker=seg.speaker,
                                text=seg.text,
                                chunk=seg.chunk,
                                cluster_id=seg.cluster_id,
                                confidence=seg.confidence,
                            )
                        )
                combined_segs.sort(key=lambda s: (s.start, s.end))
                cand = ChunkTranscriptionOutput(
                    text="\n".join(t for t in combined_texts if t),
                    segments=combined_segs,
                    prompt_tokens=p_toks,
                    generated_tokens=g_toks,
                    wall_sec=w_sec,
                )
            else:
                cand = self.transcriber.transcribe_chunk(
                    chunk_wav,
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                )
            retry_wall += time.monotonic() - t_retry

            cand_anomaly = detect_chunk_anomaly(
                cand,
                chunk_duration_sec=chunk_duration,
                max_new_tokens=max_new_tokens,
                wav_path=chunk_wav,
            )
            if cand_anomaly is None:
                best_out = cand
                best_anomaly = None
                break
            if len(cand.segments) > len(best_out.segments):
                best_out = cand
                best_anomaly = cand_anomaly

        return best_out, retries_done, best_anomaly, retry_wall

    def transcribe(
        self,
        audio_16k_path: Path,
        duration_sec: float,
        context: EngineContext,
    ) -> EngineResult:
        plan_started = time.monotonic()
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
        plan_sec = time.monotonic() - plan_started

        if self._prompt_builder is not None:
            full_prompt = self._prompt_builder(context.prompt, context.hotwords)
        else:
            full_prompt = (context.prompt or "").strip()

        total_chunks = len(plan.chunks)
        plan_digest = _plan_fingerprint(plan)
        chunk_segments, restored_metrics = _load_checkpoint(
            context.checkpoint_path,
            job_id=context.job_id,
            audio_sha256=context.audio_sha256,
            transcription_model=self.transcriber.model_name,
            plan_digest=plan_digest,
        )
        if chunk_segments:
            LOGGER.info(
                "Resumed %d/%d chunk(s) from checkpoint %s",
                len(chunk_segments),
                total_chunks,
                context.checkpoint_path,
            )
        else:
            LOGGER.info(
                "Planned %d chunk(s) for %s audio (target=%.0fs, overlap=%.0fs)",
                total_chunks,
                _format_mmss(duration_sec),
                target,
                context.overlap_sec,
            )

        if context.progress_callback is not None:
            context.progress_callback(
                "transcribing",
                len(chunk_segments),
                total_chunks,
                time.monotonic() - context.started_at,
            )
        chunk_metrics_by_idx: dict[int, ChunkMetric] = dict(restored_metrics)
        inference_sec = 0.0
        retry_sec = 0.0
        model_load_sec = 0.0

        reset_peak_vram(context.runtime.device)
        for chunk in plan.chunks:
            done_idx = chunk.index + 1
            if chunk.index in chunk_segments and chunk.index in chunk_metrics_by_idx:
                continue
            if context.cancel_event is not None and context.cancel_event.is_set():
                raise JobCancelledError("Transcription job cancelled before chunk inference")
            LOGGER.info(
                "Chunk %d/%d starting (%s-%s, %.1fs)...",
                done_idx,
                total_chunks,
                _format_mmss(chunk.start),
                _format_mmss(chunk.start + chunk.duration),
                chunk.duration,
            )
            was_loaded = bool(getattr(self.transcriber, "is_loaded", True))
            t_chunk = time.monotonic()
            out, retries_done, residual_anomaly, this_retry_sec = self._run_chunk_with_retries(
                chunk_wavs[chunk.index],
                chunk_index=chunk.index,
                chunk_duration=chunk.duration,
                prompt=full_prompt,
                max_new_tokens=chunk.max_new_tokens,
                max_retries=max(0, int(context.max_chunk_retries)),
                work_dir=context.work_dir,
                cancel_event=context.cancel_event,
            )
            wall_chunk = time.monotonic() - t_chunk
            if not was_loaded and hasattr(self.transcriber, "last_load_sec"):
                load_dt = float(self.transcriber.last_load_sec or 0.0)
                model_load_sec += load_dt
                inference_sec += max(0.0, wall_chunk - load_dt - this_retry_sec)
            else:
                inference_sec += max(0.0, wall_chunk - this_retry_sec)
            retry_sec += this_retry_sec

            chunk_segments[chunk.index] = out.segments
            chunk_metrics_by_idx[chunk.index] = ChunkMetric(
                index=chunk.index,
                duration_sec=chunk.duration,
                wall_sec=out.wall_sec,
                prompt_tokens=out.prompt_tokens,
                generated_tokens=out.generated_tokens,
                max_new_tokens=chunk.max_new_tokens,
                segment_count=len(out.segments),
                retry_count=retries_done,
                anomaly_reason=residual_anomaly,
            )
            _save_checkpoint(
                context.checkpoint_path,
                job_id=context.job_id,
                audio_sha256=context.audio_sha256,
                transcription_model=self.transcriber.model_name,
                plan_digest=plan_digest,
                chunk_segments=chunk_segments,
                chunk_metrics=chunk_metrics_by_idx,
            )

            elapsed = time.monotonic() - context.started_at
            completed_metrics = list(chunk_metrics_by_idx.values())
            remaining = total_chunks - done_idx
            eta_suffix = ""
            if remaining > 0 and completed_metrics:
                avg_wall = sum(m.wall_sec for m in completed_metrics) / len(completed_metrics)
                eta_suffix = f", eta~{_format_mmss(avg_wall * remaining)}"
            LOGGER.info(
                "Chunk %d/%d finished in %.1fs (audio=%.1fs, segments=%d, tokens=%d, retries=%d, elapsed=%s%s)",
                done_idx,
                total_chunks,
                out.wall_sec,
                chunk.duration,
                len(out.segments),
                out.generated_tokens,
                retries_done,
                _format_mmss(elapsed),
                eta_suffix,
            )
            if context.progress_callback is not None:
                context.progress_callback(
                    "transcribing",
                    done_idx,
                    total_chunks,
                    elapsed,
                )
            if context.on_chunk_boundary is not None and done_idx < total_chunks:
                context.on_chunk_boundary(done_idx, total_chunks)

        ordered_metrics = [
            chunk_metrics_by_idx[c.index] for c in plan.chunks if c.index in chunk_metrics_by_idx
        ]
        merged_segments = merge_chunk_segments(plan, chunk_segments)
        return EngineResult(
            segments=merged_segments,
            transcription_model=self.transcriber.model_name,
            backend_name=self.engine_id,
            total_chunks=total_chunks,
            chunk_metrics=ordered_metrics,
            chunk_plan=plan,
            stage_seconds={
                "chunk_plan": round(plan_sec, 3),
                "model_load": round(model_load_sec, 3),
                "inference": round(inference_sec, 3),
                "chunk_retries": round(retry_sec, 3),
            },
        )

    def unload(self) -> None:
        self.transcriber.unload()
