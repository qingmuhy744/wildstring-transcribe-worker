"""Tests for chunk anomaly detection, targeted retry, and verified checkpoints."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from wildstring_transcribe.engines.base import (
    ChunkedDiarizeEngine,
    EngineContext,
    detect_chunk_anomaly,
)
from wildstring_transcribe.parser import parse_transcript
from wildstring_transcribe.runtime import WorkerRuntime
from wildstring_transcribe.schemas import TranscriptSegment
from wildstring_transcribe.transcribe import ChunkTranscriptionOutput


def _write_voiced_wav(
    path: Path, duration_sec: float, *, amplitude: float = 0.25, sr: int = 16000
) -> Path:
    t = np.arange(int(duration_sec * sr), dtype=np.float32) / sr
    samples = amplitude * np.sin(2.0 * math.pi * 440.0 * t)
    sf.write(str(path), samples, sr, subtype="PCM_16")
    return path


def _write_silent_wav(path: Path, duration_sec: float, *, sr: int = 16000) -> Path:
    samples = np.zeros(int(duration_sec * sr), dtype=np.float32)
    sf.write(str(path), samples, sr, subtype="PCM_16")
    return path


def test_detect_chunk_anomaly_cases(tmp_path: Path) -> None:
    voiced_16s = _write_voiced_wav(tmp_path / "voiced_16s.wav", 16.0)
    silent_16s = _write_silent_wav(tmp_path / "silent_16s.wav", 16.0)
    voiced_60s = _write_voiced_wav(tmp_path / "voiced_60s.wav", 60.0)

    # Empty output on voiced audio -> anomaly
    assert (
        detect_chunk_anomaly(
            ChunkTranscriptionOutput(
                text="", segments=[], prompt_tokens=10, generated_tokens=0, wall_sec=0.1
            ),
            chunk_duration_sec=16.0,
            max_new_tokens=512,
            wav_path=voiced_16s,
        )
        == "empty_output_on_voiced_chunk"
    )

    # Empty output on pure silence -> NOT an anomaly (do not force hallucinations)
    assert (
        detect_chunk_anomaly(
            ChunkTranscriptionOutput(
                text="", segments=[], prompt_tokens=10, generated_tokens=0, wall_sec=0.1
            ),
            chunk_duration_sec=16.0,
            max_new_tokens=512,
            wav_path=silent_16s,
        )
        is None
    )

    # Token limit reached with >=12s voiced audio still uncovered -> output_truncated
    assert (
        detect_chunk_anomaly(
            ChunkTranscriptionOutput(
                text="[0.1][S01]一直在说[2.0]",
                segments=[TranscriptSegment(0.1, 2.0, "S01", "一直在说")],
                prompt_tokens=10,
                generated_tokens=505,
                wall_sec=0.1,
            ),
            chunk_duration_sec=16.0,
            max_new_tokens=512,
            wav_path=voiced_16s,
        )
        == "output_truncated"
    )

    # Large voiced gap (>=45s gap with >=30s voiced) -> voiced_time_gap
    assert (
        detect_chunk_anomaly(
            ChunkTranscriptionOutput(
                text="[0.1][S01]开头讲了一句[4.0]",
                segments=[TranscriptSegment(0.1, 4.0, "S01", "开头讲了一句")],
                prompt_tokens=10,
                generated_tokens=30,
                wall_sec=0.1,
            ),
            chunk_duration_sec=60.0,
            max_new_tokens=512,
            wav_path=voiced_60s,
        )
        == "voiced_time_gap"
    )


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required",
)
def test_chunk_retry_token_boost_and_half_split(tmp_path: Path) -> None:
    voiced = _write_voiced_wav(tmp_path / "voiced_16s.wav", 16.0)

    # Case 1: output_truncated triggers retry with boosted max_new_tokens
    seen_max_tokens: list[int] = []

    class _TruncatingBackend:
        backend_name = "stub-trunc"
        model_name = "stub-moss"

        def transcribe_chunk(self, _audio_path: Path, *, prompt: str, max_new_tokens: int):
            _ = prompt
            seen_max_tokens.append(max_new_tokens)
            if len(seen_max_tokens) == 1:
                text = "[0.2][S01]截断输出[2.0]"
                return ChunkTranscriptionOutput(
                    text=text,
                    segments=parse_transcript(text),
                    prompt_tokens=10,
                    generated_tokens=max_new_tokens,
                    wall_sec=0.05,
                )
            text = "[0.2][S01]完整输出恢复成功。[15.5]"
            return ChunkTranscriptionOutput(
                text=text,
                segments=parse_transcript(text),
                prompt_tokens=10,
                generated_tokens=40,
                wall_sec=0.05,
            )

        def unload(self) -> None:
            return None

    eng = ChunkedDiarizeEngine(_TruncatingBackend())
    ctx = EngineContext(
        runtime=WorkerRuntime("cpu", "float32", 60.0, "cpu"),
        work_dir=tmp_path / "work_trunc",
        source_name="voiced_16s.wav",
        chunk_target_sec=60.0,
        overlap_sec=2.0,
        max_chunk_retries=2,
    )
    res = eng.transcribe(voiced, 16.0, ctx)
    assert len(seen_max_tokens) == 2
    assert seen_max_tokens[1] > seen_max_tokens[0]
    assert res.chunk_metrics[0].retry_count == 1
    assert res.chunk_metrics[0].anomaly_reason is None
    assert res.segments[0].text == "完整输出恢复成功。"
    assert "chunk_retries" in res.stage_seconds

    # Case 2: empty output on a 44s voiced chunk triggers 2-half split retry
    voiced_44s = _write_voiced_wav(tmp_path / "voiced_44s.wav", 44.0)
    split_calls: list[str] = []

    class _EmptyThenSplitBackend:
        backend_name = "stub-split"
        model_name = "stub-moss"

        def transcribe_chunk(self, audio_path: Path, *, prompt: str, max_new_tokens: int):
            _ = (prompt, max_new_tokens)
            split_calls.append(audio_path.name)
            if len(split_calls) == 1:
                return ChunkTranscriptionOutput(
                    text="",
                    segments=[],
                    prompt_tokens=10,
                    generated_tokens=0,
                    wall_sec=0.02,
                )
            idx = len(split_calls) - 1
            text = f"[0.5][S01]子分片{idx}内容[18.0]"
            return ChunkTranscriptionOutput(
                text=text,
                segments=parse_transcript(text),
                prompt_tokens=10,
                generated_tokens=20,
                wall_sec=0.02,
            )

        def unload(self) -> None:
            return None

    eng2 = ChunkedDiarizeEngine(_EmptyThenSplitBackend())
    ctx2 = EngineContext(
        runtime=WorkerRuntime("cpu", "float32", 60.0, "cpu"),
        work_dir=tmp_path / "work_split",
        source_name="voiced_44s.wav",
        chunk_target_sec=60.0,
        overlap_sec=2.0,
        max_chunk_retries=2,
    )
    res2 = eng2.transcribe(voiced_44s, 44.0, ctx2)
    assert len(split_calls) == 3  # initial + half 0 + half 1
    assert res2.chunk_metrics[0].retry_count == 1
    assert res2.chunk_metrics[0].anomaly_reason is None
    assert len(res2.segments) == 2
    assert res2.segments[0].text == "子分片1内容"
    assert res2.segments[1].text == "子分片2内容"
    assert res2.segments[1].start > 15.0  # offset into second half


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required",
)
def test_checkpoint_save_verified_resume_and_identity_mismatch(tmp_path: Path) -> None:
    wav = _write_voiced_wav(tmp_path / "multi_28s.wav", 28.0)
    ckpt_path = tmp_path / "work" / "checkpoint.json"

    class _AbortOnChunk2Backend:
        backend_name = "stub-ckpt"
        model_name = "stub-moss"

        def __init__(self, *, fail_chunk_name: str | None = None) -> None:
            self.fail_chunk_name = fail_chunk_name
            self.transcribed_files: list[str] = []

        def transcribe_chunk(self, audio_path: Path, *, prompt: str, max_new_tokens: int):
            _ = (prompt, max_new_tokens)
            self.transcribed_files.append(audio_path.name)
            if self.fail_chunk_name and audio_path.name == self.fail_chunk_name:
                raise RuntimeError("simulated mid-job crash")
            text = f"[0.2][S01]来自{audio_path.stem}[7.2]"
            return ChunkTranscriptionOutput(
                text=text,
                segments=parse_transcript(text),
                prompt_tokens=10,
                generated_tokens=20,
                wall_sec=0.02,
            )

        def unload(self) -> None:
            return None

    # Run 1: fail on chunk_02.wav after chunk_00 and chunk_01 succeed
    b1 = _AbortOnChunk2Backend(fail_chunk_name="chunk_02.wav")
    ctx1 = EngineContext(
        runtime=WorkerRuntime("cpu", "float32", 8.0, "cpu"),
        work_dir=tmp_path / "work",
        source_name="multi_28s.wav",
        chunk_target_sec=8.0,
        overlap_sec=1.0,
        job_id="job-ckpt-1",
        audio_sha256="sha-match",
        checkpoint_path=ckpt_path,
        max_chunk_retries=0,
    )
    with pytest.raises(RuntimeError, match="simulated mid-job crash"):
        ChunkedDiarizeEngine(b1).transcribe(wav, 28.0, ctx1)
    assert ckpt_path.is_file()
    saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
    assert len(saved["chunk_segments"]) == 2
    assert saved["job_id"] == "job-ckpt-1"
    assert saved["audio_sha256"] == "sha-match"

    # Run 2: resume with matching identity -> skips chunk_00 & chunk_01!
    b2 = _AbortOnChunk2Backend()
    ctx2 = EngineContext(
        runtime=WorkerRuntime("cpu", "float32", 8.0, "cpu"),
        work_dir=tmp_path / "work",
        source_name="multi_28s.wav",
        chunk_target_sec=8.0,
        overlap_sec=1.0,
        job_id="job-ckpt-1",
        audio_sha256="sha-match",
        checkpoint_path=ckpt_path,
        max_chunk_retries=0,
    )
    res2 = ChunkedDiarizeEngine(b2).transcribe(wav, 28.0, ctx2)
    assert b2.transcribed_files == ["chunk_02.wav", "chunk_03.wav"]
    assert len(res2.chunk_metrics) == 4

    # Run 3: mismatched audio_sha256 ignores stale checkpoint and runs all chunks
    b3 = _AbortOnChunk2Backend()
    ctx3 = EngineContext(
        runtime=WorkerRuntime("cpu", "float32", 8.0, "cpu"),
        work_dir=tmp_path / "work",
        source_name="multi_28s.wav",
        chunk_target_sec=8.0,
        overlap_sec=1.0,
        job_id="job-ckpt-1",
        audio_sha256="sha-DIFFERENT",
        checkpoint_path=ckpt_path,
        max_chunk_retries=0,
    )
    ChunkedDiarizeEngine(b3).transcribe(wav, 28.0, ctx3)
    assert len(b3.transcribed_files) == 4
