"""Tests for pure-Python audio normalization and silence-aware chunking."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from wildstring_transcribe.chunking import (
    compute_max_new_tokens,
    detect_silences,
    normalize_to_wav16k,
    plan_chunks,
    probe_duration,
    slice_wav_chunks,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_compute_max_new_tokens_matches_ep407_fixture() -> None:
    data = json.loads((FIXTURES_DIR / "ep407_chunks.json").read_text(encoding="utf-8"))
    for chunk in data["chunks"]:
        assert compute_max_new_tokens(chunk["duration"]) == chunk["max_new_tokens"]


def test_plan_chunks_short_audio_single_chunk() -> None:
    plan = plan_chunks(Path("short.mp3"), duration_sec=120.0, target_sec=540.0, overlap_sec=15.0)
    assert plan.source == "short.mp3"
    assert plan.cut_points == []
    assert len(plan.chunks) == 1
    ch = plan.chunks[0]
    assert ch.index == 0
    assert ch.start == 0.0
    assert ch.duration == 120.0
    assert ch.cut_start == 0.0
    assert ch.cut_end == 120.0
    assert ch.silence_cut is False


def test_plan_chunks_selects_silence_near_ideal() -> None:
    silences = [(520.0, 521.0), (542.0, 544.0), (1090.0, 1091.0)]
    plan = plan_chunks(
        Path("ep.wav"),
        duration_sec=1200.0,
        silences=silences,
        target_sec=540.0,
        overlap_sec=15.0,
    )
    assert plan.cut_points == [543.0, 1090.5]
    assert len(plan.chunks) == 3
    assert plan.chunks[0].start == 0.0
    assert plan.chunks[0].duration == 558.0
    assert plan.chunks[0].silence_cut is False
    assert plan.chunks[1].start == 528.0
    assert plan.chunks[1].cut_start == 543.0
    assert plan.chunks[1].cut_end == 1090.5
    assert plan.chunks[1].silence_cut is True
    assert plan.chunks[2].cut_start == 1090.5
    assert plan.chunks[2].cut_end == 1200.0


def test_plan_chunks_no_silence_fallback() -> None:
    plan = plan_chunks(
        Path("dense.wav"),
        duration_sec=1200.0,
        silences=[],
        target_sec=540.0,
        overlap_sec=15.0,
    )
    assert plan.cut_points == [540.0, 1080.0]
    assert all(not c.silence_cut for c in plan.chunks)


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required",
)
def test_ffmpeg_real_audio_pipeline(tmp_path: Path) -> None:
    sr = 44100
    t_tone1 = np.arange(int(2.2 * sr), dtype=np.float32) / sr
    tone1 = 0.25 * np.sin(2.0 * math.pi * 440.0 * t_tone1)
    silence = np.zeros(int(1.6 * sr), dtype=np.float32)
    t_tone2 = np.arange(int(2.2 * sr), dtype=np.float32) / sr
    tone2 = 0.25 * np.sin(2.0 * math.pi * 880.0 * t_tone2)
    mono = np.concatenate([tone1, silence, tone2])
    stereo = np.stack([mono, mono], axis=1)

    src_wav = tmp_path / "stereo_44k.wav"
    sf.write(str(src_wav), stereo, sr, subtype="PCM_16")

    norm_wav, norm_dur = normalize_to_wav16k(src_wav, tmp_path / "audio_16k.wav")
    assert norm_wav.is_file()
    info = sf.info(str(norm_wav))
    assert info.samplerate == 16000
    assert info.channels == 1
    assert abs(norm_dur - 6.0) < 0.05
    assert abs(probe_duration(norm_wav) - 6.0) < 0.05

    silences = detect_silences(norm_wav, noise_db=-32.0, min_duration=0.5, duration_sec=norm_dur)
    assert len(silences) == 1
    s0, s1 = silences[0]
    assert 2.0 <= s0 <= 2.4
    assert 3.6 <= s1 <= 4.0

    plan = plan_chunks(
        norm_wav,
        duration_sec=norm_dur,
        silences=silences,
        target_sec=2.8,
        overlap_sec=0.4,
        search_window_sec=1.2,
    )
    assert len(plan.chunks) == 2
    assert plan.chunks[1].silence_cut is True
    assert 2.2 <= plan.cut_points[0] <= 3.8

    chunk_paths = slice_wav_chunks(norm_wav, plan, tmp_path / "chunks")
    assert set(chunk_paths.keys()) == {0, 1}
    for idx, ch_path in chunk_paths.items():
        ch_info = sf.info(str(ch_path))
        assert ch_info.samplerate == 16000
        assert ch_info.channels == 1
        assert abs(ch_info.duration - plan.chunks[idx].duration) < 0.02
