"""Pure-Python cross-platform audio normalization and silence-aware chunking."""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path

import soundfile as sf

from wildstring_transcribe.runtime import detect_ffmpeg
from wildstring_transcribe.schemas import ChunkPlan, ChunkSpec

_SILENCE_START_RE = re.compile(r"silence_start:\s*(-?\d+(?:\.\d+)?)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*(-?\d+(?:\.\d+)?)")


def _require_ffmpeg() -> tuple[str, str]:
    ffmpeg_bin, ffprobe_bin = detect_ffmpeg()
    if not ffmpeg_bin or not ffprobe_bin:
        raise RuntimeError("Both 'ffmpeg' and 'ffprobe' must be installed and available on PATH.")
    return ffmpeg_bin, ffprobe_bin


def probe_duration(audio_path: Path) -> float:
    """Return audio duration in seconds using ffprobe."""
    _, ffprobe_bin = _require_ffmpeg()
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {audio_path}: {proc.stderr.strip()}")
    try:
        duration = float(proc.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(
            f"Invalid duration from ffprobe for {audio_path}: {proc.stdout!r}"
        ) from exc
    if not math.isfinite(duration) or duration <= 0.0:
        raise RuntimeError(f"Non-positive audio duration for {audio_path}: {duration}")
    return duration


def normalize_to_wav16k(
    source_path: Path,
    out_wav: Path,
    *,
    sample_rate: int = 16000,
) -> tuple[Path, float]:
    """Decode any audio container into mono 16 kHz PCM16 WAV for sample-accurate slicing."""
    ffmpeg_bin, _ = _require_ffmpeg()
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-i",
        str(source_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(int(sample_rate)),
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg normalization failed for {source_path}: {proc.stderr.strip()}")
    info = sf.info(str(out_wav))
    if info.frames <= 0 or info.duration <= 0.0:
        raise RuntimeError(f"Normalized WAV is empty: {out_wav}")
    return out_wav, round(float(info.duration), 3)


def detect_silences(
    audio_path: Path,
    *,
    noise_db: float = -32.0,
    min_duration: float = 0.5,
    duration_sec: float | None = None,
) -> list[tuple[float, float]]:
    """Detect silence intervals [(start_sec, end_sec), ...] via ffmpeg silencedetect."""
    ffmpeg_bin, _ = _require_ffmpeg()
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostats",
        "-i",
        str(audio_path),
        "-af",
        f"silencedetect=noise={noise_db}dB:d={min_duration}",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg silencedetect failed for {audio_path}: {proc.stderr.strip()}")

    silences: list[tuple[float, float]] = []
    open_start: float | None = None
    for line in proc.stderr.splitlines():
        m_start = _SILENCE_START_RE.search(line)
        if m_start:
            open_start = max(0.0, float(m_start.group(1)))
            continue
        m_end = _SILENCE_END_RE.search(line)
        if m_end and open_start is not None:
            end_sec = max(open_start, float(m_end.group(1)))
            silences.append((open_start, end_sec))
            open_start = None

    if open_start is not None:
        end_sec = duration_sec if duration_sec is not None else probe_duration(audio_path)
        if end_sec > open_start:
            silences.append((open_start, float(end_sec)))

    return silences


def compute_max_new_tokens(
    duration_sec: float,
    *,
    tokens_per_sec: float = 14.0,
    overhead: int = 512,
    cap: int = 32768,
) -> int:
    """Compute per-chunk generation budget scaled by chunk duration."""
    if duration_sec <= 0:
        return overhead
    return min(cap, math.ceil(float(duration_sec) * tokens_per_sec) + overhead)


def plan_chunks(
    source_path: Path,
    *,
    duration_sec: float | None = None,
    silences: list[tuple[float, float]] | None = None,
    target_sec: float = 540.0,
    overlap_sec: float = 15.0,
    search_window_sec: float | None = None,
    noise_db: float = -32.0,
    min_silence_sec: float = 0.5,
) -> ChunkPlan:
    """Plan overlapping chunks aligned to natural silence boundaries."""
    if target_sec <= 0:
        raise ValueError(f"target_sec must be positive, got {target_sec}")
    if overlap_sec < 0:
        raise ValueError(f"overlap_sec must be non-negative, got {overlap_sec}")

    raw_dur = duration_sec if duration_sec is not None else probe_duration(source_path)
    total_dur = round(float(raw_dur), 3)
    if total_dur <= 0:
        raise ValueError(f"Audio duration must be positive, got {total_dur}")

    default_win = min(90.0, target_sec * 0.25)
    win_sec = float(search_window_sec if search_window_sec is not None else default_win)

    cut_points: list[float] = []
    silence_flags: list[bool] = []

    if total_dur > target_sec + win_sec:
        if silences is None:
            silences = detect_silences(
                source_path,
                noise_db=noise_db,
                min_duration=min_silence_sec,
                duration_sec=total_dur,
            )
        cur = 0.0
        tail_guard = max(overlap_sec * 2.0, min(30.0, target_sec * 0.25))
        while total_dur - cur > target_sec + win_sec:
            ideal = cur + target_sec
            win_lo = max(cur + target_sec * 0.5, ideal - win_sec)
            win_hi = min(total_dur - tail_guard, ideal + win_sec)
            if win_hi <= win_lo:
                break

            candidates: list[tuple[float, float, float]] = []
            for s0, s1 in silences:
                mid = 0.5 * (s0 + s1)
                if win_lo <= mid <= win_hi:
                    candidates.append((abs(mid - ideal), -(s1 - s0), mid))

            if candidates:
                candidates.sort()
                cut = round(candidates[0][2], 3)
                used_silence = True
            else:
                cut = round(ideal, 3)
                used_silence = False

            if cut <= cur:
                break
            cut_points.append(cut)
            silence_flags.append(used_silence)
            cur = cut
    else:
        silences = silences or []

    chunks: list[ChunkSpec] = []
    num_chunks = len(cut_points) + 1
    for idx in range(num_chunks):
        cut_start = 0.0 if idx == 0 else cut_points[idx - 1]
        cut_end = total_dur if idx == num_chunks - 1 else cut_points[idx]
        start = 0.0 if idx == 0 else round(max(0.0, cut_start - overlap_sec), 3)
        end = (
            total_dur if idx == num_chunks - 1 else round(min(total_dur, cut_end + overlap_sec), 3)
        )
        duration = round(max(0.0, end - start), 3)
        chunks.append(
            ChunkSpec(
                index=idx,
                start=start,
                duration=duration,
                cut_start=round(cut_start, 3),
                cut_end=round(cut_end, 3),
                silence_cut=False if idx == 0 else silence_flags[idx - 1],
                max_new_tokens=compute_max_new_tokens(duration),
            )
        )

    return ChunkPlan(
        source=source_path.name,
        source_duration=total_dur,
        target_sec=float(target_sec),
        overlap_sec=float(overlap_sec),
        merge_overlap_sec=round(float(overlap_sec) * 2.0, 3),
        cut_points=cut_points,
        silence_count=len(silences),
        chunks=chunks,
    )


def slice_wav_chunks(wav_path: Path, plan: ChunkPlan, out_dir: Path) -> dict[int, Path]:
    """Slice mono 16 kHz WAV into per-chunk WAV files with streaming reads."""
    out_dir.mkdir(parents=True, exist_ok=True)
    chunk_paths: dict[int, Path] = {}
    with sf.SoundFile(str(wav_path), mode="r") as reader:
        sr = reader.samplerate
        total_frames = reader.frames
        for chunk in plan.chunks:
            start_frame = max(0, min(total_frames, int(round(chunk.start * sr))))
            end_frame = max(
                start_frame,
                min(total_frames, int(round((chunk.start + chunk.duration) * sr))),
            )
            reader.seek(start_frame)
            frames = reader.read(end_frame - start_frame, dtype="int16", always_2d=False)
            out_path = out_dir / f"chunk_{chunk.index:02d}.wav"
            sf.write(str(out_path), frames, sr, subtype="PCM_16")
            chunk_paths[chunk.index] = out_path
    return chunk_paths
