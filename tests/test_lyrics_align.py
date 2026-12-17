"""Tests for lyrics forced-alignment parsing, calibration, exports, CLI, and worker loop."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf

from wildstring_transcribe import cli
from wildstring_transcribe.lyrics_align import (
    LYRICS_BUNDLE_SCHEMA,
    AlignedLyricLine,
    AlignedWord,
    NoneVocalSeparator,
    ParsedLyricLine,
    _interpolate_oov_line_words,
    compute_calibration_summary,
    detect_lyric_language,
    export_enhanced_lrc,
    export_lrc,
    parse_input_lyrics,
    run_lyrics_alignment_pipeline,
)
from wildstring_transcribe.runtime import WorkerRuntime
from wildstring_transcribe.schemas import ClaimedJob
from wildstring_transcribe.worker import WildStringWorkerClient, WorkerConfig, run_worker_loop


def _write_sine_wav(path: Path, duration_sec: float = 12.0, sr: int = 16000) -> Path:
    t = np.arange(int(duration_sec * sr), dtype=np.float32) / sr
    sf.write(str(path), 0.2 * np.sin(2.0 * math.pi * 440.0 * t), sr, subtype="PCM_16")
    return path


def test_parse_input_lyrics_credits_speakers_and_bilingual() -> None:
    raw = """
    [ti:罗刹海市]
    [ar:刀郎]
    罗刹海市 - 刀郎
    作词：刀郎
    电贝斯Bass：李军
    Hook：
    男：罗刹国向东两万六千里
    女：过七冲越焦海三寸的黄泥地
    """
    parsed = parse_input_lyrics(raw)
    assert parsed.lrc_tags == {"ti": "罗刹海市", "ar": "刀郎"}
    assert parsed.had_timestamps is False
    assert len(parsed.metadata_lines) == 4
    assert [ln.display_text for ln in parsed.sung_lines] == [
        "男：罗刹国向东两万六千里",
        "女：过七冲越焦海三寸的黄泥地",
    ]
    assert [ln.align_text for ln in parsed.sung_lines] == [
        "罗刹国向东两万六千里",
        "过七冲越焦海三寸的黄泥地",
    ]
    assert detect_lyric_language(parsed.sung_lines) == "zh"

    interleaved = """
    Lyrics by：Ryan Tedder/Taylor Swift
    Walking through a crowd
    穿过人群
    The village is aglow
    村庄灯火通明
    """
    parsed_en = parse_input_lyrics(interleaved, bilingual_interleaved=True)
    assert len(parsed_en.metadata_lines) == 1
    assert len(parsed_en.sung_lines) == 2
    assert parsed_en.sung_lines[0].display_text == "Walking through a crowd"
    assert parsed_en.sung_lines[0].translation == "穿过人群"
    assert detect_lyric_language(parsed_en.sung_lines) == "multilingual"


def test_parse_lrc_duplicate_timestamps_and_calibration() -> None:
    lrc = """
    [00:10.00]Walking through a crowd
    [00:10.00]穿过人群
    [00:15.00]The village is aglow
    [00:15.00]村庄灯火通明
    [00:20.00]Welcome to New York
    [00:20.00]欢迎来到纽约
    """
    parsed = parse_input_lyrics(lrc)
    assert parsed.had_timestamps is True
    assert len(parsed.sung_lines) == 3
    assert parsed.sung_lines[0].translation == "穿过人群"
    assert parsed.sung_lines[1].old_time_ms == 15000

    uniform_lines = [
        AlignedLyricLine(text="a", time_ms=12500, end_ms=14000, old_time_ms=10000, confidence=0.9),
        AlignedLyricLine(text="b", time_ms=17550, end_ms=19000, old_time_ms=15000, confidence=0.9),
        AlignedLyricLine(text="c", time_ms=22480, end_ms=24000, old_time_ms=20000, confidence=0.9),
    ]
    cal_u = compute_calibration_summary(uniform_lines)
    assert cal_u is not None
    assert cal_u.is_uniform_offset is True
    assert cal_u.recommended_strategy == "global_offset"
    assert 2480 <= cal_u.median_offset_ms <= 2550

    drifted_lines = [
        AlignedLyricLine(text="a", time_ms=10100, end_ms=12000, old_time_ms=10000, confidence=0.9),
        AlignedLyricLine(text="b", time_ms=17200, end_ms=19000, old_time_ms=15000, confidence=0.9),
        AlignedLyricLine(text="c", time_ms=25600, end_ms=27000, old_time_ms=20000, confidence=0.9),
    ]
    cal_d = compute_calibration_summary(drifted_lines)
    assert cal_d is not None
    assert cal_d.is_uniform_offset is False
    assert cal_d.recommended_strategy == "realign"


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required",
)
def test_pipeline_exports_wildstring_bundle_and_cli(monkeypatch, tmp_path: Path, capsys) -> None:
    wav = _write_sine_wav(tmp_path / "song.wav", duration_sec=20.0)
    lyrics_file = tmp_path / "song.txt"
    lyrics_file.write_text(
        "作词：测试\n第一句歌词\n第二句歌词\n",
        encoding="utf-8",
    )

    class StubAligner:
        aligner_id = "stub"

        def align(
            self,
            _wav_path: Path,
            lines: list[ParsedLyricLine],
            *,
            language_hint: str | None = None,
        ) -> tuple[list[AlignedLyricLine], str]:
            _ = language_hint
            out: list[AlignedLyricLine] = []
            # Place line 0 at 1.0s..2.0s and line 1 at 12.0s..13.5s (10s gap -> gap clear line)
            starts = [(1000, 2000), (12000, 13500)]
            for idx, ln in enumerate(lines):
                st, en = starts[idx]
                words = [
                    AlignedWord(
                        text=ch, start_ms=st + i * 200, end_ms=st + (i + 1) * 200, confidence=0.9
                    )
                    for i, ch in enumerate(ln.align_text)
                ]
                out.append(
                    AlignedLyricLine(
                        text=ln.display_text,
                        time_ms=st,
                        end_ms=en,
                        words=words,
                        confidence=0.9,
                        low_confidence=False,
                        old_time_ms=ln.old_time_ms,
                        translation=ln.translation,
                    )
                )
            return out, "stub-ctc"

        def unload(self) -> None:
            return None

    rt = WorkerRuntime(
        device="cpu", dtype="float32", chunk_target_sec=180.0, voiceprint_device="cpu"
    )
    res = run_lyrics_alignment_pipeline(
        wav,
        lyrics_file.read_text(encoding="utf-8"),
        rt,
        separator=NoneVocalSeparator(),
        aligner=StubAligner(),
        lead_ms=100,
    )
    bundle = res.to_wildstring_bundle()
    assert bundle["schema"] == LYRICS_BUNDLE_SCHEMA
    assert bundle["kind"] == "synced"
    assert len(bundle["lines"]) == 3  # 1 metadata + 2 sung
    assert bundle["lines"][1]["time_ms"] == 900  # 1000 - 100 lead_ms
    assert bundle["lines"][1]["words"][0]["start_ms"] == 900

    lrc_text = export_lrc(res)
    assert "[00:00.00]作词：测试" in lrc_text
    assert "[00:00.90]第一句歌词" in lrc_text
    assert "[00:02.15]" in lrc_text  # gap clear line before 10s instrumental break
    elrc_text = export_enhanced_lrc(res)
    assert "<00:00.90>第" in elrc_text

    # CLI end-to-end
    monkeypatch.setattr(cli, "create_vocal_separator", lambda *_a, **_kw: NoneVocalSeparator())
    monkeypatch.setattr(cli, "create_lyrics_aligner", lambda *_a, **_kw: StubAligner())
    out_dir = tmp_path / "cli_out"
    rc = cli.main(
        [
            "--no-env-file",
            "align-lyrics",
            str(wav),
            "--lyrics",
            str(lyrics_file),
            "--out-dir",
            str(out_dir),
            "--separator",
            "none",
            "--lead-ms",
            "80",
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["metrics"]["sung_lines"] == 2
    assert (out_dir / "aligned.lrc").is_file()
    assert (out_dir / "aligned.elrc").is_file()
    assert (out_dir / "wildstring_lyrics.json").is_file()


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required",
)
def test_worker_loop_lyrics_align_job(tmp_path: Path) -> None:
    wav_path = _write_sine_wav(tmp_path / "track.wav", duration_sec=6.0)
    wav_bytes = wav_path.read_bytes()

    job_payload = {
        "job_id": "job-lyr-1",
        "track_id": "trk-42",
        "job_type": "lyrics_align",
        "audio_fetch_mode": "nas_only",
        "nas_audio_url": "/api/v1/tracks/trk-42/audio",
        "lyrics_text": "作词：甲\n第一句歌词\n第二句歌词\n",
        "lyrics_lead_ms": 50,
        "track_title": "测试歌",
        "track_artists": ["歌手"],
    }
    claimed = ClaimedJob.from_dict(job_payload)
    assert claimed.job_type == "lyrics_align"
    assert claimed.episode_id == "trk-42"

    submitted: list[dict] = []
    claimed_once = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal claimed_once
        path = request.url.path
        if path.endswith("/claim"):
            body = json.loads(request.content.decode("utf-8"))
            assert "lyrics_align" in body["capabilities"]["job_types"]
            assert body["capabilities"]["lyrics_align"] is True
            if not claimed_once:
                claimed_once = True
                return httpx.Response(200, json=job_payload)
            return httpx.Response(204)
        if path == "/api/v1/tracks/trk-42/audio":
            return httpx.Response(200, content=wav_bytes, headers={"Content-Type": "audio/wav"})
        if path.endswith("/progress"):
            return httpx.Response(200, json={"ok": True})
        if path.endswith("/complete"):
            submitted.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    class StubAligner:
        aligner_id = "stub"

        def align(self, _wav: Path, lines: list[ParsedLyricLine], **_kw):
            return (
                [
                    AlignedLyricLine(
                        text=ln.display_text,
                        time_ms=1000 + i * 2000,
                        end_ms=2500 + i * 2000,
                        words=[
                            AlignedWord(
                                text=ln.align_text[0],
                                start_ms=1000 + i * 2000,
                                end_ms=1500 + i * 2000,
                                confidence=0.95,
                            )
                        ],
                        confidence=0.95,
                    )
                    for i, ln in enumerate(lines)
                ],
                "stub-ctc",
            )

        def unload(self) -> None:
            return None

    transport = httpx.MockTransport(handler)
    client = WildStringWorkerClient(
        server_url="https://nas.example.com",
        token="wstw_test_token",
        worker_name="test-worker",
        client=httpx.Client(transport=transport),
    )
    config = WorkerConfig(
        server_url="https://nas.example.com",
        token="wstw_test_token",
        worker_name="test-worker",
        once=True,
        job_types=("lyrics_align",),
    )
    runtime = WorkerRuntime(
        device="cpu", dtype="float32", chunk_target_sec=180.0, voiceprint_device="cpu"
    )
    try:
        rc = run_worker_loop(
            config,
            client,
            None,
            runtime,
            lyrics_separator=NoneVocalSeparator(),
            lyrics_aligner=StubAligner(),
        )
    finally:
        client.close()

    assert rc == 0
    assert len(submitted) == 1
    body = submitted[0]
    assert body["job_type"] == "lyrics_align"
    assert body["lyrics_result"]["bundle"]["schema"] == LYRICS_BUNDLE_SCHEMA
    assert body["lyrics_result"]["metrics"]["sung_lines"] == 2
    assert "[00:00.95]第一句歌词" in body["lyrics_result"]["lrc"]


def test_interpolate_oov_line_words_preserves_rare_hanzi() -> None:
    slots = [
        ("罗", AlignedWord(text="罗", start_ms=14730, end_ms=14930, confidence=0.4)),
        ("刹", None),
        ("国", AlignedWord(text="国", start_ms=15130, end_ms=15510, confidence=0.5)),
    ]
    interpolated = _interpolate_oov_line_words(slots)
    assert [w.text for w in interpolated] == ["罗", "刹", "国"]
    assert 14930 <= interpolated[1].start_ms <= interpolated[1].end_ms <= 15130
