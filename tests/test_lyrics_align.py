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
    DemucsVocalSeparator,
    NoneVocalSeparator,
    ParsedLyricLine,
    VocalStemCache,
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


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required",
)
def test_strict_lyrics_line_ids_preserves_order_duplicates_chorus_and_diagnostics(
    tmp_path: Path,
) -> None:
    # Calibrate mode input with:
    # 1) credit-like text that MUST NOT be filtered when line_ids are provided
    # 2) two lines sharing the exact same millisecond timestamp (MUST NOT collapse as translation)
    # 3) repeated chorus lines with distinct line_ids
    # 4) non-monotonic old timestamp that MUST NOT be re-sorted
    lrc = "\n".join(
        [
            "[00:05.125]作词：不要过滤我",
            "[00:10.000]同时间第一句",
            "[00:10.000]同时间第二句",
            "[00:15.500]重复副歌一句",
            "[00:12.000]重复副歌一句",
        ]
    )
    line_ids = ["ln-0", "ln-1", "ln-2", "ln-3", "ln-4"]

    parsed = parse_input_lyrics(lrc, line_ids=line_ids)
    assert parsed.metadata_lines == []
    assert parsed.had_timestamps is True
    assert len(parsed.sung_lines) == 5
    assert [ln.line_id for ln in parsed.sung_lines] == line_ids
    assert [ln.display_text for ln in parsed.sung_lines] == [
        "作词：不要过滤我",
        "同时间第一句",
        "同时间第二句",
        "重复副歌一句",
        "重复副歌一句",
    ]
    assert [ln.old_time_ms for ln in parsed.sung_lines] == [5125, 10000, 10000, 15500, 12000]
    assert all(ln.translation is None for ln in parsed.sung_lines)

    # Mismatched line_ids length raises ValueError
    with pytest.raises(ValueError, match="lyrics_line_ids count"):
        parse_input_lyrics(lrc, line_ids=["ln-0", "ln-1"])

    wav = _write_sine_wav(tmp_path / "strict.wav", duration_sec=20.0)

    class _StrictStubAligner:
        aligner_id = "stub-strict"

        def align(self, _wav: Path, lines: list[ParsedLyricLine], **_kw):
            out = [
                AlignedLyricLine(
                    text=ln.display_text,
                    time_ms=1000 + i * 3000,
                    end_ms=3000 + i * 3000,
                    words=[
                        AlignedWord(
                            text=ln.display_text[0],
                            start_ms=1000 + i * 3000,
                            end_ms=1500 + i * 3000,
                            confidence=0.92,
                        )
                    ],
                    confidence=0.92,
                    old_time_ms=ln.old_time_ms,
                    line_id=ln.line_id,
                )
                for i, ln in enumerate(lines)
            ]
            return out, "stub-ctc"

        def unload(self) -> None:
            return None

    res = run_lyrics_alignment_pipeline(
        wav,
        lrc,
        WorkerRuntime("cpu", "float32", 180.0, "cpu"),
        separator=NoneVocalSeparator(),
        aligner=_StrictStubAligner(),
        line_ids=line_ids,
        lyrics_mode="calibrate",
        lead_ms=0,
    )
    proto = res.to_protocol_dict()
    assert len(proto["bundle"]["lines"]) == 5
    assert len(proto["line_diagnostics"]) == 5
    assert [d["line_id"] for d in proto["line_diagnostics"]] == line_ids
    assert [ln["text"] for ln in proto["bundle"]["lines"]] == [
        "作词：不要过滤我",
        "同时间第一句",
        "同时间第二句",
        "重复副歌一句",
        "重复副歌一句",
    ]
    assert "separating" in proto["metrics"]["stage_seconds"]
    assert "aligning" in proto["metrics"]["stage_seconds"]


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required",
)
def test_vocal_stem_cache_hit_miss_lru_and_demucs_unload(tmp_path: Path) -> None:
    cache = VocalStemCache(cache_dir=tmp_path / "vcache", max_entries=2, ttl_sec=60.0)
    wav = _write_sine_wav(tmp_path / "song.wav", duration_sec=4.0)

    class _CountingSeparator:
        separator_id = "demucs:htdemucs"
        model_name = "htdemucs"

        def __init__(self) -> None:
            self.calls = 0

        def separate_vocals(
            self, audio_path: Path, work_dir: Path, sample_rate: int = 16000
        ) -> Path:
            _ = sample_rate
            self.calls += 1
            work_dir.mkdir(parents=True, exist_ok=True)
            out_wav = work_dir / "vocals_16k.wav"
            shutil.copy2(audio_path, out_wav)
            return out_wav

        def unload(self) -> None:
            return None

    class _MiniAligner:
        aligner_id = "stub"

        def align(self, _wav: Path, lines: list[ParsedLyricLine], **_kw):
            return (
                [
                    AlignedLyricLine(
                        text=ln.display_text,
                        time_ms=500,
                        end_ms=2000,
                        confidence=0.9,
                        line_id=ln.line_id,
                    )
                    for ln in lines
                ],
                "stub-ctc",
            )

        def unload(self) -> None:
            return None

    sep = _CountingSeparator()
    rt = WorkerRuntime("cpu", "float32", 180.0, "cpu")
    r1 = run_lyrics_alignment_pipeline(
        wav,
        "第一句歌词",
        rt,
        separator=sep,
        aligner=_MiniAligner(),
        line_ids=["l-1"],
        audio_sha256="sha-song-1",
        vocal_cache=cache,
    )
    r2 = run_lyrics_alignment_pipeline(
        wav,
        "第一句歌词",
        rt,
        separator=sep,
        aligner=_MiniAligner(),
        line_ids=["l-1"],
        audio_sha256="sha-song-1",
        vocal_cache=cache,
    )
    assert sep.calls == 1
    assert r1.metrics.vocal_cache_hit is False
    assert r2.metrics.vocal_cache_hit is True

    # LRU eviction keeps at most max_entries=2
    cache.put(cache.make_key("sha-a", separator_id="demucs", model_name="htdemucs"), wav)
    cache.put(cache.make_key("sha-b", separator_id="demucs", model_name="htdemucs"), wav)
    assert len(list((tmp_path / "vcache").glob("*.wav"))) <= 2

    # DemucsVocalSeparator.unload clears in-process model state cleanly
    demucs_sep = DemucsVocalSeparator(device="cpu")
    demucs_sep._model = object()
    demucs_sep.unload()
    assert demucs_sep._model is None
