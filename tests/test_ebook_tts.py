"""ZONOS3-Mini file protocol and ebook audio tests without model downloads."""

from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Timer
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
import soundfile as sf

from wildstring_transcribe.ebook_tts import (
    _MODELSCOPE_REVISION,
    DEFAULT_TTS_MODEL,
    VOICE_PRESETS,
    EbookAudioTooLarge,
    EbookTtsTimeoutError,
    TtsAudioOutput,
    Zonos3Backend,
    _split_text,
)
from wildstring_transcribe.schemas import JobCancelledError


def _npy(vector: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, vector)
    return buffer.getvalue()


VOICE = _npy(np.linspace(-1, 1, 192, dtype=np.float32))
WAV_HEADER = b"RIFF" + bytes(4) + b"WAVE" + bytes(32)
OGG_PAGE = b"OggS\x00" + bytes(21)


def test_audio_follows_server_lacing_and_raw_byte_limit():
    # A first packet spanning two laces starts at byte 29, not 28.
    packet = OGG_PAGE + b"\x02\xff\x13OpusHead"
    for fmt in ("ogg", "opus"):
        assert TtsAudioOutput(fmt, 1, packet).audio == packet
    limit = 16 << 20
    assert len(TtsAudioOutput("wav", 1, WAV_HEADER.ljust(limit, b"\x00")).audio) == limit
    with pytest.raises(EbookAudioTooLarge):
        TtsAudioOutput("wav", 1, WAV_HEADER.ljust(limit + 1, b"\x00"))


@pytest.mark.parametrize(
    ("fmt", "duration", "data"),
    [
        ("wav", 0, WAV_HEADER),
        ("wav", -1, WAV_HEADER),
        ("wav", True, WAV_HEADER),
        ("wav", 1, WAV_HEADER[:-1]),
        ("wav", 1, b"RIFF" + bytes(40)),
        ("opus", 1, OGG_PAGE + b"\x00OpusHead"),
        ("opus", 1, OGG_PAGE + b"\x02\x13OpusHead"),
        ("opus", 1, OGG_PAGE + b"\x01\x13junkOpusHead"),
        ("ogg", 1, b"OggS\x01" + bytes(21) + b"\x01\x13OpusHead"),
        ("mp3", 1, WAV_HEADER),
    ],
)
def test_invalid_result_headers(fmt, duration, data):
    with pytest.raises(ValueError):
        TtsAudioOutput(fmt, duration, data)


@pytest.mark.parametrize("separator", list("。！？!?；;\n"))
def test_sentence_breaks_preserve_breaths_and_quotes(separator):
    start = f"说——‘过去了…{separator}’"
    assert list(_split_text(start + "接着走下去", limit=len(start) + 1)) == [start, "接着走下去"]


def test_oversized_sentences_break_at_pauses_or_hard_limit():
    assert list(_split_text("don’t stop, please", 12)) == ["don’t stop,", "please"]
    assert list(_split_text("好——走吧……继续", 5)) == ["好——", "走吧……", "继续"]
    assert list(_split_text("甲" * 17, 8)) == ["甲" * 8, "甲" * 8, "甲"]


@pytest.mark.parametrize("pair", ["——", "……"])
def test_straddling_pause_stays_together(pair):
    assert list(_split_text(f"听他说话{pair}来了许多人", 5)) == [
        "听他说话",
        pair + "来了许",
        "多人",
    ]


@pytest.fixture
def backend(tmp_path):
    root = tmp_path / "gguf"
    (root / "voices").mkdir(parents=True)
    (root / "voices/warm_narrator.npy").write_bytes(VOICE)
    for name in ("backbone-ptq.gguf", "zac-keep2.gguf"):
        (root / name).write_bytes(b"GGUF")
    return Zonos3Backend(model_path=str(tmp_path), device="cpu")


@pytest.fixture
def requests(monkeypatch, backend):
    """Emulate ZONOS3's two CLI invocations, leaving the real ffmpeg path intact."""
    calls = []
    run = backend._run

    def fake_cli(command, *, timeout_sec=None):
        if command[0] == "ffmpeg-without-libopus":
            return 1
        if command[0] != "zonos3-cli":
            return run(command, timeout_sec=timeout_sec)
        assert command[:3] == ["zonos3-cli", str(backend.directory / "backbone-ptq.gguf"), "--cpu"]
        assert "private " not in " ".join(command)
        if command[3] == "--request":
            path = Path(command[4])
            calls.append((path, json.loads(path.read_text(encoding="utf-8"))))
            assert command[5] == "--build-prompt"
            Path(command[6]).write_bytes(b"prompt")
        else:
            assert command[3] == "--generate"
            assert Path(command[4]).read_bytes() == b"prompt"
            assert command[6:8] == ["--zac", str(backend.directory / "zac-keep2.gguf")]
            assert command[command.index("--seed") + 1] == "1"
            sf.write(command[5], np.full(4410, 0.5, dtype=np.float32), 44100)
        return 0

    monkeypatch.setattr(backend, "_run", fake_cli)
    return calls


@pytest.mark.parametrize("ffmpeg", [None, "ffmpeg-without-libopus"])
def test_local_voices_and_private_cli_smooth_wav(monkeypatch, backend, requests, ffmpeg):
    monkeypatch.setattr(shutil, "which", lambda _: ffmpeg)
    first, second = "甲" * 100 + "。", "private " * 12
    result = backend.synthesize(first + second, "warm_narrator")
    assert backend.tts_model_id == DEFAULT_TTS_MODEL == "Zyphra/ZONOS3-Mini"
    assert [req["text"] for _, req in requests] == [first, second.strip()]
    assert [req["language"] for _, req in requests] == ["cmn", "en_us"]
    for path, request in requests:
        assert not path.parent.exists()
        assert request["speaker_mode"] == "embedding"
        assert request["condition_values"] == {"speaking_rate": 14, "loudness": -18, "fmax": 18000}
        assert base64.b64decode(request["speaker_embedding_base64"]) == VOICE
    assert result.format == "wav" and result.duration_ms == 300
    samples, rate = sf.read(io.BytesIO(result.audio))
    assert rate == 44100 and samples.size == 13230
    assert samples[2205] == samples[11025] == 0.5
    assert np.all(samples[4409:8821] == 0)
    assert np.max(np.abs(np.diff(samples))) < 0.01
    backend.unload()


def test_real_ffmpeg_opus_round_trip(backend, requests):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or b"libopus" not in subprocess.check_output(
        [ffmpeg, "-v", "error", "-encoders"]
    ):
        pytest.skip("ffmpeg with libopus is optional")
    result = backend.synthesize("private test", "warm_narrator")
    assert result.format == "opus" and result.duration_ms == 100
    assert result.audio.startswith(b"OggS\x00")
    assert result.audio.startswith(b"OpusHead", 27 + result.audio[26])
    info = sf.info(io.BytesIO(result.audio))
    assert info.subtype == "OPUS" and info.duration == pytest.approx(0.1)


@pytest.mark.parametrize("hub", ["hf", "modelscope"])
def test_downloads_are_lazy_and_cached_by_hub(monkeypatch, tmp_path, hub):
    import hashlib

    monkeypatch.setenv("WILDSTRING_TRANSCRIBE_CACHE_DIR", str(tmp_path))
    urls = []

    @contextmanager
    def stream(method, url, *, follow_redirects, timeout):
        urls.append(url)
        body = VOICE if url.endswith(".npy") else b"GGUF"
        yield httpx.Response(200, request=httpx.Request(method, url), content=body)

    monkeypatch.setattr(httpx, "stream", stream)
    fake_sha = hashlib.sha256(b"GGUF").hexdigest()
    backend = Zonos3Backend(
        model_path=f"{hub}://{DEFAULT_TTS_MODEL}",
        expected_sha256={"backbone-ptq.gguf": fake_sha, "zac-keep2.gguf": fake_sha},
    )
    assert not urls
    assert set(VOICE_PRESETS) == {
        "warm_narrator",
        "calm_narrator",
        "bright_narrator",
        "deep_narrator",
        "gentle_storyteller",
        "lively_storyteller",
        "clear_reader",
        "soft_reader",
    }
    for _ in range(2):
        for voice in VOICE_PRESETS:
            assert base64.b64decode(backend._speaker(voice)) == VOICE
        assert backend._asset("backbone-ptq.gguf").read_bytes() == b"GGUF"
    assert len(set(urls)) == len(urls) == 9
    host = "https://huggingface.co/" if hub == "hf" else "https://modelscope.cn/models/"
    assert all(url.startswith(f"{host}{DEFAULT_TTS_MODEL}/resolve/") for url in urls)
    if hub == "modelscope":
        assert all(f"/resolve/{_MODELSCOPE_REVISION}/gguf/" in url for url in urls)
        assert all("/resolve/master/" not in url for url in urls)
    assert not list(tmp_path.rglob("*.part"))


@pytest.mark.parametrize("hub", ["hf", "modelscope"])
def test_default_download_rejects_bad_gguf_checksum(monkeypatch, tmp_path, hub):
    monkeypatch.setenv("WILDSTRING_TRANSCRIBE_CACHE_DIR", str(tmp_path))

    @contextmanager
    def stream(method, url, *, follow_redirects, timeout):
        yield httpx.Response(200, request=httpx.Request(method, url), content=b"GGUFbad")

    monkeypatch.setattr(httpx, "stream", stream)
    backend = Zonos3Backend(model_path=f"{hub}://{DEFAULT_TTS_MODEL}")
    with pytest.raises(ValueError, match="checksum mismatch"):
        backend._asset("backbone-ptq.gguf")
    assert not (backend.directory / "backbone-ptq.gguf").exists()
    assert not list(tmp_path.rglob("*.part"))


@pytest.mark.parametrize("with_cancel_event", [False, True])
def test_subprocess_timeout_kills_hung_cli(backend, with_cancel_event):
    backend.timeout_sec = 0.2
    backend.cancel_event = Event() if with_cancel_event else None
    with pytest.raises(EbookTtsTimeoutError):
        backend._run([sys.executable, "-c", "import time; time.sleep(5)"])


@pytest.mark.parametrize(
    "data",
    [
        bytes(768),
        _npy(np.zeros((2, 96), dtype=np.float32)),
        _npy(np.zeros(192, dtype=np.int32)),
        _npy(np.full(192, np.nan, dtype=np.float32)),
    ],
)
def test_invalid_local_voice_fails_before_loading_model(backend, data):
    (backend.directory / "voices/warm_narrator.npy").write_bytes(data)
    with pytest.raises(ValueError, match="embedding"):
        backend.synthesize("private text", "warm_narrator")


def test_cancel_before_download_or_during_cli(backend, monkeypatch):
    monkeypatch.setattr(httpx, "stream", Mock(side_effect=AssertionError("unexpected network")))
    event = Event()
    backend.cancel_event = event
    event.set()
    with pytest.raises(JobCancelledError):
        backend.synthesize("private", "warm_narrator")
    event.clear()
    timer = Timer(0.15, event.set)
    timer.start()
    try:
        with pytest.raises(JobCancelledError):
            backend._run([sys.executable, "-c", "import time; time.sleep(3)"])
    finally:
        timer.cancel()


def test_failed_cli_does_not_echo_text(backend, monkeypatch):
    monkeypatch.setattr(backend, "_run", lambda *_, **__: 1)
    with pytest.raises(KeyError):
        backend.synthesize("private", "../invalid")
    with pytest.raises(RuntimeError) as error:
        backend.synthesize("private", "warm_narrator")
    assert "private" not in str(error.value)
