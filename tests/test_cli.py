"""Tests for the CLI entrypoints (`check` and `local`)."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from wildstring_transcribe import cli
from wildstring_transcribe.parser import parse_transcript
from wildstring_transcribe.transcribe import ChunkTranscriptionOutput


def test_cli_check(capsys) -> None:
    rc = cli.main(["check"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["protocol_version"] == 1
    assert "runtime" in out
    assert "models" in out
    assert "modules" in out
    assert "sherpa_onnx" in out["modules"]
    assert "campplus_onnx" in out["models"]
    assert "wespeaker_lm_onnx" in out["models"]
    assert any(b["id"] == "campplus-onnx" and b["default"] for b in out["voiceprint_backends"])


def test_cli_parse_job_types() -> None:
    assert cli._parse_job_types("auto", no_voiceprint=False) == ("transcribe", "voiceprint_only")
    assert cli._parse_job_types("auto", no_voiceprint=True) == ("transcribe",)
    assert cli._parse_job_types("voiceprint_only", no_voiceprint=False) == ("voiceprint_only",)
    with pytest.raises(SystemExit):
        cli._parse_job_types("voiceprint_only", no_voiceprint=True)


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required",
)
def test_cli_local_end_to_end(monkeypatch, tmp_path: Path, capsys) -> None:
    sr = 16000
    t = np.arange(int(3.0 * sr), dtype=np.float32) / sr
    wav = tmp_path / "sample.wav"
    sf.write(str(wav), 0.2 * np.sin(2.0 * math.pi * 440.0 * t), sr, subtype="PCM_16")

    class StubBackend:
        backend_name = "stub"
        model_name = "stub-moss"

        def transcribe_chunk(self, _audio_path: Path, *, prompt: str, max_new_tokens: int):
            assert "徐涛" in prompt
            assert "光遗传学" in prompt
            text = "[0.2][S01]嗨大家好，我是徐涛。[2.5]"
            return ChunkTranscriptionOutput(
                text=text,
                segments=parse_transcript(text),
                prompt_tokens=12,
                generated_tokens=18,
                wall_sec=0.02,
            )

        def unload(self) -> None:
            return None

    monkeypatch.setattr(cli, "_build_backends", lambda _args, _rt, **_kw: (StubBackend(), None))

    out_dir = tmp_path / "out"
    rc = cli.main(
        [
            "local",
            str(wav),
            "--out-dir",
            str(out_dir),
            "--formats",
            "json,srt,txt",
            "--hotwords",
            "徐涛,光遗传学",
            "--no-voiceprint",
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["segments"] == 1
    assert (out_dir / "subtitle.srt").is_file()
    assert (out_dir / "transcript.txt").is_file()

    seg_rows = json.loads((out_dir / "segments.json").read_text(encoding="utf-8"))
    assert len(seg_rows) == 1
    assert set(seg_rows[0].keys()) == {"start", "end", "speaker", "text"}
    assert seg_rows[0]["start"] >= 0
    assert seg_rows[0]["end"] > seg_rows[0]["start"]
    assert seg_rows[0]["text"] == "嗨大家好，我是徐涛。"

    result_obj = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert result_obj["protocol_version"] == 1
    assert result_obj["chunks"]["source"] == "sample.wav"
    assert result_obj["metrics"]["backend"] == "stub"
