"""Tests for the CLI entrypoints (`check` and `local`)."""

from __future__ import annotations

import json
import logging
import math
import shutil
import sys
import warnings
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from wildstring_transcribe import cli
from wildstring_transcribe.engines.moss import (
    _MossUpstreamDeprecationFilter,
    _suppress_moss_upstream_warnings,
)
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
    assert cli._parse_job_types("auto", no_voiceprint=False) == (
        "transcribe",
        "audiobook",
        "voiceprint_only",
        "lyrics_align",
        "text_embed",
    )
    assert cli._parse_job_types("auto", no_voiceprint=True) == (
        "transcribe",
        "audiobook",
        "lyrics_align",
        "text_embed",
    )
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


def test_parse_dotenv_variants() -> None:
    parsed = cli.parse_dotenv(
        """
        # leading comment
        WILDSTRING_SERVER_URL=https://music.example.com # trailing comment
        export WILDSTRING_WORKER_TOKEN='wstw_single_quote#kept'
        WILDSTRING_WORKER_NAME="company-pc\\nline2"
        INVALID LINE WITHOUT EQUALS
        123BAD=nope
        EMPTY_VAL=
        """
    )
    assert parsed == {
        "WILDSTRING_SERVER_URL": "https://music.example.com",
        "WILDSTRING_WORKER_TOKEN": "wstw_single_quote#kept",
        "WILDSTRING_WORKER_NAME": "company-pc\nline2",
        "EMPTY_VAL": "",
    }


def test_load_env_file_precedence_and_fallback(monkeypatch, tmp_path: Path) -> None:
    env_vars = (
        "WILDSTRING_SERVER_URL",
        "WILDSTRING_WORKER_TOKEN",
        "WILDSTRING_WORKER_NAME",
        "WILDSTRING_POLL_INTERVAL",
        "WILDSTRING_IDLE_UNLOAD_SEC",
        "WILDSTRING_LEASE_HEARTBEAT_SEC",
        "WILDSTRING_DEVICE",
        "WILDSTRING_DTYPE",
        "WILDSTRING_CHUNK_SEC",
        "WILDSTRING_LOG_LEVEL",
        "WILDSTRING_NO_VOICEPRINT",
    )
    for key in env_vars:
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("WILDSTRING_WORKER_NAME", "from-shell")
    local_env = tmp_path / ".env"
    local_env.write_text(
        "\n".join(
            [
                "WILDSTRING_SERVER_URL=https://env.example.com",
                "WILDSTRING_WORKER_TOKEN=wstw_from_dotenv",
                "WILDSTRING_WORKER_NAME=from-dotenv",
                "WILDSTRING_POLL_INTERVAL=12",
                "WILDSTRING_IDLE_UNLOAD_SEC=90",
                "WILDSTRING_LEASE_HEARTBEAT_SEC=45",
                "WILDSTRING_DEVICE=cpu",
                "WILDSTRING_DTYPE=fp32",
                "WILDSTRING_CHUNK_SEC=300",
                "WILDSTRING_LOG_LEVEL=WARNING",
                "WILDSTRING_NO_VOICEPRINT=true",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    loaded_path, applied = cli.load_env_file(cwd=tmp_path)
    assert loaded_path == local_env
    assert "WILDSTRING_WORKER_NAME" not in applied
    assert applied["WILDSTRING_WORKER_TOKEN"] == "wstw_from_dotenv"

    parser = cli.build_parser()
    args = parser.parse_args(["worker", "--poll-interval", "5"])
    assert args.server == "https://env.example.com"
    assert args.token == "wstw_from_dotenv"
    assert args.worker_name == "from-shell"
    assert args.poll_interval == 5.0
    assert args.idle_unload_sec == 90.0
    assert args.lease_heartbeat_sec == 45.0
    assert args.device == "cpu"
    assert args.dtype == "fp32"
    assert args.chunk_sec == 300.0
    assert args.log_level == "WARNING"
    assert args.no_voiceprint is True

    # Missing explicit --env-file raises SystemExit
    with pytest.raises(SystemExit):
        cli.load_env_file(tmp_path / "does-not-exist.env")

    # --no-env-file skips loading
    skipped_path, skipped_vals = cli.load_env_file(cwd=tmp_path, no_env_file=True)
    assert skipped_path is None
    assert skipped_vals == {}


def test_load_env_file_config_dir_fallback(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("WILDSTRING_SERVER_URL", raising=False)
    empty_cwd = tmp_path / "empty"
    empty_cwd.mkdir()
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    worker_env = cfg_dir / "worker.env"
    worker_env.write_text("WILDSTRING_SERVER_URL=https://cfg.example.com\n", encoding="utf-8")
    monkeypatch.setattr(cli, "default_config_dir", lambda: cfg_dir)

    loaded_path, applied = cli.load_env_file(cwd=empty_cwd)
    assert loaded_path == worker_env
    assert applied == {"WILDSTRING_SERVER_URL": "https://cfg.example.com"}


def test_configure_logging_quiets_httpx_at_info() -> None:
    httpx_logger = logging.getLogger("httpx")
    httpcore_logger = logging.getLogger("httpcore")
    prev_httpx, prev_httpcore = httpx_logger.level, httpcore_logger.level
    try:
        httpx_logger.setLevel(logging.NOTSET)
        httpcore_logger.setLevel(logging.NOTSET)
        cli._configure_logging("INFO")
        assert httpx_logger.level == logging.WARNING
        assert httpcore_logger.level == logging.WARNING
    finally:
        httpx_logger.setLevel(prev_httpx)
        httpcore_logger.setLevel(prev_httpcore)


def test_moss_upstream_warning_and_log_filter() -> None:
    flt = _MossUpstreamDeprecationFilter()
    rec_drop_1 = logging.LogRecord(
        "transformers",
        logging.WARNING,
        __file__,
        1,
        "`MossTranscribeDiarizeProcessor` defines `feature_extractor_class = 'AutoFeatureExtractor'`",
        (),
        None,
    )
    rec_drop_2 = logging.LogRecord(
        "transformers",
        logging.WARNING,
        __file__,
        1,
        "`past_key_values`/`cache_params` are deprecated. Use `cache` instead.",
        (),
        None,
    )
    rec_keep = logging.LogRecord(
        "transformers",
        logging.WARNING,
        __file__,
        1,
        "Some unrelated important transformers warning",
        (),
        None,
    )
    assert flt.filter(rec_drop_1) is False
    assert flt.filter(rec_drop_2) is False
    assert flt.filter(rec_keep) is True

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _suppress_moss_upstream_warnings():
            warnings.warn(
                "Both `past_key_values` and `cache` are set for MossTranscribeDiarize",
                FutureWarning,
                stacklevel=2,
            )
            warnings.warn("Keep unrelated future warning", FutureWarning, stacklevel=2)
    assert [str(item.message) for item in caught] == ["Keep unrelated future warning"]


@pytest.mark.parametrize("installed", [True, False])
def test_default_worker_only_claims_lyrics_with_dependencies(monkeypatch, installed):
    monkeypatch.delenv("WILDSTRING_WORKER_JOB_TYPES", raising=False)
    monkeypatch.delenv("WILDSTRING_NO_VOICEPRINT", raising=False)
    monkeypatch.setattr(cli, "_build_backends", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(
        cli.importlib.util,
        "find_spec",
        lambda name: None if name == "demucs" and not installed else True,
    )

    def check(config, *args, **kwargs):
        assert config.job_types == (
            ("transcribe", "audiobook", "voiceprint_only", "lyrics_align", "text_embed")
            if installed
            else ("transcribe", "audiobook", "voiceprint_only", "text_embed")
        )
        assert (kwargs["lyrics_aligner"] is not None) == installed
        assert kwargs["text_embedder"] is not None
        return 0

    monkeypatch.setattr(cli, "run_worker_loop", check)
    assert (
        cli.main(
            [
                "--no-env-file",
                "worker",
                "--server",
                "https://nas.example.com",
                "--token",
                "test",
                "--device",
                "cpu",
                "--once",
            ]
        )
        == 0
    )


def test_cli_worker_flags_and_426_exit_code(monkeypatch, capsys) -> None:
    for key in (
        "WILDSTRING_DISABLE_AFTER_CHUNK",
        "WILDSTRING_WORKER_PREFETCH",
        "WILDSTRING_MAX_CHUNK_RETRIES",
        "WILDSTRING_DISABLE_VOCAL_CACHE",
    ):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("WILDSTRING_DISABLE_AFTER_CHUNK", "true")
    monkeypatch.setenv("WILDSTRING_WORKER_PREFETCH", "1")
    monkeypatch.setenv("WILDSTRING_MAX_CHUNK_RETRIES", "3")
    monkeypatch.setenv("WILDSTRING_DISABLE_VOCAL_CACHE", "yes")

    parser = cli.build_parser()
    args = parser.parse_args(["worker", "--server", "https://nas.example.com", "--token", "tok"])
    assert args.no_after_chunk is True
    assert args.prefetch is True
    assert args.max_chunk_retries == 3
    assert args.no_vocal_cache is True

    class _StubEngine:
        engine_id = "stub"
        model_name = "stub"

        def unload(self) -> None:
            return None

    monkeypatch.setattr(cli, "_build_backends", lambda _a, _rt, **_kw: (_StubEngine(), None))

    def _raise_426(*_a, **_kw):
        raise cli.WorkerProtocolUpgradeError("HTTP 426 Upgrade Required")

    monkeypatch.setattr(cli, "run_worker_loop", _raise_426)
    rc = cli.main(
        [
            "--no-env-file",
            "worker",
            "--server",
            "https://nas.example.com",
            "--token",
            "tok",
            "--once",
        ]
    )
    assert rc == 3
    assert "Protocol upgrade required" in capsys.readouterr().err


def test_cli_tuning_options_and_source_precedence(monkeypatch, tmp_path: Path) -> None:
    for key in (
        "WILDSTRING_TUNING_MODE",
        "WILDSTRING_TUNING_PREFERENCE",
        "WILDSTRING_VRAM_LIMIT_MIB",
        "WILDSTRING_WAIT_LIMIT_SEC",
        "WILDSTRING_WORKER_PREFETCH",
        "WILDSTRING_IDLE_UNLOAD_SEC",
        "WILDSTRING_CHUNK_SEC",
    ):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("WILDSTRING_VRAM_LIMIT_MIB", "6144")
    env_file = tmp_path / "worker.env"
    env_file.write_text(
        "\n".join(
            [
                "WILDSTRING_TUNING_MODE=bounded",
                "WILDSTRING_TUNING_PREFERENCE=interactive",
                "WILDSTRING_WAIT_LIMIT_SEC=60",
                "WILDSTRING_VRAM_LIMIT_MIB=4096",
                "WILDSTRING_WORKER_PREFETCH=1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    pre_env = set(cli.os.environ.keys())
    _, loaded = cli.load_env_file(env_file)
    raw_argv = [
        "worker",
        "--server",
        "https://nas.example.com",
        "--token",
        "tok",
        "--chunk-sec",
        "300",
        "--no-prefetch",
    ]
    sources = cli._resolve_tuning_field_sources(raw_argv, pre_env, loaded)
    assert sources["chunk_target_sec"] == "cli"
    assert sources["prefetch"] == "cli"
    assert sources["vram_limit_mib"] == "env"
    assert sources["tuning_mode"] == "file"
    assert sources["tuning_preference"] == "file"
    assert sources["wait_limit_sec"] == "file"
    assert sources["idle_unload_sec"] == "default"

    args = cli.build_parser().parse_args(raw_argv)
    assert args.tuning_mode == "bounded"
    assert args.tuning_preference == "interactive"
    assert args.prefetch is False
    assert args.vram_limit_mib == 6144
    assert args.wait_limit_sec == 60.0
    assert args.chunk_sec == 300.0


@pytest.mark.parametrize(
    "selection", ["audiobook", "transcribe,voiceprint_only", "audiobook,transcribe"]
)
def test_worker_selects_audio_workloads(monkeypatch, selection):
    monkeypatch.delenv("WILDSTRING_NO_VOICEPRINT", raising=False)

    def create(args, runtime, *, need_engine):
        assert need_engine
        assert args.no_voiceprint == (selection == "audiobook")
        return None, None

    def run(config, *args, **kwargs):
        assert config.job_types == tuple(selection.split(","))
        assert kwargs["lyrics_aligner"] is None
        return 0

    monkeypatch.setattr(cli, "_build_backends", create)
    monkeypatch.setattr(cli, "run_worker_loop", run)
    assert (
        cli.main(
            [
                "--no-env-file",
                "worker",
                "--once",
                "--server",
                "http://localhost:9911",
                "--token",
                "synthetic-test",
                "--job-types",
                selection,
                "--device",
                "cpu",
            ]
        )
        == 0
    )


def test_no_torch_worker_keeps_vllm_and_onnx_but_skips_embedding(monkeypatch, caplog):
    for name in ("torch", "transformers"):
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.delenv("WILDSTRING_NO_VOICEPRINT", raising=False)
    run = Mock(return_value=0)
    monkeypatch.setattr(cli, "run_worker_loop", run)
    args = ["--no-env-file", "worker", "--server", "https://nas.example", "--token", "test"]
    assert (
        cli.main(
            [
                *args,
                "--job-types",
                "auto",
                "--engine",
                "moss-vllm",
                "--vllm-base-url",
                "http://localhost:8000/v1",
                "--voiceprint-backend",
                "campplus-onnx",
            ]
        )
        == 0
    )
    config, _, engine, _ = run.call_args.args
    assert config.job_types == ("transcribe", "audiobook", "voiceprint_only")
    assert engine.engine_id == "moss-vllm"
    assert run.call_args.kwargs["voiceprint_extractor"].embedder_id == "campplus-onnx"
    assert run.call_args.kwargs["text_embedder"] is None
    assert "Skipping text_embed" in caplog.text
    with pytest.raises(SystemExit, match="text_embed.*--extra hf"):
        cli.main([*args, "--job-types", "text_embed"])
    assert run.call_count == 1


def test_embed_worker_cli_only_builds_text_backend(monkeypatch):
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: True)
    run = Mock(return_value=0)
    monkeypatch.setattr(cli, "run_worker_loop", run)
    args = [
        "--no-env-file",
        "worker",
        "--server",
        "https://nas.example",
        "--token",
        "test",
        "--job-types",
        "text_embed",
        "--embed-model",
        "org/model",
        "--embed-batch-size",
    ]
    with pytest.raises(SystemExit, match="--embed-batch-size"):
        cli.main([*args, "0"])
    assert cli.main([*args, "2"]) == 0
    config, _, engine, _ = run.call_args.args
    assert config.job_types == ("text_embed",)
    assert config.embed_batch_size == 2
    assert engine is None
    assert run.call_args.kwargs["voiceprint_extractor"] is None
    assert run.call_args.kwargs["lyrics_aligner"] is None
    assert run.call_args.kwargs["text_embedder"].model_id == "org/model"


def test_embed_text_local_cosine(monkeypatch, capsys):
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: True)
    embedder = Mock(model_id="org/model")
    embedder.encode.return_value = np.array([[1, 0], [0.6, 0.8]], dtype=np.float32)
    monkeypatch.setattr(cli, "TextEmbedder", Mock(return_value=embedder))
    assert (
        cli.main(
            [
                "--no-env-file",
                "embed-text",
                "--query",
                "小吃",
                "--document",
                "肉夹馍",
                "--instruction",
                "查美食",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    query, document = embedder.encode.call_args.args[0]
    assert (query.purpose, query.text, query.instruction) == ("query", "小吃", "查美食")
    assert (document.purpose, document.text) == ("document", "肉夹馍")
    result = json.loads(capsys.readouterr().out)
    assert result["embedding_dim"] == 2
    assert result["cosine_similarity"] == pytest.approx(0.6)
    assert result["elapsed_sec"] >= 0
    embedder.unload.assert_called_once()
