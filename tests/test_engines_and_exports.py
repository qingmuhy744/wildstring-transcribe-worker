"""Tests for pluggable engine registry, custom non-chunked engines, and exporters."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf

from wildstring_transcribe import PROTOCOL_VERSION
from wildstring_transcribe.engines.base import EngineContext
from wildstring_transcribe.engines.registry import (
    EngineSpec,
    create_engine,
    list_engines,
    register_engine,
    resolve_engine_id,
)
from wildstring_transcribe.exporters import export_segments_json, export_srt, export_txt
from wildstring_transcribe.pipeline import run_transcription_pipeline
from wildstring_transcribe.runtime import WorkerRuntime
from wildstring_transcribe.schemas import EngineResult, TranscriptSegment


class _StubVoiceprintBackend:
    embedder_id = "stub-vp"
    embedding_model_id = "stub-vp-192"

    def __init__(self) -> None:
        self.calls = 0

    def embed_waveform(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray | None:
        if len(audio) < int(0.5 * sample_rate):
            return None
        self.calls += 1
        vec = np.zeros(192, dtype=np.float32)
        vec[0] = 1.0
        return vec

    def unload(self) -> None:
        return None


def test_engine_registry_aliases_and_custom_registration(monkeypatch) -> None:
    assert resolve_engine_id("hf") == "moss-hf"
    assert resolve_engine_id("vllm") == "moss-vllm"
    ids = {item["id"] for item in list_engines()}
    assert {"moss-hf", "moss-vllm"} <= ids

    class _DummyEngine:
        engine_id = "dummy-test"
        model_name = "dummy-model-v1"

        def transcribe(self, _wav: Path, _dur: float, _ctx: EngineContext) -> EngineResult:
            return EngineResult(
                segments=[],
                transcription_model=self.model_name,
                backend_name=self.engine_id,
            )

        def unload(self) -> None:
            return None

    from wildstring_transcribe.engines import registry

    monkeypatch.setitem(registry._ENGINE_SPECS, "dummy-test", None)  # ensure cleanup
    monkeypatch.setitem(registry._ENGINE_ALIASES, "dt", None)
    monkeypatch.setitem(registry._ENGINE_ALIASES, "dummy-test", None)
    register_engine(
        EngineSpec(
            engine_id="dummy-test",
            description="Dummy engine for registry test",
            aliases=("dt",),
            factory=lambda **_kw: _DummyEngine(),
        )
    )
    assert resolve_engine_id("dt") == "dummy-test"
    eng = create_engine("dt", runtime=WorkerRuntime("cpu", "float32", 180.0, "cpu"))
    assert eng.engine_id == "dummy-test"


def test_non_chunked_engine_preserves_worker_protocol_contract(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(int(4.0 * sr), dtype=np.float32) / sr
    wav = tmp_path / "episode.wav"
    sf.write(str(wav), 0.2 * np.sin(2.0 * math.pi * 440.0 * t), sr, subtype="PCM_16")

    class _FullAudioEngine:
        engine_id = "whisperx-stub"
        model_name = "whisper-large-v3"

        def transcribe(
            self,
            _audio_16k_path: Path,
            _duration_sec: float,
            _context: EngineContext,
        ) -> EngineResult:
            return EngineResult(
                segments=[
                    TranscriptSegment(
                        start=0.2,
                        end=2.0,
                        speaker="SPEAKER_00",
                        text="嗨大家好，我是徐涛。",
                        chunk=0,
                        cluster_id="0:SPEAKER_00",
                    ),
                    TranscriptSegment(
                        start=2.2,
                        end=3.8,
                        speaker="SPEAKER_00",
                        text="欢迎收听本期节目。",
                        chunk=0,
                        cluster_id="0:SPEAKER_00",
                    ),
                ],
                transcription_model=self.model_name,
                backend_name=self.engine_id,
                total_chunks=1,
            )

        def unload(self) -> None:
            return None

    vp = _StubVoiceprintBackend()
    payload = run_transcription_pipeline(
        wav,
        _FullAudioEngine(),
        WorkerRuntime("cpu", "float32", 180.0, "cpu"),
        voiceprint_extractor=vp,
        resolve_speakers_locally=False,
        worker_name="node-1",
    )

    worker_body = payload.to_worker_dict()
    assert worker_body["protocol_version"] == PROTOCOL_VERSION
    assert worker_body["transcription_model"] == "whisper-large-v3"
    assert worker_body["embedding_model"] == "stub-vp-192"
    assert worker_body["metrics"]["backend"] == "whisperx-stub"
    assert "0:SPEAKER_00" in worker_body["cluster_embeddings"]
    assert worker_body["cluster_embeddings"]["0:SPEAKER_00"]["embedding_model"] == "stub-vp-192"
    assert [s["name"] for s in worker_body["cue_seeds"]] == ["徐涛"]
    assert vp.calls >= 2


def test_exporters_json_srt_txt() -> None:
    segs = [
        TranscriptSegment(1.25, 3.5, "徐涛", "大家好。"),
        TranscriptSegment(4.0, 6.5, "雅贤", "很高兴来到这里。"),
    ]
    json_str = export_segments_json(segs)
    srt_str = export_srt(segs)
    txt_str = export_txt(segs)

    assert '"speaker": "徐涛"' in json_str
    assert "00:00:01,250 --> 00:00:03,500" in srt_str
    assert "徐涛: 大家好。" in srt_str
    assert "[0:00:01] 徐涛: 大家好。" in txt_str
    assert "[0:00:04] 雅贤: 很高兴来到这里。" in txt_str
