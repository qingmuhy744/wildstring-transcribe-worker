"""Tests for ECAPA voiceprint extraction, cue seeding, and local speaker resolution."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf

from wildstring_transcribe import (
    CAMPPLUS_EMBEDDING_MODEL_ID,
    ECAPA_EMBEDDING_MODEL_ID,
    WESPEAKER_LM_EMBEDDING_MODEL_ID,
)
from wildstring_transcribe.schemas import ClusterEmbedding, CueSeed, TranscriptSegment
from wildstring_transcribe.voiceprint import (
    EcapaExtractor,
    SherpaOnnxExtractor,
    create_voiceprint_extractor,
    detect_cue_candidates,
    extract_cluster_embeddings,
    extract_cluster_embeddings_from_audio,
    extract_cue_seeds,
    list_voiceprint_backends,
    resolve_local_speakers,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _basis_vec(idx: int, dim: int = 192) -> list[float]:
    arr = np.zeros(dim, dtype=np.float32)
    arr[idx] = 1.0
    return [float(x) for x in arr]


def test_detect_cues_ep407_and_no_false_positives() -> None:
    data = json.loads((FIXTURES_DIR / "ep407_cues_and_fps.json").read_text(encoding="utf-8"))
    segs = [TranscriptSegment(**row) for row in data["ep407_segments"]]
    cues = detect_cue_candidates(segs, known_names=["徐涛", "雅娴", "吴承瀚"])
    assert [(c.name, c.kind) for c in cues] == [
        ("徐涛", "self"),
        ("雅贤", "self"),
        ("吴承汉", "self"),
    ]


def test_detect_cues_host_intro_fallback() -> None:
    segs = [
        TranscriptSegment(
            10.0,
            14.0,
            "S03",
            "那今天我们邀请到的嘉宾是吴承汉，他也是非常厉害了。",
            0,
            "0:S03",
        ),
        TranscriptSegment(14.5, 22.0, "S03", "其实也是研究这个领域的，有很多合作。", 0, "0:S03"),
        TranscriptSegment(22.2, 22.6, "S03", "嗯。", 0, "0:S03"),
        TranscriptSegment(23.0, 32.0, "S05", "大家好，很高兴来到节目里分享。", 0, "0:S05"),
    ]
    cues = detect_cue_candidates(segs)
    assert len(cues) == 1
    assert cues[0].name == "吴承汉"
    assert cues[0].kind == "host"
    assert cues[0].cluster_id == "0:S05"
    assert cues[0].start == 23.0


def test_detect_cues_ep406_and_no_false_positives() -> None:
    data = json.loads((FIXTURES_DIR / "ep407_cues_and_fps.json").read_text(encoding="utf-8"))
    segs = [TranscriptSegment(**row) for row in data["ep406_segments"]]
    cues = detect_cue_candidates(segs)
    assert [c.name for c in cues] == [
        "张晶",
        "徐涛",
        "董成宇",
        "张一帆",
        "王博",
        "易十八",
    ]


def test_resolve_local_speakers_seed_and_fallback() -> None:
    v_xutao = _basis_vec(0)
    v_yaxian = _basis_vec(1)
    v_unknown_a = _basis_vec(2)
    v_unknown_a_near = np.zeros(192, dtype=np.float32)
    v_unknown_a_near[2] = 0.95
    v_unknown_a_near[3] = 0.31225
    v_unknown_a_near = [float(x) for x in v_unknown_a_near]
    v_unknown_b = _basis_vec(4)

    cluster_embeddings = {
        "0:S03": ClusterEmbedding("0:S03", 0, "S03", 10, 120.0, v_xutao),
        "1:S02": ClusterEmbedding("1:S02", 1, "S02", 8, 90.0, v_xutao),
        "0:S04": ClusterEmbedding("0:S04", 0, "S04", 6, 60.0, v_yaxian),
        "0:S01": ClusterEmbedding("0:S01", 0, "S01", 2, 15.0, v_unknown_a),
        "1:S05": ClusterEmbedding("1:S05", 1, "S05", 2, 10.0, v_unknown_a_near),
        "2:S01": ClusterEmbedding("2:S01", 2, "S01", 1, 5.0, v_unknown_b),
    }
    cue_seeds = [
        CueSeed("徐涛", "self", 5.0, 20.0, 0, "S03", "0:S03", "我是徐涛", v_xutao),
        CueSeed("雅贤", "self", 197.0, 208.0, 0, "S04", "0:S04", "我是雅贤", v_yaxian),
    ]
    segments = [
        TranscriptSegment(1.0, 2.0, "S01", "片头一", 0, "0:S01"),
        TranscriptSegment(5.0, 20.0, "S03", "我是徐涛", 0, "0:S03"),
        TranscriptSegment(197.0, 208.0, "S04", "我是雅贤", 0, "0:S04"),
        TranscriptSegment(605.0, 615.0, "S02", "继续聊", 1, "1:S02"),
        TranscriptSegment(620.0, 625.0, "S05", "旁白", 1, "1:S05"),
        TranscriptSegment(1200.0, 1205.0, "S01", "另一位", 2, "2:S01"),
        TranscriptSegment(1210.0, 1210.4, "S09", "嗯", 2, "2:S09"),
    ]

    resolved, speaker_map = resolve_local_speakers(segments, cluster_embeddings, cue_seeds)
    assert speaker_map["0:S03"] == "徐涛"
    assert speaker_map["1:S02"] == "徐涛"
    assert speaker_map["0:S04"] == "雅贤"
    assert speaker_map["0:S01"] == "说话人 1"
    assert speaker_map["1:S05"] == "说话人 1"
    assert speaker_map["2:S01"] == "说话人 2"
    assert speaker_map["2:S09"] == "说话人 3"
    assert [s.speaker for s in resolved] == [
        "说话人 1",
        "徐涛",
        "雅贤",
        "徐涛",
        "说话人 1",
        "说话人 2",
        "说话人 3",
    ]


def test_ecapa_uses_local_strategy_copy(monkeypatch, tmp_path: Path) -> None:
    captured_calls: list[dict] = []

    class FakeLocalStrategy:
        COPY = "COPY_STRATEGY"

    class FakeTensor:
        def __init__(self, arr: np.ndarray):
            self.arr = arr

        def unsqueeze(self, _dim: int):
            return self

        def to(self, _device: str):
            return self

        def squeeze(self):
            return self

        def detach(self):
            return self

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

    class FakeInferenceMode:
        def __enter__(self):
            return None

        def __exit__(self, *_args):
            return False

    fake_torch = types.SimpleNamespace(
        from_numpy=lambda arr: FakeTensor(arr),
        inference_mode=lambda: FakeInferenceMode(),
    )

    class FakeClassifier:
        @classmethod
        def from_hparams(cls, **kwargs):
            captured_calls.append(kwargs)
            return cls()

        def encode_batch(self, _tensor):
            vec = np.ones(192, dtype=np.float32)
            return FakeTensor(vec)

    fake_sb = types.ModuleType("speechbrain")
    fake_sb_inf = types.ModuleType("speechbrain.inference")
    fake_sb_spk = types.ModuleType("speechbrain.inference.speaker")
    fake_sb_spk.EncoderClassifier = FakeClassifier
    fake_sb_utils = types.ModuleType("speechbrain.utils")
    fake_sb_fetch = types.ModuleType("speechbrain.utils.fetching")
    fake_sb_fetch.LocalStrategy = FakeLocalStrategy

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "speechbrain", fake_sb)
    monkeypatch.setitem(sys.modules, "speechbrain.inference", fake_sb_inf)
    monkeypatch.setitem(sys.modules, "speechbrain.inference.speaker", fake_sb_spk)
    monkeypatch.setitem(sys.modules, "speechbrain.utils", fake_sb_utils)
    monkeypatch.setitem(sys.modules, "speechbrain.utils.fetching", fake_sb_fetch)

    model_dir = tmp_path / "ecapa"
    model_dir.mkdir()
    extractor = EcapaExtractor(str(model_dir), device="cpu")

    wav_path = tmp_path / "chunk_00.wav"
    sf.write(str(wav_path), np.zeros(16000 * 3, dtype=np.float32), 16000, subtype="PCM_16")
    segs = [TranscriptSegment(0.0, 2.0, "S01", "嗨大家好，我是徐涛。", 0, "0:S01")]

    clusters = extract_cluster_embeddings({0: wav_path}, {0: segs}, extractor)
    seeds = extract_cue_seeds(wav_path, detect_cue_candidates(segs), extractor)

    assert len(captured_calls) == 1
    assert captured_calls[0]["local_strategy"] == FakeLocalStrategy.COPY
    assert captured_calls[0]["savedir"] == str(model_dir)
    assert "0:S01" in clusters
    assert clusters["0:S01"].embedding_model == ECAPA_EMBEDDING_MODEL_ID
    assert len(clusters["0:S01"].embedding) == 192
    assert len(seeds) == 1
    assert seeds[0].name == "徐涛"
    assert seeds[0].embedding_model == ECAPA_EMBEDDING_MODEL_ID


def test_sherpa_onnx_backend_registry_and_utterance_cap(monkeypatch, tmp_path: Path) -> None:
    observed_lengths: list[int] = []

    class FakeStream:
        def __init__(self) -> None:
            self.samples = None

        def accept_waveform(self, _sr: int, samples) -> None:
            observed_lengths.append(len(samples))
            self.samples = samples

        def input_finished(self) -> None:
            return None

    class FakeConfig:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def validate(self) -> bool:
            return True

    class FakeExtractor:
        def __init__(self, config: FakeConfig) -> None:
            self.config = config

        def create_stream(self) -> FakeStream:
            return FakeStream()

        def is_ready(self, _stream: FakeStream) -> bool:
            return True

        def compute(self, _stream: FakeStream):
            vec = np.zeros(192, dtype=np.float32)
            vec[0] = 3.0
            vec[1] = 4.0
            return vec

    fake_sherpa = types.ModuleType("sherpa_onnx")
    fake_sherpa.SpeakerEmbeddingExtractorConfig = FakeConfig
    fake_sherpa.SpeakerEmbeddingExtractor = FakeExtractor
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_sherpa)

    ids = {item["id"] for item in list_voiceprint_backends()}
    assert {"campplus-onnx", "wespeaker-resnet34-lm-onnx", "ecapa-speechbrain"} <= ids

    model_file = tmp_path / "campplus.onnx"
    model_file.write_bytes(b"fake-onnx")
    ext = create_voiceprint_extractor("campplus", model_source=str(model_file), num_threads=3)
    assert isinstance(ext, SherpaOnnxExtractor)
    assert ext.embedder_id == "campplus-onnx"
    assert ext.embedding_model_id == CAMPPLUS_EMBEDDING_MODEL_ID
    assert ext.num_threads == 3

    ext_ws = create_voiceprint_extractor("wespeaker-lm", model_source=str(model_file))
    assert ext_ws.embedding_model_id == WESPEAKER_LM_EMBEDDING_MODEL_ID

    wav_path = tmp_path / "long.wav"
    sf.write(str(wav_path), np.zeros(16000 * 30, dtype=np.float32), 16000, subtype="PCM_16")
    segs = [
        TranscriptSegment(0.0, 25.0, "S01", "一段很长的发言内容。", 0, "0:S01"),
    ]
    clusters = extract_cluster_embeddings_from_audio(wav_path, segs, ext)
    assert "0:S01" in clusters
    assert clusters["0:S01"].embedding_model == CAMPPLUS_EMBEDDING_MODEL_ID
    assert clusters["0:S01"].duration == 10.0
    assert observed_lengths == [16000 * 10]
    assert abs(clusters["0:S01"].embedding[0] - 0.6) < 1e-4
    assert abs(clusters["0:S01"].embedding[1] - 0.8) < 1e-4
    ext.unload()
    assert not ext.is_loaded
