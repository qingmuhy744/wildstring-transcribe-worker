"""Speaker voiceprint extraction (CAM++ / WeSpeaker ONNX & ECAPA), cue seeds, and local naming."""

from __future__ import annotations

import gc
import logging
import os
import re
import urllib.parse
from collections import defaultdict
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import soundfile as sf

from wildstring_transcribe import (
    CAMPPLUS_EMBEDDING_MODEL_ID,
    DEFAULT_CAMPPLUS_MODEL_FILE,
    DEFAULT_CAMPPLUS_URL,
    DEFAULT_ECAPA_SOURCE,
    DEFAULT_VOICEPRINT_BACKEND,
    DEFAULT_WESPEAKER_LM_MODEL_FILE,
    DEFAULT_WESPEAKER_LM_URL,
    ECAPA_EMBEDDING_MODEL_ID,
    WESPEAKER_LM_EMBEDDING_MODEL_ID,
)
from wildstring_transcribe.runtime import (
    clear_device_cache,
    default_cache_dir,
    resolve_model_source,
)
from wildstring_transcribe.schemas import (
    ClusterEmbedding,
    CueCandidate,
    CueSeed,
    TranscriptSegment,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_MAX_PER_SPEAKER = 6
DEFAULT_MAX_UTTERANCE_SEC = 10.0

_VOICEPRINT_ALIASES = {
    "campplus": "campplus-onnx",
    "campplus-onnx": "campplus-onnx",
    "wespeaker-lm": "wespeaker-resnet34-lm-onnx",
    "wespeaker-resnet34-lm-onnx": "wespeaker-resnet34-lm-onnx",
    "ecapa": "ecapa-speechbrain",
    "ecapa-speechbrain": "ecapa-speechbrain",
}

_SELF_INTRO_RE = re.compile(
    r"(?:我是|我叫)"
    r"(?:[^，。！？、,.!?\s]{0,12}?(?:的主播|主播|主持人|制作人|嘉宾))?"
    r"([A-Za-z][A-Za-z0-9._ -]{1,20}|[\u4e00-\u9fff]{2,4})"
    r"(?=[，。！？、,.!?;；：:\s]|$)"
)

_HOST_INTRO_RE = re.compile(
    r"(?:这位是|嘉宾是|欢迎|有请|制作人|主持人)"
    r"([A-Za-z][A-Za-z0-9._ -]{1,20}|[\u4e00-\u9fff]{2,4})"
    r"(?=[，。！？、,.!?;；：:\s]|$)"
)

_CJK_CHARS_RE = re.compile(r"^[\u4e00-\u9fff]{2,4}$")

_LATIN_STOPWORDS = {
    "host",
    "cohost",
    "guest",
    "producer",
    "doctor",
    "phd",
    "ai",
    "ok",
    "okay",
    "yes",
    "no",
    "here",
}

_CJK_STOP_EXACT = {
    "大家",
    "自己",
    "别人",
    "我们",
    "你们",
    "他们",
    "她们",
    "这个",
    "那个",
    "这样",
    "这么",
    "那么",
    "什么",
    "怎么",
    "其实",
    "确实",
    "可能",
    "应该",
    "觉得",
    "感觉",
    "认为",
    "想要",
    "打车",
    "路过",
    "大鼠",
    "神经",
    "外科",
    "内科",
    "医生",
    "老师",
    "博士",
    "教授",
    "学生",
    "记者",
    "律师",
    "主播",
    "嘉宾",
    "外援",
    "听众",
    "朋友",
    "今天",
    "昨天",
    "明天",
    "今年",
    "去年",
    "时候",
    "收听",
    "来到",
    "加入",
    "做客",
    "关注",
    "订阅",
    "点赞",
    "转发",
    "评论",
    "收看",
    "参加",
    "进入",
    "回到",
    "表示",
    "非常",
    "特别",
    "比较",
    "有点",
    "一直",
    "已经",
    "正在",
    "开始",
    "继续",
    "喜欢",
    "希望",
    "知道",
}

_CJK_STOP_SUBSTRINGS = (
    "一个",
    "两个",
    "一位",
    "神经",
    "外科",
    "内科",
    "精神科",
    "医生",
    "地区",
    "大学",
    "公司",
    "团队",
    "节目",
    "播客",
    "模型",
    "系统",
    "打车",
    "路过",
    "大鼠",
    "书里",
    "里头",
    "确实",
    "觉得",
    "感觉",
    "想要",
    "时候",
    "收听",
    "来到",
    "欢迎",
)

_CJK_PREFIX_BLOCK = set(
    "一二两三四五六七八九十零第这那哪什怎为其确可应觉感认想用看听说讲做打去来在从把被给让跟和与或因所但如虽而然比就不还只也都真很挺蛮特非最更太刚正已曾将会能该得没无有"
)

_CJK_SUFFIX_BLOCK = set(
    "的了着过吗呢吧啊呀哦嗯哈嘛啦哇人者们年月日时分秒头里中上下前后做用看听说讲写买吃喝去来在从把被给让跟和与会要想能可有没是都也就才还太真更最"
)


def _is_plausible_person_name(name: str, known_names: set[str]) -> bool:
    candidate = name.strip()
    if not candidate:
        return False
    if candidate in known_names:
        return True

    if _CJK_CHARS_RE.match(candidate):
        if candidate in _CJK_STOP_EXACT:
            return False
        if any(sub in candidate for sub in _CJK_STOP_SUBSTRINGS):
            return False
        if candidate[0] in _CJK_PREFIX_BLOCK or candidate[-1] in _CJK_SUFFIX_BLOCK:
            return False
        return True

    if candidate.lower() in _LATIN_STOPWORDS:
        return False
    return bool(len(candidate) >= 2 and candidate[0].isupper())


@runtime_checkable
class VoiceprintBackend(Protocol):
    """Pluggable speaker embedding extractor interface."""

    embedder_id: str
    embedding_model_id: str

    def embed_waveform(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
    ) -> np.ndarray | None:
        raise NotImplementedError

    def unload(self) -> None:
        raise NotImplementedError


def _download_onnx_model(url: str, dest_path: Path, *, timeout: float = 120.0) -> Path:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
        raise ValueError(f"Unsupported ONNX model URL: {url!r}")

    import httpx

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(f"{dest_path.name}.part")
    LOGGER.info("Downloading voiceprint ONNX model from %s -> %s", url, dest_path)
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            with client.stream("GET", url) as resp:
                if resp.status_code >= 400:
                    raise RuntimeError(f"Failed to download ONNX model ({resp.status_code}): {url}")
                with part_path.open("wb") as fh:
                    for chunk in resp.iter_bytes():
                        if chunk:
                            fh.write(chunk)
        if not part_path.is_file() or part_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded empty ONNX model from {url}")
        part_path.replace(dest_path)
        return dest_path
    except Exception:
        part_path.unlink(missing_ok=True)
        raise


def resolve_onnx_voiceprint_path(
    explicit: str | None,
    *,
    env_var: str,
    filename: str,
    cache_subdir: str = "voiceprint",
) -> Path:
    """Resolve a local ONNX voiceprint model file from CLI arg, env var, or cache dir."""
    for raw in (explicit, os.environ.get(env_var), os.environ.get("WILDSTRING_VOICEPRINT_MODEL")):
        if not raw or not raw.strip():
            continue
        candidate = Path(raw.strip()).expanduser()
        if candidate.is_file():
            return candidate
        if candidate.is_dir():
            nested = candidate / filename
            if nested.is_file():
                return nested
            onnx_files = sorted(candidate.glob("*.onnx"))
            if len(onnx_files) == 1:
                return onnx_files[0]
            return nested
        return candidate

    return default_cache_dir() / cache_subdir / filename


class SherpaOnnxExtractor:
    """Lightweight sherpa-onnx speaker embedding extractor (CAM++ / WeSpeaker, no PyTorch)."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        embedder_id: str = "campplus-onnx",
        embedding_model_id: str = CAMPPLUS_EMBEDDING_MODEL_ID,
        download_url: str | None = DEFAULT_CAMPPLUS_URL,
        num_threads: int = 2,
        provider: str = "cpu",
        auto_download: bool = True,
    ):
        self.model_path = Path(model_path).expanduser()
        self.embedder_id = embedder_id
        self.embedding_model_id = embedding_model_id
        self.download_url = download_url
        self.num_threads = max(1, int(num_threads))
        self.provider = provider
        self.auto_download = bool(auto_download)
        self._extractor: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._extractor is not None

    def _ensure_loaded(self) -> None:
        if self._extractor is not None:
            return
        if not self.model_path.is_file():
            if self.auto_download and self.download_url:
                _download_onnx_model(self.download_url, self.model_path)
            else:
                raise FileNotFoundError(f"ONNX voiceprint model not found: {self.model_path}")

        import sherpa_onnx

        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(self.model_path),
            num_threads=self.num_threads,
            debug=False,
            provider=self.provider,
        )
        if not config.validate():
            raise ValueError(f"Invalid sherpa-onnx speaker model config: {self.model_path}")
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)

    def embed_waveform(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
    ) -> np.ndarray | None:
        """Compute an L2-normalized embedding for a mono waveform clip."""
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=-1, dtype=np.float32)
        if len(arr) < int(0.5 * sample_rate):
            return None

        self._ensure_loaded()
        stream = self._extractor.create_stream()
        stream.accept_waveform(int(sample_rate), np.ascontiguousarray(arr, dtype=np.float32))
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            return None
        vec = np.asarray(self._extractor.compute(stream), dtype=np.float32).reshape(-1)
        if vec.ndim != 1 or vec.size == 0 or not np.all(np.isfinite(vec)):
            return None
        norm = float(np.linalg.norm(vec))
        if not np.isfinite(norm) or norm <= 1e-12:
            return None
        return (vec / norm).astype(np.float32)

    def unload(self) -> None:
        self._extractor = None
        gc.collect()


class EcapaExtractor:
    """Lazy-loading SpeechBrain ECAPA-TDNN 192-d speaker embedding extractor."""

    embedder_id = "ecapa-speechbrain"

    def __init__(
        self,
        model_source: str = DEFAULT_ECAPA_SOURCE,
        *,
        device: str = "cpu",
        embedding_model_id: str = ECAPA_EMBEDDING_MODEL_ID,
    ):
        self.model_source = str(model_source)
        self.device = device
        self.embedding_model_id = embedding_model_id
        self._classifier: Any = None
        self._torch: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._classifier is not None

    def _ensure_loaded(self) -> None:
        if self._classifier is not None:
            return
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        expanded = Path(self.model_source).expanduser()
        if expanded.is_dir():
            source = str(expanded)
            savedir = str(expanded)
        else:
            source = self.model_source
            savedir = str(default_cache_dir() / "spkrec-ecapa-voxceleb")

        run_device = "cuda:0" if self.device == "cuda" else self.device
        self._classifier = EncoderClassifier.from_hparams(
            source=source,
            savedir=savedir,
            run_opts={"device": run_device},
            local_strategy=LocalStrategy.COPY,
        )
        self._torch = torch

    def embed_waveform(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
    ) -> np.ndarray | None:
        """Compute L2-normalized 192-d embedding for a mono waveform clip."""
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=-1, dtype=np.float32)
        if len(arr) < int(0.5 * sample_rate):
            return None

        self._ensure_loaded()
        torch = self._torch
        tensor = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0).to(self.device)
        if sample_rate != 16000:
            import torchaudio

            tensor = torchaudio.functional.resample(tensor, sample_rate, 16000)

        with torch.inference_mode():
            raw = self._classifier.encode_batch(tensor)
        vec = raw.squeeze().detach().float().cpu().numpy()
        if vec.ndim != 1 or not np.all(np.isfinite(vec)):
            return None
        norm = float(np.linalg.norm(vec))
        if not np.isfinite(norm) or norm <= 1e-12:
            return None
        return (vec / norm).astype(np.float32)

    def unload(self) -> None:
        torch = self._torch
        self._classifier = None
        gc.collect()
        clear_device_cache(self.device, torch_module=torch)


def normalize_voiceprint_backend(backend: str | None) -> str:
    """Resolve canonical voiceprint backend ID from user or alias input."""
    key = (backend or DEFAULT_VOICEPRINT_BACKEND).strip().lower()
    if key not in _VOICEPRINT_ALIASES:
        supported = ", ".join(sorted(set(_VOICEPRINT_ALIASES.values())))
        raise ValueError(f"Unknown voiceprint backend {backend!r}; supported: {supported}")
    return _VOICEPRINT_ALIASES[key]


def list_voiceprint_backends() -> list[dict[str, Any]]:
    """Return metadata for supported voiceprint extractors."""
    return [
        {
            "id": "campplus-onnx",
            "aliases": ["campplus"],
            "embedding_model": CAMPPLUS_EMBEDDING_MODEL_ID,
            "dim": 192,
            "runtime": "sherpa-onnx",
            "default": True,
            "description": "3D-Speaker CAM++ zh-cn 192-d ONNX embeddings (recommended, lightweight CPU)",
        },
        {
            "id": "wespeaker-resnet34-lm-onnx",
            "aliases": ["wespeaker-lm"],
            "embedding_model": WESPEAKER_LM_EMBEDDING_MODEL_ID,
            "dim": 256,
            "runtime": "sherpa-onnx",
            "default": False,
            "description": "WeSpeaker CN-Celeb ResNet34-LM 256-d ONNX embeddings (high Opus robustness)",
        },
        {
            "id": "ecapa-speechbrain",
            "aliases": ["ecapa"],
            "embedding_model": ECAPA_EMBEDDING_MODEL_ID,
            "dim": 192,
            "runtime": "speechbrain",
            "default": False,
            "description": "SpeechBrain ECAPA-TDNN VoxCeleb 192-d PyTorch embeddings (optional compat)",
        },
    ]


def create_voiceprint_extractor(
    backend: str = DEFAULT_VOICEPRINT_BACKEND,
    *,
    model_source: str | None = None,
    device: str = "cpu",
    num_threads: int = 2,
    auto_download: bool = True,
) -> VoiceprintBackend:
    """Instantiate a registered VoiceprintBackend."""
    canonical = normalize_voiceprint_backend(backend)
    if canonical == "campplus-onnx":
        model_path = resolve_onnx_voiceprint_path(
            model_source,
            env_var="WILDSTRING_CAMPPLUS_MODEL",
            filename=DEFAULT_CAMPPLUS_MODEL_FILE,
        )
        return SherpaOnnxExtractor(
            model_path,
            embedder_id="campplus-onnx",
            embedding_model_id=CAMPPLUS_EMBEDDING_MODEL_ID,
            download_url=DEFAULT_CAMPPLUS_URL,
            num_threads=num_threads,
            auto_download=auto_download,
        )
    if canonical == "wespeaker-resnet34-lm-onnx":
        model_path = resolve_onnx_voiceprint_path(
            model_source,
            env_var="WILDSTRING_WESPEAKER_MODEL",
            filename=DEFAULT_WESPEAKER_LM_MODEL_FILE,
        )
        return SherpaOnnxExtractor(
            model_path,
            embedder_id="wespeaker-resnet34-lm-onnx",
            embedding_model_id=WESPEAKER_LM_EMBEDDING_MODEL_ID,
            download_url=DEFAULT_WESPEAKER_LM_URL,
            num_threads=num_threads,
            auto_download=auto_download,
        )

    resolved = resolve_model_source(
        model_source,
        env_var="WILDSTRING_ECAPA_MODEL",
        cache_subdir="spkrec-ecapa-voxceleb",
        default_repo_id=DEFAULT_ECAPA_SOURCE,
    )
    return EcapaExtractor(resolved, device=device)


def extract_cluster_embeddings(
    chunk_wavs: dict[int, Path],
    chunk_segments: dict[int, list[TranscriptSegment]],
    extractor: VoiceprintBackend,
    *,
    min_sec: float = 0.7,
    max_per_speaker: int = DEFAULT_MAX_PER_SPEAKER,
    max_utterance_sec: float | None = DEFAULT_MAX_UTTERANCE_SEC,
) -> dict[str, ClusterEmbedding]:
    """Extract duration-weighted L2-normalized centroids for each (chunk, speaker) cluster."""
    out: dict[str, ClusterEmbedding] = {}

    for chunk_idx in sorted(chunk_wavs.keys()):
        wav_path = chunk_wavs[chunk_idx]
        segs = chunk_segments.get(chunk_idx, [])
        groups: dict[str, list[TranscriptSegment]] = defaultdict(list)
        for seg in segs:
            if seg.end - seg.start >= min_sec:
                groups[seg.speaker].append(seg)
        if not groups:
            continue

        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=-1, dtype=np.float32)

        for spk, items in sorted(groups.items()):
            items.sort(key=lambda s: -(s.end - s.start))
            selected = items[:max_per_speaker]
            vecs: list[np.ndarray] = []
            weights: list[float] = []

            for seg in selected:
                clip_end = (
                    min(float(seg.end), float(seg.start) + max_utterance_sec)
                    if max_utterance_sec is not None and max_utterance_sec > 0
                    else float(seg.end)
                )
                start_frame = max(0, min(len(audio), int(seg.start * sr)))
                end_frame = max(start_frame, min(len(audio), int(clip_end * sr)))
                snippet = audio[start_frame:end_frame]
                vec = extractor.embed_waveform(snippet, sample_rate=sr)
                if vec is None:
                    continue
                vecs.append(vec)
                weights.append(max(0.1, float(clip_end - seg.start)))

            if not vecs:
                continue

            centroid = np.average(np.stack(vecs), axis=0, weights=weights)
            norm = float(np.linalg.norm(centroid))
            if not np.isfinite(norm) or norm <= 1e-12:
                continue
            centroid = centroid / norm
            cluster_id = f"{chunk_idx}:{spk}"
            out[cluster_id] = ClusterEmbedding(
                cluster_id=cluster_id,
                chunk=chunk_idx,
                speaker=spk,
                n=len(vecs),
                duration=round(float(sum(weights)), 1),
                embedding=[round(float(x), 6) for x in centroid],
                embedding_model=extractor.embedding_model_id,
            )

    return out


def _raw_speaker_label(cluster_id: str, fallback: str) -> str:
    if ":" in cluster_id:
        _, spk = cluster_id.split(":", 1)
        if spk:
            return spk
    return fallback


def extract_cluster_embeddings_from_audio(
    full_wav: Path,
    segments: list[TranscriptSegment],
    extractor: VoiceprintBackend,
    *,
    min_sec: float = 0.7,
    max_per_speaker: int = DEFAULT_MAX_PER_SPEAKER,
    max_utterance_sec: float | None = DEFAULT_MAX_UTTERANCE_SEC,
) -> dict[str, ClusterEmbedding]:
    """Extract duration-weighted cluster centroids directly from global segments and full WAV."""
    groups: dict[str, list[TranscriptSegment]] = defaultdict(list)
    for seg in segments:
        if seg.end - seg.start >= min_sec:
            groups[_speaker_identity(seg)].append(seg)
    if not groups:
        return {}

    out: dict[str, ClusterEmbedding] = {}
    with sf.SoundFile(str(full_wav), mode="r") as reader:
        sr = reader.samplerate
        total_frames = reader.frames

        for cid, items in sorted(groups.items()):
            items.sort(key=lambda s: -(s.end - s.start))
            selected = items[:max_per_speaker]
            vecs: list[np.ndarray] = []
            weights: list[float] = []

            for seg in selected:
                clip_end = (
                    min(float(seg.end), float(seg.start) + max_utterance_sec)
                    if max_utterance_sec is not None and max_utterance_sec > 0
                    else float(seg.end)
                )
                start_frame = max(0, min(total_frames, int(seg.start * sr)))
                end_frame = max(start_frame, min(total_frames, int(clip_end * sr)))
                if end_frame <= start_frame:
                    continue
                reader.seek(start_frame)
                snippet = reader.read(end_frame - start_frame, dtype="float32", always_2d=False)
                vec = extractor.embed_waveform(snippet, sample_rate=sr)
                if vec is None:
                    continue
                vecs.append(vec)
                weights.append(max(0.1, float(clip_end - seg.start)))

            if not vecs:
                continue

            centroid = np.average(np.stack(vecs), axis=0, weights=weights)
            norm = float(np.linalg.norm(centroid))
            if not np.isfinite(norm) or norm <= 1e-12:
                continue
            centroid = centroid / norm
            first = selected[0]
            out[cid] = ClusterEmbedding(
                cluster_id=cid,
                chunk=first.chunk if first.chunk is not None else 0,
                speaker=_raw_speaker_label(cid, first.speaker),
                n=len(vecs),
                duration=round(float(sum(weights)), 1),
                embedding=[round(float(x), 6) for x in centroid],
                embedding_model=extractor.embedding_model_id,
            )

    return out


def _speaker_identity(seg: TranscriptSegment) -> str:
    if seg.cluster_id:
        return seg.cluster_id
    if seg.chunk is not None:
        return f"{seg.chunk}:{seg.speaker}"
    return seg.speaker


def detect_cue_candidates(
    segments: list[TranscriptSegment],
    *,
    known_names: list[str] | None = None,
    host_intro_window_sec: float = 60.0,
    min_cue_duration_sec: float = 0.5,
) -> list[CueCandidate]:
    """Detect self-introduction and host-introduction cues without polluting clusters."""
    known_set = {str(n).strip() for n in (known_names or []) if str(n).strip()}
    best_by_name: dict[str, CueCandidate] = {}

    def _consider(cand: CueCandidate) -> None:
        prev = best_by_name.get(cand.name)
        if prev is None:
            best_by_name[cand.name] = cand
            return
        if prev.kind == "host" and cand.kind == "self":
            best_by_name[cand.name] = cand
        elif prev.kind == cand.kind and cand.start < prev.start:
            best_by_name[cand.name] = cand

    for idx, seg in enumerate(segments):
        seg_dur = seg.end - seg.start
        if seg_dur < min_cue_duration_sec:
            continue

        for m in _SELF_INTRO_RE.finditer(seg.text):
            name = m.group(1).strip()
            if not _is_plausible_person_name(name, known_set):
                continue
            _consider(
                CueCandidate(
                    name=name,
                    kind="self",
                    start=seg.start,
                    end=seg.end,
                    chunk=seg.chunk,
                    speaker=seg.speaker,
                    cluster_id=seg.cluster_id,
                    text=seg.text,
                )
            )

        cue_identity = _speaker_identity(seg)
        for m in _HOST_INTRO_RE.finditer(seg.text):
            name = m.group(1).strip()
            if not _is_plausible_person_name(name, known_set):
                continue
            for nxt in segments[idx + 1 :]:
                if nxt.start - seg.end > host_intro_window_sec:
                    break
                if nxt.start < seg.start:
                    continue
                if _speaker_identity(nxt) == cue_identity:
                    continue
                if nxt.end - nxt.start < max(1.5, min_cue_duration_sec):
                    continue
                _consider(
                    CueCandidate(
                        name=name,
                        kind="host",
                        start=nxt.start,
                        end=nxt.end,
                        chunk=nxt.chunk,
                        speaker=nxt.speaker,
                        cluster_id=nxt.cluster_id,
                        text=nxt.text,
                    )
                )
                break

    return sorted(best_by_name.values(), key=lambda c: (c.start, c.end, c.name))


def extract_cue_seeds(
    full_wav: Path,
    candidates: list[CueCandidate],
    extractor: VoiceprintBackend,
    *,
    max_snippet_sec: float = 20.0,
) -> list[CueSeed]:
    """Extract isolated single-utterance ECAPA embeddings for each cue candidate."""
    if not candidates:
        return []

    seeds: list[CueSeed] = []
    with sf.SoundFile(str(full_wav), mode="r") as reader:
        sr = reader.samplerate
        total_frames = reader.frames
        for cand in candidates:
            clip_end = min(float(cand.end), float(cand.start) + max_snippet_sec)
            start_frame = max(0, min(total_frames, int(round(cand.start * sr))))
            end_frame = max(start_frame, min(total_frames, int(round(clip_end * sr))))
            if end_frame <= start_frame:
                continue
            reader.seek(start_frame)
            audio = reader.read(end_frame - start_frame, dtype="float32", always_2d=False)
            vec = extractor.embed_waveform(audio, sample_rate=sr)
            if vec is None:
                continue
            seeds.append(
                CueSeed(
                    name=cand.name,
                    kind=cand.kind,
                    start=round(float(cand.start), 3),
                    end=round(float(cand.end), 3),
                    chunk=cand.chunk,
                    speaker=cand.speaker,
                    cluster_id=cand.cluster_id,
                    text=cand.text,
                    embedding=[round(float(x), 6) for x in vec],
                    embedding_model=extractor.embedding_model_id,
                )
            )
    return seeds


def _to_unit_vector(values: list[float]) -> np.ndarray | None:
    if not values:
        return None
    vec = np.asarray(values, dtype=np.float32)
    if vec.ndim != 1 or not np.all(np.isfinite(vec)):
        return None
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= 1e-12:
        return None
    return vec / norm


def resolve_local_speakers(
    segments: list[TranscriptSegment],
    cluster_embeddings: dict[str, ClusterEmbedding],
    cue_seeds: list[CueSeed],
    *,
    seed_threshold: float = 0.60,
    cluster_threshold: float = 0.68,
) -> tuple[list[TranscriptSegment], dict[str, str]]:
    """Map local chunk clusters to cue names or episode-stable fallback speaker labels."""
    seed_vecs: list[tuple[str, np.ndarray]] = []
    for seed in cue_seeds:
        vec = _to_unit_vector(seed.embedding)
        if vec is not None:
            seed_vecs.append((seed.name, vec))

    cluster_vecs: dict[str, np.ndarray] = {}
    for cid, ce in cluster_embeddings.items():
        vec = _to_unit_vector(ce.embedding)
        if vec is not None:
            cluster_vecs[cid] = vec

    cluster_map: dict[str, str] = {}
    if seed_vecs:
        for cid, vec in cluster_vecs.items():
            best_score = -1.0
            best_name = ""
            for s_name, s_vec in seed_vecs:
                score = float(np.dot(vec, s_vec))
                if score > best_score:
                    best_score = score
                    best_name = s_name
            if best_score >= seed_threshold and best_name:
                cluster_map[cid] = best_name

    unmatched = [
        ce
        for cid, ce in cluster_embeddings.items()
        if cid not in cluster_map and cid in cluster_vecs
    ]
    unmatched.sort(key=lambda ce: (-ce.duration, ce.cluster_id))

    unnamed_groups: list[tuple[str, np.ndarray, float]] = []
    next_idx = 1
    for ce in unmatched:
        vec = cluster_vecs[ce.cluster_id]
        best_idx = -1
        best_score = -1.0
        for g_idx, (_, g_vec, _) in enumerate(unnamed_groups):
            score = float(np.dot(vec, g_vec))
            if score > best_score:
                best_score = score
                best_idx = g_idx

        weight = max(float(ce.duration), 0.5)
        if best_idx >= 0 and best_score >= cluster_threshold:
            label, g_vec, g_weight = unnamed_groups[best_idx]
            cluster_map[ce.cluster_id] = label
            combined = g_vec * g_weight + vec * weight
            norm = float(np.linalg.norm(combined))
            new_vec = (combined / norm).astype(np.float32) if norm > 1e-12 else g_vec
            unnamed_groups[best_idx] = (label, new_vec, g_weight + weight)
        else:
            label = f"说话人 {next_idx}"
            next_idx += 1
            cluster_map[ce.cluster_id] = label
            unnamed_groups.append((label, vec, weight))

    resolved_segments: list[TranscriptSegment] = []
    for seg in segments:
        cid = _speaker_identity(seg)
        if cid not in cluster_map:
            cluster_map[cid] = f"说话人 {next_idx}"
            next_idx += 1
        resolved_segments.append(
            TranscriptSegment(
                start=seg.start,
                end=seg.end,
                speaker=cluster_map[cid],
                text=seg.text,
                chunk=seg.chunk,
                cluster_id=seg.cluster_id,
                confidence=seg.confidence,
            )
        )

    return resolved_segments, cluster_map
