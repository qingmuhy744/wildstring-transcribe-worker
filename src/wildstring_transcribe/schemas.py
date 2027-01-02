"""Pure data schemas and WildString serialization helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

from wildstring_transcribe import EMBEDDING_MODEL_ID, PROTOCOL_VERSION

EBOOK_JOB_TYPES = ("ebook_tts", "ebook_translate")


def ebook_model_id(value: object) -> str:
    model = value.strip() if isinstance(value, str) else ""
    if not model or "\x00" in model or len(model.encode("utf-8")) > 256:
        raise ValueError("Expected a model ID of 1–256 UTF-8 bytes without NUL")
    return model


@dataclass(slots=True)
class ChunkSpec:
    """Single audio chunk slice plan with overlap and cut boundaries."""

    index: int
    start: float
    duration: float
    cut_start: float
    cut_end: float
    silence_cut: bool
    max_new_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "start": self.start,
            "duration": self.duration,
            "cut_start": self.cut_start,
            "cut_end": self.cut_end,
            "silence_cut": self.silence_cut,
            "max_new_tokens": self.max_new_tokens,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChunkSpec:
        return cls(
            index=int(data["index"]),
            start=float(data["start"]),
            duration=float(data["duration"]),
            cut_start=float(data["cut_start"]),
            cut_end=float(data["cut_end"]),
            silence_cut=bool(data["silence_cut"]),
            max_new_tokens=int(data["max_new_tokens"]),
        )


@dataclass(slots=True)
class ChunkPlan:
    """Full episode chunking plan."""

    source: str
    source_duration: float
    target_sec: float
    overlap_sec: float
    merge_overlap_sec: float
    cut_points: list[float]
    silence_count: int
    chunks: list[ChunkSpec]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "source_duration": self.source_duration,
            "target_sec": self.target_sec,
            "overlap_sec": self.overlap_sec,
            "merge_overlap_sec": self.merge_overlap_sec,
            "cut_points": list(self.cut_points),
            "silence_count": self.silence_count,
            "chunks": [c.to_dict() for c in self.chunks],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChunkPlan:
        return cls(
            source=str(data["source"]),
            source_duration=float(data["source_duration"]),
            target_sec=float(data["target_sec"]),
            overlap_sec=float(data["overlap_sec"]),
            merge_overlap_sec=float(
                data.get("merge_overlap_sec", float(data["overlap_sec"]) * 2.0)
            ),
            cut_points=[float(x) for x in data.get("cut_points", [])],
            silence_count=int(data.get("silence_count", 0)),
            chunks=[ChunkSpec.from_dict(c) for c in data.get("chunks", [])],
        )


@dataclass(slots=True, frozen=True)
class TranscriptSegment:
    """Normalized diarized transcript segment."""

    start: float
    end: float
    speaker: str
    text: str
    chunk: int | None = None
    cluster_id: str | None = None
    confidence: float | None = None

    def to_player_dict(self) -> dict[str, Any]:
        return {
            "start": round(float(self.start), 3),
            "end": round(float(self.end), 3),
            "speaker": str(self.speaker),
            "text": str(self.text).strip(),
        }

    def to_protocol_dict(self) -> dict[str, Any]:
        out = self.to_player_dict()
        if self.chunk is not None:
            out["chunk"] = self.chunk
        if self.cluster_id is not None:
            out["cluster_id"] = self.cluster_id
        if self.confidence is not None:
            out["confidence"] = round(float(self.confidence), 4)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TranscriptSegment:
        raw_chunk = data.get("chunk")
        raw_cluster = data.get("cluster_id")
        raw_conf = data.get("confidence")
        return cls(
            start=float(data["start"]),
            end=float(data["end"]),
            speaker=str(data.get("speaker") or "说话人"),
            text=str(data.get("text") or "").strip(),
            chunk=int(raw_chunk) if raw_chunk is not None else None,
            cluster_id=str(raw_cluster) if raw_cluster else None,
            confidence=float(raw_conf) if raw_conf is not None else None,
        )


@dataclass(slots=True)
class ClusterEmbedding:
    """Duration-weighted L2-normalized speaker centroid for a single chunk cluster."""

    cluster_id: str
    chunk: int
    speaker: str
    n: int
    duration: float
    embedding: list[float]
    embedding_model: str = EMBEDDING_MODEL_ID

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "chunk": self.chunk,
            "speaker": self.speaker,
            "n": self.n,
            "duration": self.duration,
            "embedding": list(self.embedding),
            "embedding_model": self.embedding_model,
        }


@dataclass(slots=True, frozen=True)
class CueCandidate:
    """Detected self-introduction or host-introduction cue in transcript text."""

    name: str
    kind: str
    start: float
    end: float
    chunk: int | None
    speaker: str
    cluster_id: str | None
    text: str


@dataclass(slots=True)
class CueSeed:
    """Single-utterance voiceprint seed anchored to a detected name cue."""

    name: str
    kind: str
    start: float
    end: float
    chunk: int | None
    speaker: str
    cluster_id: str | None
    text: str
    embedding: list[float]
    embedding_model: str = EMBEDDING_MODEL_ID

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "start": self.start,
            "end": self.end,
            "chunk": self.chunk,
            "speaker": self.speaker,
            "cluster_id": self.cluster_id,
            "text": self.text,
            "embedding": list(self.embedding),
            "embedding_model": self.embedding_model,
        }


@dataclass(slots=True)
class ChunkMetric:
    """Per-chunk inference metrics."""

    index: int
    duration_sec: float
    wall_sec: float
    prompt_tokens: int
    generated_tokens: int
    max_new_tokens: int
    segment_count: int
    retry_count: int = 0
    anomaly_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "index": self.index,
            "duration_sec": round(float(self.duration_sec), 3),
            "wall_sec": round(float(self.wall_sec), 3),
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "max_new_tokens": self.max_new_tokens,
            "segment_count": self.segment_count,
        }
        if self.retry_count > 0:
            out["retry_count"] = int(self.retry_count)
        if self.anomaly_reason is not None:
            out["anomaly_reason"] = self.anomaly_reason
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChunkMetric:
        return cls(
            index=int(data["index"]),
            duration_sec=float(data["duration_sec"]),
            wall_sec=float(data["wall_sec"]),
            prompt_tokens=int(data["prompt_tokens"]),
            generated_tokens=int(data["generated_tokens"]),
            max_new_tokens=int(data["max_new_tokens"]),
            segment_count=int(data["segment_count"]),
            retry_count=int(data.get("retry_count") or 0),
            anomaly_reason=(
                str(data["anomaly_reason"]) if data.get("anomaly_reason") is not None else None
            ),
        )


@dataclass(slots=True)
class EngineResult:
    """Normalized intermediate output produced by any TranscriptionEngine."""

    segments: list[TranscriptSegment]
    transcription_model: str
    backend_name: str
    total_chunks: int = 1
    chunk_metrics: list[ChunkMetric] = field(default_factory=list)
    chunk_plan: ChunkPlan | None = None
    stage_seconds: dict[str, float] = field(default_factory=dict)


class JobCancelledError(RuntimeError):
    """Raised when the server cancels a job or revokes its active lease."""


class AudioTruncatedError(RuntimeError):
    """Raised when normalized audio duration is severely shorter than expected."""


@dataclass(slots=True)
class PipelineMetrics:
    """Summary metrics for a transcription or voiceprint job."""

    audio_duration_sec: float
    total_chunks: int
    elapsed_sec: float
    realtime_factor: float
    backend: str
    device: str
    dtype: str
    transcription_model: str | None
    embedding_model: str | None
    peak_vram_mib: int | None
    chunk_metrics: list[ChunkMetric] = field(default_factory=list)
    embedding_dim: int | None = None
    audio_source: str = "local"
    downloaded_bytes: int | None = None
    audio_sha256: str | None = None
    stage_seconds: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "audio_duration_sec": round(float(self.audio_duration_sec), 3),
            "total_chunks": self.total_chunks,
            "elapsed_sec": round(float(self.elapsed_sec), 3),
            "realtime_factor": round(float(self.realtime_factor), 2),
            "backend": self.backend,
            "device": self.device,
            "dtype": self.dtype,
            "transcription_model": self.transcription_model,
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
            "audio_source": self.audio_source,
            "downloaded_bytes": self.downloaded_bytes,
            "audio_sha256": self.audio_sha256,
            "peak_vram_mib": self.peak_vram_mib,
            "chunk_metrics": [m.to_dict() for m in self.chunk_metrics],
        }
        if self.stage_seconds:
            out["stage_seconds"] = {
                str(k): round(float(v), 3) for k, v in self.stage_seconds.items()
            }
        return out


@dataclass(slots=True)
class CompletePayload:
    """Structured output returned locally or uploaded via Worker Protocol v1."""

    protocol_version: int
    transcription_model: str | None
    embedding_model: str | None
    segments: list[TranscriptSegment]
    cluster_embeddings: dict[str, ClusterEmbedding]
    cue_seeds: list[CueSeed]
    metrics: PipelineMetrics
    job_type: str = "transcribe"
    worker_name: str | None = None
    speaker_map: dict[str, str] | None = None
    chunk_plan: ChunkPlan | None = None
    lyrics_result: dict[str, Any] | None = None

    def to_worker_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "protocol_version": int(self.protocol_version or PROTOCOL_VERSION),
            "job_type": self.job_type,
            "transcription_model": self.transcription_model,
            "embedding_model": self.embedding_model,
            "segments": [s.to_protocol_dict() for s in self.segments],
            "cluster_embeddings": {k: v.to_dict() for k, v in self.cluster_embeddings.items()},
            "cue_seeds": [c.to_dict() for c in self.cue_seeds],
            "metrics": self.metrics.to_dict(),
        }
        if self.worker_name is not None:
            payload["worker_name"] = self.worker_name
        if self.lyrics_result is not None:
            payload["lyrics_result"] = self.lyrics_result
        return payload

    def to_local_dict(self) -> dict[str, Any]:
        payload = self.to_worker_dict()
        payload["speaker_map"] = dict(self.speaker_map or {})
        payload["chunks"] = self.chunk_plan.to_dict() if self.chunk_plan is not None else None
        return payload


@dataclass(slots=True, frozen=True)
class TextEmbedItem:
    id: str
    text: str
    purpose: Literal["query", "document"]
    instruction: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TextEmbedItem:
        if not isinstance(data, dict):
            raise ValueError("Each text_embed item must be an object")
        item_id, text = data.get("id"), data.get("text")
        purpose, instruction = data.get("purpose"), data.get("instruction")
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError("text_embed requires a non-empty string id")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text_embed requires non-empty text")
        if purpose not in ("query", "document"):
            raise ValueError("text_embed purpose must be query or document")
        if instruction is not None and not isinstance(instruction, str):
            raise ValueError("text_embed instruction must be a string")
        return cls(item_id, text, purpose, instruction)


@dataclass(slots=True)
class TextEmbedPayload:
    worker_name: str
    embedding_model: str
    embedding_dim: int
    vectors: list[dict[str, Any]]
    elapsed_sec: float
    peak_vram_mib: int | None

    def to_worker_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": PROTOCOL_VERSION,
            "job_type": "text_embed",
            "worker_name": self.worker_name,
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
            "vectors": self.vectors,
            "metrics": {
                "elapsed_sec": round(self.elapsed_sec, 6),
                "item_count": len(self.vectors),
                "peak_vram_mib": self.peak_vram_mib,
            },
        }


@dataclass(slots=True)
class EbookPayload:
    job_type: str
    worker_name: str
    result: dict[str, str | int]
    elapsed_sec: float
    peak_vram_mib: int | None

    def to_worker_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": PROTOCOL_VERSION,
            "job_type": self.job_type,
            "worker_name": self.worker_name,
            **self.result,
            "metrics": {
                "elapsed_sec": round(self.elapsed_sec, 6),
                "peak_vram_mib": self.peak_vram_mib,
            },
        }


@dataclass(slots=True)
class ClaimedJob:
    """Job leased from a WildString server."""

    job_id: str
    episode_id: str
    source_audio_url: str | None
    nas_audio_url: str | None
    hotwords: list[str] = field(default_factory=list)
    chunk_target_sec: float | None = None
    lease_sec: int = 600
    prompt: str | None = None
    audio_fetch_mode: str = "source_first"
    audio_sha256: str | None = None
    audio_duration_sec: float | None = None
    job_type: str = "transcribe"
    extract_voiceprints: bool = True
    input_segments: list[TranscriptSegment] = field(default_factory=list)
    language: str | None = None
    extra_options: dict[str, Any] = field(default_factory=dict)
    lyrics_text: str | None = None
    lyrics_line_ids: list[str] = field(default_factory=list)
    lyrics_mode: str = "align"
    lyrics_bilingual_interleaved: bool = False
    lyrics_lead_ms: int = 0
    track_id: str | None = None
    track_title: str | None = None
    track_artists: list[str] = field(default_factory=list)
    items: list[TextEmbedItem] = field(default_factory=list)
    text: str = ""
    voice_id: str = ""
    tts_model: str = ""
    target_lang: str = ""
    translation_model: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClaimedJob:
        raw_job_id = data.get("job_id") or data.get("id")
        if not raw_job_id:
            raise ValueError("Claimed job payload missing 'job_id'")
        job_type = str(data.get("job_type") or "transcribe").strip().lower()
        if job_type in EBOOK_JOB_TYPES:
            text, lease = data.get("text"), data.get("lease_sec")
            if not isinstance(text, str) or not text.strip() or "\x00" in text:
                raise ValueError(f"{job_type} requires non-empty paragraph text")
            if type(lease) is not int or lease <= 0:
                raise ValueError(f"{job_type} requires a positive lease_sec")
            job = cls(
                job_id=str(raw_job_id),
                job_type=job_type,
                lease_sec=lease,
                text=text,
                episode_id="",
                source_audio_url=None,
                nas_audio_url=None,
                audio_fetch_mode="none",
                extract_voiceprints=False,
            )
            if job_type == "ebook_tts":
                from wildstring_transcribe.ebook_tts import BUNDLED_VOICE_IDS, VOICE_PRESETS

                voice = data.get("voice_id")
                if not isinstance(voice, str) or (
                    voice not in VOICE_PRESETS and voice not in BUNDLED_VOICE_IDS
                ):
                    raise ValueError("Invalid ebook_tts voice_id")
                job.voice_id = voice
                job.tts_model = ebook_model_id(data.get("tts_model"))
            else:
                target = data.get("target_lang")
                if target not in ("zh-CN", "en"):
                    raise ValueError("Invalid ebook_translate target_lang")
                job.target_lang = target
                job.translation_model = ebook_model_id(data.get("translation_model"))
            return job
        if job_type not in {"transcribe", "voiceprint_only", "lyrics_align", "text_embed"}:
            raise ValueError(f"Unsupported job_type: {job_type!r}")
        raw_track_id = data.get("track_id")
        track_id = str(raw_track_id).strip() if raw_track_id and str(raw_track_id).strip() else None
        raw_episode_id = data.get("episode_id") or (
            track_id if job_type == "lyrics_align" else None
        )
        if data.get("book_id") is not None:
            chapter = data.get("chapter_index")
            if (
                job_type != "transcribe"
                or raw_episode_id
                or track_id
                or not data["book_id"]
                or type(chapter) is not int
                or chapter < 0
                or data.get("audio_fetch_mode") != "nas_only"
                or not data.get("nas_audio_url")
                or data.get("source_audio_url")
                or data.get("extract_voiceprints") is not False
            ):
                raise ValueError("Invalid audiobook chapter target")
            # Use the existing ASR pipeline's local display label. Results are bound to job_id.
            raw_episode_id = f"book:{data['book_id']}:{chapter}"
        if job_type == "text_embed":
            raw_items = data.get("items")
            if not isinstance(raw_items, list) or not raw_items:
                raise ValueError("text_embed requires a non-empty items array")
            items = [TextEmbedItem.from_dict(item) for item in raw_items]
            if len({item.id for item in items}) != len(items):
                raise ValueError("text_embed item ids must be unique within a job")
            return cls(
                job_id=str(raw_job_id),
                job_type=job_type,
                lease_sec=int(data.get("lease_sec") or 600),
                items=items,
                episode_id="",
                source_audio_url=None,
                nas_audio_url=None,
                audio_fetch_mode="none",
                extract_voiceprints=False,
            )
        if not raw_episode_id:
            missing = "'track_id'" if job_type == "lyrics_align" else "'episode_id'"
            raise ValueError(f"Claimed job payload missing {missing}")
        chunk_target = data.get("chunk_target_sec")
        fetch_mode = str(data.get("audio_fetch_mode") or "source_first").strip().lower()
        if fetch_mode not in {"source_first", "nas_only"}:
            fetch_mode = "source_first"
        raw_sha = data.get("audio_sha256")
        audio_sha256 = str(raw_sha).strip().lower() if raw_sha and str(raw_sha).strip() else None
        raw_dur = data.get("audio_duration_sec")
        audio_duration_sec = float(raw_dur) if raw_dur is not None else None
        raw_extract_vp = data.get("extract_voiceprints")
        extract_voiceprints = True if raw_extract_vp is None else bool(raw_extract_vp)
        raw_input_segs = data.get("input_segments") or []
        input_segments = [
            TranscriptSegment.from_dict(item) for item in raw_input_segs if isinstance(item, dict)
        ]
        raw_extra = data.get("extra_options")
        extra_options = dict(raw_extra) if isinstance(raw_extra, dict) else {}
        raw_lang = data.get("language")
        language = str(raw_lang).strip() if raw_lang and str(raw_lang).strip() else None
        raw_lyrics = data.get("lyrics_text")
        lyrics_text = (
            str(raw_lyrics) if isinstance(raw_lyrics, str) and raw_lyrics.strip() else None
        )
        raw_line_ids = data.get("lyrics_line_ids") or []
        lyrics_line_ids = (
            [str(lid).strip() for lid in raw_line_ids] if isinstance(raw_line_ids, list) else []
        )
        lyrics_mode = str(data.get("lyrics_mode") or "align").strip().lower()
        if lyrics_mode not in {"align", "calibrate"}:
            lyrics_mode = "align"
        raw_artists = data.get("track_artists") or []
        track_artists = (
            [str(a).strip() for a in raw_artists if str(a).strip()]
            if isinstance(raw_artists, list)
            else []
        )
        return cls(
            job_id=str(raw_job_id),
            episode_id=str(raw_episode_id),
            source_audio_url=(
                str(data["source_audio_url"]) if data.get("source_audio_url") else None
            ),
            nas_audio_url=str(data["nas_audio_url"]) if data.get("nas_audio_url") else None,
            hotwords=[str(w).strip() for w in (data.get("hotwords") or []) if str(w).strip()],
            chunk_target_sec=float(chunk_target) if chunk_target is not None else None,
            lease_sec=int(data.get("lease_sec") or 600),
            prompt=str(data["prompt"]) if data.get("prompt") else None,
            audio_fetch_mode=fetch_mode,
            audio_sha256=audio_sha256,
            audio_duration_sec=audio_duration_sec,
            job_type=job_type,
            extract_voiceprints=extract_voiceprints,
            input_segments=input_segments,
            language=language,
            extra_options=extra_options,
            lyrics_text=lyrics_text,
            lyrics_line_ids=lyrics_line_ids,
            lyrics_mode=lyrics_mode,
            lyrics_bilingual_interleaved=bool(data.get("lyrics_bilingual_interleaved", False)),
            lyrics_lead_ms=max(0, int(data.get("lyrics_lead_ms") or 0)),
            track_id=track_id,
            track_title=str(data["track_title"]).strip() if data.get("track_title") else None,
            track_artists=track_artists,
        )


def validate_player_segments(segments: list[TranscriptSegment]) -> list[dict[str, Any]]:
    """Filter, sort, and validate segments for WildString Web and Android local parsers.

    WildString Web (`podcast-transcript.tsx`) and Android (`PodcastTranscript.kt`) reject the
    entire `segments.json` if any row has `start < 0`, `end <= start`, non-finite timestamps,
    non-string speaker, or empty/whitespace text.
    """
    valid_rows: list[tuple[float, float, str, str]] = []
    for seg in segments:
        if not (math.isfinite(seg.start) and math.isfinite(seg.end)):
            continue
        start = round(max(0.0, float(seg.start)), 3)
        end = round(float(seg.end), 3)
        if end <= start:
            continue
        text = str(seg.text).strip()
        if not text:
            continue
        speaker = str(seg.speaker).strip() or "说话人"
        valid_rows.append((start, end, speaker, text))

    valid_rows.sort(key=lambda row: (row[0], row[1]))
    return [
        {"start": start, "end": end, "speaker": speaker, "text": text}
        for start, end, speaker, text in valid_rows
    ]
